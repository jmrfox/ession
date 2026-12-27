"""The loop lab as a page in the browser, built with Gradio.

    uv run scripts/loop_lab_gui.py

Gradio is a library that builds web pages from Python. The page is served
by this computer to this computer only: the address 127.0.0.1 cannot be
reached from other machines, no public link is made, and Gradio's usage
reporting is switched off. What the buttons do is in
:mod:`ession.looplab.session`.
"""

from __future__ import annotations

import argparse
import html
import itertools
import logging
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

# These must be set before Gradio is imported.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import gradio as gr
import soundfile as sf

from ession.audio import Audio
from ession.looplab import session
from ession.looplab.cutting import CUTS, Material, PieceSet
from ession.looplab.ordering import ORDERS, RHYTHMS
from ession.looplab.pitch_track import NOTE_NAMES, SCALES
from ession.looplab.render import STYLES
from ession.looplab.slicer import COMPARE, PRESETS, cut_for, preset_settings
from ession.looplab.treatment import EFFECTS, FITS

LAUNCH = {
    "server_name": "127.0.0.1",
    "share": False,
    "enable_monitoring": False,
    "mcp_server": False,
    # Gradio would otherwise keep a list of every use in the browser, on a
    # page that offers to send it to Hugging Face.
    "run_history": False,
    "ssr_mode": False,
    "pwa": False,
    "footer_links": [],
}
"""How the page is served: to this computer only, with no public link."""

# Steps with the same queue name run one after another, in the order of the
# clicks, so that quick clicks cannot undo each other.
FAVOURITES_QUEUE = {"concurrency_id": "favourites", "concurrency_limit": 1}
SOURCE_QUEUE = {"concurrency_id": "source", "concurrency_limit": 1}

PLAYER_NAMES = {"mix": "Mix", "low": "Low", "perc": "Percussion", "texture": "Texture"}

PIECES_SCRIPT = Path(__file__).with_name("pieces.js").read_text(encoding="utf-8")
PIECES_HTML = """
<div data-part="all-parts" hidden>
  <canvas data-part="canvas" tabindex="0" role="img"
    aria-label="Waveform with cut points. Left and right arrow keys choose a piece, space plays it, X excludes it."></canvas>
  <input data-part="scroll" type="range" min="0" max="1000" value="0" aria-label="Move along the recording">
  <p data-part="text" aria-live="polite"></p>
  <div class="tools">
    <button type="button" data-part="previous">Previous</button>
    <button type="button" data-part="play">Play piece</button>
    <button type="button" data-part="next">Next</button>
    <button type="button" data-part="toggle">Exclude this piece</button>
    <button type="button" data-part="reset">Use all pieces</button>
    <button type="button" data-part="all">Play the recording</button>
    <button type="button" data-part="stop">Stop</button>
    <button type="button" data-part="closer">Zoom in</button>
    <button type="button" data-part="wider">Zoom out</button>
    <span data-part="count"></span>
  </div>
</div>"""
PIECES_CSS = """
canvas { display: block; width: 100%; height: 190px; cursor: pointer; }
input { width: 100%; margin: .3rem 0; }
p { margin: .2rem 0 .5rem; font-size: .9rem; font-variant-numeric: tabular-nums; }
.tools { display: flex; flex-wrap: wrap; gap: .4rem; align-items: center; font-size: .85rem; }
button { padding: .3rem .7rem; border: 1px solid var(--border-color-primary); border-radius: 6px;
  background: var(--button-secondary-background-fill); color: var(--button-secondary-text-color); }
button:hover { background: var(--button-secondary-background-fill-hover); }
"""

SHOWN_FOR = {
    "cut.sensitivity": ("cut", ("hits", "notes")),
    "cut.shortest": ("cut", ("hits", "loudness", "notes")),
    "cut.loudness_step": ("cut", ("loudness",)),
    "cut.division": ("cut", ("beats",)),
    "cut.count": ("cut", ("energy", "equal")),
    "cut.grain_ms": ("cut", ("grains",)),
    "cut.grain_count": ("cut", ("grains",)),
    "cut.grain_scatter": ("cut", ("grains",)),
    "cut.grain_softness": ("cut", ("grains",)),
    "order.rhythm": ("order", ("original", "shuffle", "similarity", "graph", "markov")),
    "order.pulses": ("order", ("euclid",)),
    "order.cycle": ("order", ("euclid",)),
    "order.voices": ("order", ("euclid",)),
    "order.neighbours": ("order", ("graph",)),
    "order.groups": ("order", ("markov",)),
    "order.rule": ("order", ("lsystem",)),
}
"""Controls that only matter to some ways to cut or to order. The others
are hidden while another way is chosen, and keep their values."""


def is_shown(name: str, cut: str, order: str) -> bool:
    if name not in SHOWN_FOR:
        return True
    group, methods = SHOWN_FOR[name]
    return (cut if group == "cut" else order) in methods


@dataclass
class Opened:
    """The part of a recording that is open, and how it is cut now."""

    material: Material
    preview: Path
    pieces: PieceSet
    number: int
    """Tells the browser and Python which cut an exclusion belongs to."""
    part: tuple
    """The source tempo, start and end that were used."""

HEAD = """<script>
// Starting one player stops the others.
document.addEventListener("play", (event) => {
  document.querySelectorAll("audio").forEach((player) => {
    if (player !== event.target) player.pause();
  });
}, true);
</script>"""

CSS = """
.players { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: .6rem; }
.players audio, .source audio { width: 100%; height: 36px; }
.players span { font-size: .85rem; }
.loop p { margin: .3rem 0; }
.loop .warn { font-weight: 600; }
"""


def player(path: Path, loop: bool = True) -> str:
    """An HTML sound player for a file inside the work folder."""
    address = "/gradio_api/file=" + quote(path.as_posix(), safe="/:")
    repeat = " loop" if loop else ""
    return f'<audio controls{repeat} preload="metadata" src="{html.escape(address)}"></audio>'


def card(loops: session.LoopSet, entry: dict) -> str:
    """The players and the description of one variation, as HTML."""
    e = html.escape
    players = "".join(
        f"<div><span>{e(PLAYER_NAMES.get(layer, layer.capitalize()))}</span>{player(loops.folder / entry['files'][layer])}</div>"
        for layer in entry["files"]
    )
    warnings = "".join(f"<p class='warn'>Warning: {e(w)}</p>" for w in entry["warnings"])
    return (
        f"<div class='loop'><h3>{e(entry['style'].capitalize())} {entry['variation']}</h3>"
        f"<p>Exact tempo for the grid of your music program: "
        f"<strong>{entry['tempo_exact']:.4f} BPM</strong> "
        f"({entry['bars']} bars, {entry['seconds']:.2f} seconds)</p>"
        f"<div class='players'>{players}</div>"
        f"<p><small>{e(entry['description'])}</small></p>{warnings}</div>"
    )


def _not_a_reset(record: logging.LogRecord) -> bool:
    """False for messages about a connection that the browser closed.

    Browsers do that whenever they stop loading a sound early. Python on
    Windows reports each one at length, although nothing is wrong.
    """
    return not (record.exc_info and record.exc_info[0] is ConnectionResetError)


@contextmanager
def explained():
    """Show expected problems as a message on the page."""
    try:
        yield
    except (ValueError, OSError, sf.LibsndfileError) as err:
        raise gr.Error(str(err), print_exception=False) from err


def _controls() -> dict[str, gr.components.Component]:
    """Draw the controls of the slicer. The names are those of
    :meth:`ession.looplab.slicer.SliceSettings.set`."""
    start = preset_settings("rearrange").values()
    made: dict[str, gr.components.Component] = {}

    def shown(name):
        return is_shown(name, start["cut.method"], start["order.method"])

    def slider(name, label, low, high, step, info=None):
        made[name] = gr.Slider(
            low, high, start[name], step=step, label=label, info=info, visible=shown(name)
        )

    def choice(name, label, options, info=None, kind=gr.Dropdown):
        pairs = [(text, key) for key, text in options.items()]
        made[name] = kind(pairs, value=start[name], label=label, info=info, visible=shown(name))

    with gr.Accordion("How to cut", open=True):
        choice("cut.method", "Where to cut", CUTS)
        slider("cut.sensitivity", "Sensitivity", 0, 1, 0.05,
               "Higher values also find faint hits.")
        slider("cut.shortest", "Shortest piece (milliseconds)", 10, 1000, 10)
        slider("cut.loudness_step", "Loudness step (decibels)", 1, 30, 0.5,
               "Cut each time the level has moved this far. 6 decibels is a factor of two.")
        slider("cut.division", "Length of a piece (sixteenth notes)", 1, 16, 1,
               "4 is one beat, 16 is one bar.")
        slider("cut.count", "Number of pieces", 1, 128, 1,
               "With equal energy, loud parts are cut more finely than quiet ones.")
        slider("cut.grain_ms", "Grain length (milliseconds)", 10, 1000, 5)
        slider("cut.grain_count", "Number of grains", 4, 400, 1)
        slider("cut.grain_scatter", "Scatter", 0, 1, 0.05,
               "0 takes grains at even distances, 1 at random places.")
        slider("cut.grain_softness", "Softness", 0, 1, 0.05,
               "The share of each grain that fades in and out.")
        made["cut.whole"] = gr.Checkbox(
            start["cut.whole"], label="Also use the whole, uncut sound as a piece"
        )
    with gr.Accordion("How to order", open=True):
        choice("order.method", "Order", ORDERS)
        choice("order.rhythm", "Rhythm", RHYTHMS, "When a piece starts.")
        slider("order.change", "Change", 0, 1, 0.05,
               "The chance that an event plays another piece than the order says.")
        slider("order.alike", "Similarity", 0, 1, 0.05,
               "How alike a replacement, or the next piece by similarity, must be. 0 takes any.")
        slider("order.pulses", "Events in a cycle", 1, 32, 1,
               "A Euclidean pattern spreads them as evenly as possible.")
        slider("order.cycle", "Steps in a cycle", 2, 32, 1,
               "Other numbers than 16 shift against the bar.")
        slider("order.voices", "Patterns at once", 1, 6, 1,
               "Each gets its own group of similar pieces and its own sound file.")
        slider("order.neighbours", "Neighbours", 1, 12, 1,
               "How many similar pieces each piece can lead to.")
        slider("order.groups", "Groups", 1, 16, 1,
               "The chain learns which group of similar pieces followed which.")
        made["order.rule"] = gr.Textbox(
            start["order.rule"], label="Rule", placeholder="F=F+F-F", visible=shown("order.rule"),
            info="F plays, a full stop rests, + and - go to the next or previous piece on a line "
            "from dark to bright. Empty uses a built-in rule.",
        )
        with gr.Accordion("Repeats, timing and accents", open=False):
            slider("order.step", "Step (sixteenth notes)", 1, 16, 1,
                   "For even steps, Euclidean patterns and L-systems.")
            slider("order.longest", "Longest event (sixteenth notes)", 1, 64, 1,
                   "Only if each piece lasts as long as it is.")
            slider("order.palette", "Different pieces", 0, 64, 1,
                   "Use only this many pieces, chosen to differ from each other. 0 uses all.")
            slider("order.phrase", "Phrase (bars)", 0, 16, 1,
                   "Repeat a pattern of this length. 0 means no repeats.")
            slider("order.evolve", "Change at each repeat", 0, 1, 0.05,
                   "The chance that an event gets another piece when the phrase returns.")
            slider("order.rests", "Rests", 0, 1, 0.05, "The chance that an event is left out.")
            slider("order.accent", "Accents", 0, 1, 0.05, "How much the loudness varies.")
            slider("order.tightness", "Tightness", 0, 1, 0.05,
                   "Moves events towards the nearest sixteenth note. 1 puts them exactly on it.")
            slider("order.swing", "Swing", 0, 0.7, 0.05,
                   "How late every second sixteenth note is, as a share of its length. Nothing "
                   "changes if no piece starts there, for example with pieces of 2 sixteenths.")
    with gr.Accordion("What to do to each piece (nothing by default)", open=False):
        choice("treat.fit", "If a piece is longer or shorter than the time until the next one", FITS)
        slider("treat.transpose", "Move all pieces (semitones)", -48, 48, 1, "12 is one octave.")
        choice("treat.pitch_method", "When the pitch changes",
               {"keep": "Keep the length", "tape": "Change the length too, like a tape"},
               kind=gr.Radio)
        slider("treat.even_loudness", "Even out loudness", 0, 1, 0.05,
               "0 keeps the loudness of each piece, 1 makes all pieces equally loud.")
        made["treat.same"] = gr.Checkbox(
            start["treat.same"], label="A piece that returns gets the same effects again"
        )
        with gr.Accordion("Move notes within the key", open=False):
            gr.Markdown(
                "The original notes are kept unless you raise the chance. Only pieces with a clear "
                "pitch can move. Noise, drums and chords have none, and stay as they are."
            )
            slider("treat.move_chance", "Chance that a note moves", 0, 1, 0.05)
            slider("treat.move_range", "Largest move (notes of the scale)", 0, 14, 1)
            choice("treat.key", "Key", {"auto": "Estimate it", **{n: n for n in NOTE_NAMES}})
            choice("treat.scale", "Scale", {n: n.capitalize() for n in SCALES},
                   "Only used if you choose the key yourself.")
        for name, effect in EFFECTS.items():
            with gr.Group():
                slider(f"chance.{name}", f"{effect.label}: chance", 0, 1, 0.05, effect.help)
                if effect.amount_label:
                    whole = effect.high > 1 and name != "stretch"
                    slider(f"amount.{name}", f"{effect.label}: {effect.amount_label}",
                           effect.low, effect.high, 1 if whole else 0.05)
    with gr.Accordion("Loop", open=True):
        choice("compare", "What differs between the variations", COMPARE)
        slider("variations", "Variations", 1, 24, 1)
        with gr.Row():
            made["bars"] = gr.Number(
                0, precision=0, minimum=0, label="Bars", min_width=100, info="0 is automatic."
            )
            made["tempo"] = gr.Number(
                0, minimum=0, label="Loop tempo (BPM)", min_width=100,
                info="0 follows the source.",
            )
            made["seed"] = gr.Number(
                0, precision=0, minimum=0, label="Seed", min_width=100,
                info="The same seed gives the same loops.",
            )
    return made


def build_page(work: Path) -> gr.Blocks:
    """The page. Everything it makes before saving goes into ``work``."""
    numbers = itertools.count(1)

    def closed(message):
        """The page without a source, so that an earlier one is not used by mistake."""
        return None, None, [], message, ""

    def show(opened, settings):
        """The outputs that show a new cut. Exclusions start afresh."""
        return (
            opened, [], session.describe_pieces(opened.pieces, settings),
            session.piece_view(opened.pieces, opened.preview, opened.number),
        )

    def open_file(path, tempo, start, end, *values):
        yield closed("**Opening the file.** A long recording can take half a minute.")
        try:
            with explained():
                source = session.load_source(path)
                yield source, *read_part(source, tempo, start, end, values)
        except gr.Error as err:
            # A raised error would cover this explanation with error labels.
            gr.Warning(html.escape(err.message), title="The file could not be opened")
            yield closed(f"**The file could not be opened.** {err.message}")

    def read_part(source, tempo, start, end, values):
        settings = session.slice_settings(dict(zip(controls, values)))
        material = session.open_part(source, tempo, start, end)
        pieces = cut_for(material, settings)
        preview = session.write_preview(material, work)
        return show(Opened(material, preview, pieces, next(numbers), (tempo, start, end)), settings)

    def open_typed(text, *rest):
        try:
            with explained():
                path = session.typed_path(text)
        except gr.Error as err:
            yield closed(f"**The file could not be opened.** {err.message}")
            return
        yield from open_file(path, *rest)

    def change_part(source, opened, tempo, start, end, *values):
        # Leaving a field without changing it must not cut again.
        if source is None or opened is not None and opened.part == (tempo, start, end):
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()
        with explained():
            return read_part(source, tempo, start, end, values)

    def recut(opened, *values):
        """Cut again if the settings for cutting have changed."""
        with explained():
            settings = session.slice_settings(dict(zip(controls, values)))
            if opened is None or session.same_cut(opened.pieces, opened.material, settings):
                return gr.skip(), gr.skip(), gr.skip(), gr.skip()
            pieces = cut_for(opened.material, settings)
            return show(replace(opened, pieces=pieces, number=next(numbers)), settings)

    def use_preset(name):
        """Fill in the controls. Loop length, tempo, seed and so on stay."""
        values = preset_settings(name).values()
        cut, order = values["cut.method"], values["order.method"]
        return [PRESETS[name].help] + [
            gr.update(value=values[key], visible=is_shown(key, cut, order))
            if "." in key else gr.skip()
            for key in controls
        ]

    def show_controls(cut, order):
        return [gr.update(visible=is_shown(key, cut, order)) for key in SHOWN_FOR]

    def exclude(opened, event: gr.SelectData):
        if opened is None or event.index != opened.number:
            return gr.skip()  # from a cut that is no longer shown
        return [i for i in event.value if 0 <= i < len(opened.pieces)]

    def make(opened, excluded, preset, fmt, tempo, start, end, *values):
        yield gr.skip(), "**Making variations.**"
        try:
            with explained():
                if opened is None:
                    raise ValueError("Open a sound file first, and wait until it is shown.")
                if opened.part != (tempo, start, end):
                    raise ValueError(
                        "The source tempo, From or To on the page is not in use. Correct the "
                        "field, press Enter in it, and wait until the waveform shows the part."
                    )
                settings = session.slice_settings(dict(zip(controls, values)), tuple(excluded))
                if not session.same_cut(opened.pieces, opened.material, settings):
                    raise ValueError(
                        "The pieces on the page do not match the settings yet. Wait until the "
                        "waveform shows the new cut, and then press the button again."
                    )
                loops = session.make_slice_set(opened.pieces, settings, fmt, work, preset)
        except gr.Error:
            yield gr.skip(), ""
            raise
        yield loops, ""

    def make_auto(source, source_tempo, fmt, *values):
        yield gr.skip(), "**Making loops with the auto kit.** This can take half a minute."
        try:
            with explained():
                if source is None:
                    raise ValueError("Open a sound file first, and wait until it is shown.")
                settings = session.loop_settings(*values)
                loops = session.make_set(source, settings, fmt, work, source_tempo)
        except gr.Error:
            yield gr.skip(), ""
            raise
        yield loops, ""

    # The marks and ticks are kept here and not read from the browser, which
    # may not yet show the result of the previous click.
    def tick(ticked, event: gr.SelectData):
        ticked = [label for label in ticked if label != event.value]
        if event.selected:
            ticked.append(event.value)
        return ticked, gr.update(value=ticked)

    def save(marks, ticked, folder):
        with explained():
            ticked = [label for label in ticked if label in marks]
            if not ticked:
                raise ValueError("Mark or tick at least one favourite first.")
            destination = session.favourites_folder(folder)
            saved, marks, problem = session.save_favourites(marks, ticked, destination)
        parts = []
        if saved:
            parts.append("Saved:\n\n" + "\n".join(f"- `{path}`" for path in saved))
        if problem:
            parts.append(f"**Not everything was saved.** {problem}")
        ticked = [label for label in ticked if label in marks]
        return marks, ticked, gr.update(choices=list(marks), value=ticked), "\n\n".join(parts)

    with gr.Blocks(title="Loop lab", analytics_enabled=False, fill_width=True) as page:
        source_state = gr.State(None)
        opened_state = gr.State(None)
        excluded_state = gr.State([])
        set_state = gr.State(None)
        marks_state = gr.State({})
        ticked_state = gr.State([])
        gr.Markdown(
            "# Loop lab\nCut a recording into pieces and make new loops from them. "
            "Everything you hear comes from your recording."
        )
        with gr.Row():
            with gr.Column(scale=1, min_width=340):
                gr.Markdown("## 1. Source")
                upload = gr.File(
                    label="Drop in a WAV, FLAC or MP3 file",
                    file_types=[f".{f}" for f in Audio.FORMATS], height=140,
                )
                typed = gr.Textbox(
                    label="Or type the path of a file", placeholder="C:/my sounds/loop.wav"
                )
                open_button = gr.Button("Open this path")
                with gr.Row():
                    source_tempo = gr.Number(
                        0, minimum=0, label="Source tempo (BPM)", min_width=100,
                        info="0 is automatic.",
                    )
                    part_start = gr.Number(
                        0, minimum=0, label="From (seconds)", min_width=100, info="Use a part."
                    )
                    part_end = gr.Number(
                        0, minimum=0, label="To (seconds)", min_width=100, info="0 is the end."
                    )
                gr.Markdown("## 2. Settings")
                preset = gr.Dropdown(
                    [(p.label, name) for name, p in PRESETS.items()], value="rearrange",
                    label="What do you want to do?",
                    info="This fills in the controls below. You can change all of them.",
                )
                preset_help = gr.Markdown(PRESETS["rearrange"].help)
                make_button = gr.Button("Make variations", variant="primary")
                again_button = gr.Button("Make different ones (next seed)")
                controls = _controls()
                fmt = gr.Radio(
                    list(Audio.FORMATS), value="wav", label="File format",
                    info="MP3 adds a short silence, so MP3 loops do not repeat cleanly.",
                )
                with gr.Accordion("Auto kit (in development)", open=False):
                    gr.Markdown(
                        "A separate, older feature. It gives every loop fixed drum roles and may "
                        "add a synthesized kick, so different recordings can sound alike. It uses "
                        "the whole recording, and the seed, loop tempo and source tempo above. "
                        "No other control above affects it."
                    )
                    density = gr.Slider(
                        0, 1, 0.5, step=0.05, label="Density", info="How many optional hits play."
                    )
                    destruction = gr.Slider(
                        0, 1, 0.3, step=0.05, label="Destruction",
                        info="How harsh: distortion, coarser sound and ringing echoes.",
                    )
                    drift = gr.Slider(
                        0, 1, 0, step=0.05, label="Drift",
                        info="How much the loop changes from bar to bar. Above 0 it needs 8 or 16 bars.",
                    )
                    style = gr.Radio(["both", *STYLES], value="both", label="Style")
                    auto_bars = gr.Radio(
                        [("Automatic", "auto"), *((str(n), str(n)) for n in (1, 2, 4, 8, 16))],
                        value="auto", label="Bars", info="Automatic is 4, or 8 with drift.",
                    )
                    auto_variations = gr.Slider(1, 8, 4, step=1, label="Variations of each style")
                    auto_button = gr.Button("Make loops with the auto kit")
            with gr.Column(scale=3, min_width=480):
                info = gr.Markdown("Choose a sound file to begin.")
                viewer = gr.HTML(
                    "", html_template=PIECES_HTML, css_template=PIECES_CSS,
                    js_on_load=PIECES_SCRIPT, elem_id="pieces",
                )
                gr.Markdown("## 3. Favourites")
                chosen = gr.CheckboxGroup(
                    # Gradio would lock the ticks, because no step reads them directly.
                    [], label="Marked favourites", interactive=True,
                    info="These stay here when you make new variations. Ticked ones are saved.",
                )
                with gr.Row(equal_height=True):
                    folder = gr.Textbox(
                        str(session.DEFAULT_FAVOURITES), label="Folder to save in", scale=3
                    )
                    save_button = gr.Button("Save favourites", variant="primary", scale=1)
                report = gr.Markdown()
                gr.Markdown(
                    "## 4. Listen\nEvery player repeats its loop, and starting one stops the "
                    "others. A browser can leave a tiny gap where a loop starts again; "
                    "Audacity does not."
                )
                status = gr.Markdown()

                @gr.render(inputs=[set_state], triggers=[set_state.change])
                def show_set(loops):
                    if loops is None:
                        return
                    gr.Markdown(
                        f"Set {loops.number}, made from {loops.summary['source']} "
                        f"with seed {loops.summary['settings']['seed']}"
                        + (" by the auto kit." if "analysis" in loops.summary else ".")
                    )
                    for note in loops.summary["notes"]:
                        gr.Markdown(note)
                    for entry in loops.summary["variations"]:
                        favourite = session.Favourite(loops, entry)
                        with gr.Group():
                            gr.HTML(card(loops, entry), padding=True)
                            mark_button = gr.Button("☆ Mark as favourite", size="sm")

                        def mark(marks, ticked, favourite=favourite):
                            label = favourite.label
                            marks = {**marks, label: favourite}
                            ticked = [*(t for t in ticked if t != label), label]
                            return (
                                marks,
                                ticked,
                                gr.update(choices=list(marks), value=ticked),
                                "★ Marked as favourite",
                            )

                        mark_button.click(
                            mark, [marks_state, ticked_state],
                            [marks_state, ticked_state, chosen, mark_button],
                            show_progress="hidden", **FAVOURITES_QUEUE,
                        )

        values = list(controls.values())
        cut_shown = [opened_state, excluded_state, info, viewer]
        shown = [source_state, *cut_shown]
        part = [source_tempo, part_start, part_end]
        upload.upload(open_file, [upload, *part, *values], shown, **SOURCE_QUEUE)
        upload.clear(
            lambda: closed("Choose a sound file to begin."), None, shown, **SOURCE_QUEUE
        )
        gr.on(
            [open_button.click, typed.submit], open_typed, [typed, *part, *values], shown,
            **SOURCE_QUEUE,
        )
        # Only the way that was used last keeps showing a file.
        upload.upload(lambda: "", None, typed, show_progress="hidden")
        gr.on(
            [open_button.click, typed.submit], lambda: None, None, upload,
            show_progress="hidden",
        )
        gr.on(
            [event for field in part for event in (field.submit, field.blur)],
            change_part, [source_state, opened_state, *part, *values], cut_shown,
            show_progress="hidden", trigger_mode="always_last", **SOURCE_QUEUE,
        )

        # The waveform follows the settings for cutting. Making loops does
        # not: that waits for the button.
        recutting = dict(
            fn=recut, inputs=[opened_state, *values], outputs=cut_shown,
            show_progress="hidden", trigger_mode="always_last", **SOURCE_QUEUE,
        )
        cut_controls = [c for name, c in controls.items() if name.startswith("cut.")]
        gr.on([c.change for c in [*cut_controls, controls["seed"]]], **recutting)
        methods = [controls["cut.method"], controls["order.method"]]
        gr.on(
            [m.input for m in methods], show_controls, methods,
            [controls[name] for name in SHOWN_FOR], show_progress="hidden",
        )
        preset.input(use_preset, preset, [preset_help, *values], show_progress="hidden")
        viewer.select(
            exclude, opened_state, excluded_state, show_progress="hidden",
            trigger_mode="multiple", **SOURCE_QUEUE,
        )

        making = dict(
            fn=make, inputs=[opened_state, excluded_state, preset, fmt, *part, *values],
            outputs=[set_state, status], show_progress="hidden",
        )
        make_button.click(**making, **SOURCE_QUEUE)
        seed = controls["seed"]
        again_button.click(
            lambda number: int(number or 0) + 1, seed, seed, show_progress="hidden"
        ).then(**recutting).then(**making, **SOURCE_QUEUE)
        auto_button.click(
            make_auto,
            [source_state, source_tempo, fmt, style, auto_variations, auto_bars,
             controls["tempo"], density, destruction, drift, seed],
            [set_state, status], show_progress="hidden",
        )
        save_button.click(
            save, [marks_state, ticked_state, folder],
            [marks_state, ticked_state, chosen, report], **FAVOURITES_QUEUE,
        )
        chosen.select(
            tick, ticked_state, [ticked_state, chosen], show_progress="hidden",
            trigger_mode="multiple", **FAVOURITES_QUEUE,
        )
    return page


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="loop_lab_gui", description="Open the loop lab as a page in your browser."
    )
    parser.add_argument("--port", type=int, default=None, help="Port number (default: a free one from 7860)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser")
    args = parser.parse_args(argv)
    logging.getLogger("asyncio").addFilter(_not_a_reset)
    with tempfile.TemporaryDirectory(prefix="ession_loop_lab_", ignore_cleanup_errors=True) as name:
        work = Path(name).resolve()
        # Gradio keeps uploaded files here instead of in a lasting folder.
        os.environ["GRADIO_TEMP_DIR"] = str(work / "gradio")
        print("Press Ctrl+C here to stop. Loops that you did not save are then deleted.")
        # Fonts already on the computer, so that none are fetched from Google.
        fonts = {"font": ["system-ui", "sans-serif"], "font_mono": ["ui-monospace", "monospace"]}
        build_page(work).launch(
            **LAUNCH,
            server_port=args.port,
            inbrowser=not args.no_browser,
            allowed_paths=[str(work)],
            theme=gr.themes.Default(**fonts),
            css=CSS,
            head=HEAD,
        )
    return 0
