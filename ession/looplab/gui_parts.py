"""Parts that both tabs of the loop lab's page use.

- the controls for cutting, ordering and treating one recording,
- the panel that opens a recording and shows its pieces,
- the area with the finished variations and the favourites.
"""

from __future__ import annotations

import html
import itertools
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import gradio as gr
import soundfile as sf

from ession.decoding import READABLE
from ession.looplab import session
from ession.looplab.cutting import CUTS, Material, PieceSet
from ession.looplab.ordering import ORDERS, RHYTHMS
from ession.looplab.pitch_track import NOTE_NAMES, SCALES
from ession.looplab.slicer import SliceSettings, cut_for
from ession.looplab.tempo import TIMINGS
from ession.looplab.treatment import EFFECTS, FITS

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
    "cut.sensitivity": ("cut", ("hits", "notes", "beats")),
    "cut.shortest": ("cut", ("hits", "loudness", "notes")),
    "cut.loudness_step": ("cut", ("loudness",)),
    "cut.division": ("cut", ("beats", "hits", "loudness", "energy", "notes", "equal")),
    "cut.snap": ("cut", ("beats",)),
    "cut.snap_reach": ("cut", ("beats",)),
    "cut.enforce": ("cut", ("hits", "loudness", "energy", "notes", "equal")),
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


DIVISIONS = {
    16: "Every bar", 8: "Every half bar", 4: "Every beat", 3: "Every three quarters of a beat",
    2: "Every half beat", 1: "Every quarter of a beat",
}
"""Useful distances of the grid lines, in sixteenth notes."""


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
    """The timing, source tempo, tightness, start and end that were used."""



def player(path: Path, loop: bool = True) -> str:
    """An HTML sound player for a file inside the work folder."""
    address = "/gradio_api/file=" + quote(path.as_posix(), safe="/:")
    repeat = " loop" if loop else ""
    return f'<audio controls{repeat} preload="metadata" src="{html.escape(address)}"></audio>'


def card(loops: session.LoopSet, entry: dict) -> str:
    """The players and the description of one variation, as HTML."""
    e = html.escape
    players = "".join(
        f"<div><span>{e(PLAYER_NAMES.get(layer, layer[0].upper() + layer[1:]))}</span>{player(loops.folder / entry['files'][layer])}</div>"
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


@contextmanager
def explained():
    """Show expected problems as a message on the page."""
    try:
        yield
    except (ValueError, OSError, sf.LibsndfileError) as err:
        raise gr.Error(str(err), print_exception=False) from err


def recipe_controls(start: dict, open_first: bool = True) -> dict[str, gr.components.Component]:
    """Draw the controls for cutting, ordering and treating one recording.

    ``start`` holds the first values. The names are those of
    :meth:`ession.looplab.slicer.Recipe.set`.
    """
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

    with gr.Accordion("How to cut", open=open_first):
        choice("cut.method", "Where to cut", CUTS)
        slider("cut.sensitivity", "Sensitivity", 0, 1, 0.05,
               "Higher values also find faint hits.")
        slider("cut.shortest", "Shortest piece (milliseconds)", 10, 1000, 10)
        slider("cut.loudness_step", "Loudness step (decibels)", 1, 30, 0.5,
               "Cut each time the level has moved this far. 6 decibels is a factor of two.")
        slider("cut.count", "Number of pieces", 1, 128, 1,
               "With equal energy, loud parts are cut more finely than quiet ones.")
        slider("cut.grain_ms", "Grain length (milliseconds)", 10, 1000, 5)
        slider("cut.grain_count", "Number of grains", 4, 400, 1)
        slider("cut.grain_scatter", "Scatter", 0, 1, 0.05,
               "0 takes grains at even distances, 1 at random places.")
        slider("cut.grain_softness", "Softness", 0, 1, 0.05,
               "The share of each grain that fades in and out.")
        choice("cut.division", "Lines of the beat grid", DIVISIONS)
        with gr.Accordion("Beat grid of the recording", open=False):
            gr.Markdown("These need a tempo, so they do nothing if the recording has none.")
            slider("cut.enforce", "Enforce the source tempo", 0, 1, 0.05,
                   "Moves every cut towards the nearest line. 1 puts all cuts exactly on the grid.")
            slider("cut.snap", "Move to hits", 0, 1, 0.05,
                   "Moves every cut from its line towards a hit nearby. 0 stays on the grid.")
            slider("cut.snap_reach", "Reach (milliseconds)", 5, 200, 5,
                   "Only hits this near to a line count.")
            slider("cut.offset", "Offset (milliseconds)", -500, 500, 1,
                   "Moves the whole grid, if the beat lines miss the beats.")
        made["cut.whole"] = gr.Checkbox(
            start["cut.whole"], label="Also use the whole, uncut sound as a piece"
        )
    with gr.Accordion("How to order", open=open_first):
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
            slider("order.even", "Even out the timing of the recording", 0, 1, 0.05,
                   "Loose timing: 1 puts every beat on a beat of the project, 0 keeps the drift. "
                   "No tempo: how far each piece moves to the nearest sixteenth note. Steady "
                   "timing is not changed.")
            slider("order.swing", "Swing", 0, 0.7, 0.05,
                   "How late every second sixteenth note is, as a share of its length. Nothing "
                   "changes if no piece starts there, for example with pieces of 2 sixteenths.")
    with gr.Accordion("Less crowded, softer or harsher", open=False):
        slider("order.thin", "Leave out weak hits", 0, 1, 0.05,
               "The share of the hits of this track that is left out, the weakest first.")
        slider("treat.choke", "Stop a piece when the next one starts", 0, 1, 0.05,
               "0 lets every piece ring over the next ones, 1 stops it there. Values between "
               "fade it out.")
        slider("treat.harshness", "Harshness of the whole track", -1, 1, 0.05,
               "Above 0 adds overtones, mostly between 1500 and 6000 hertz. Below 0 lowers the "
               "harsh range. It cannot undo distortion that is already in the recording. The "
               "loudness of the track stays the same. As always, the highest peak then sets the "
               "volume of the whole result.")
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
    return made


def source_steps(
    work: Path, numbers: itertools.count, read: Callable[[tuple], SliceSettings]
) -> SimpleNamespace:
    """What happens when a recording is opened, cut again, or a piece excluded.

    ``read`` turns the values of the panel's controls into settings.
    """

    def closed(message):
        """The page without a source, so that an earlier one is not used by mistake."""
        return None, None, [], message, ""

    def show(opened, settings):
        """The outputs that show a new cut. Exclusions start afresh."""
        return (
            opened, [], session.describe_pieces(opened.pieces, settings),
            session.piece_view(opened.pieces, opened.preview, opened.number),
        )

    def open_file(path, timing, tempo, tightness, start, end, *values):
        yield closed("**Opening the file.** A long recording can take half a minute.")
        try:
            with explained():
                source = session.load_source(path)
                yield source, *read_part(source, timing, tempo, tightness, start, end, values)
        except gr.Error as err:
            # A raised error would cover this explanation with error labels.
            gr.Warning(html.escape(err.message), title="The file could not be opened")
            yield closed(f"**The file could not be opened.** {err.message}")

    def read_part(source, timing, tempo, tightness, start, end, values):
        settings = read(values)
        material = session.open_part(source, tempo, start, end, timing, tightness)
        pieces = cut_for(material, settings)
        preview = session.write_preview(material, work)
        part = (timing, tempo, tightness, start, end)
        return show(Opened(material, preview, pieces, next(numbers), part), settings)

    def open_typed(text, *rest):
        try:
            with explained():
                path = session.typed_path(text)
        except gr.Error as err:
            yield closed(f"**The file could not be opened.** {err.message}")
            return
        yield from open_file(path, *rest)

    def change_part(source, opened, timing, tempo, tightness, start, end, *values):
        # Leaving a field without changing it must not cut again.
        unchanged = opened is not None and opened.part == (timing, tempo, tightness, start, end)
        if source is None or unchanged:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip()
        with explained():
            return read_part(source, timing, tempo, tightness, start, end, values)

    def recut(opened, *values):
        """Cut again if the settings for cutting have changed."""
        with explained():
            settings = read(values)
            if opened is None or session.same_cut(opened.pieces, opened.material, settings):
                return gr.skip(), gr.skip(), gr.skip(), gr.skip()
            pieces = cut_for(opened.material, settings)
            return show(replace(opened, pieces=pieces, number=next(numbers)), settings)

    def exclude(opened, event: gr.SelectData):
        if opened is None or event.index != opened.number:
            return gr.skip()  # from a cut that is no longer shown
        return [i for i in event.value if 0 <= i < len(opened.pieces)]

    return SimpleNamespace(
        closed=closed, open_file=open_file, open_typed=open_typed,
        change_part=change_part, recut=recut, exclude=exclude,
    )


def source_inputs() -> SimpleNamespace:
    """Draw the fields that choose a recording and a part of it."""
    upload = gr.File(
        label="Drop in a sound file (WAV, FLAC, MP3, M4A and others)",
        file_types=sorted(READABLE), height=140,
    )
    typed = gr.Textbox(label="Or type the path of a file", placeholder="C:/my sounds/loop.wav")
    open_button = gr.Button("Open this path")
    timing = gr.Dropdown(
        [(text, key) for key, text in TIMINGS.items()], value="auto", label="Timing",
        info="Does this recording have a tempo of its own? The judgement that the page shows "
        "is only a suggestion.",
    )
    with gr.Row():
        tempo = gr.Number(
            0, minimum=0, label="Source tempo (BPM)", min_width=100, info="0 uses the measured one."
        )
        tightness = gr.Slider(
            0, 1, 0.5, step=0.05, label="Tightness of the beats", min_width=160,
            info="Only for loose timing. 0 takes every beat where it was played, 1 lets the speed change only smoothly.",
        )
    with gr.Accordion("Use only a part", open=False), gr.Row():
        start = gr.Number(0, minimum=0, label="From (seconds)", min_width=100)
        end = gr.Number(0, minimum=0, label="To (seconds)", min_width=100, info="0 is the end.")
    timing.input(
        lambda how: (gr.update(visible=how != "none"), gr.update(visible=how in ("auto", "loose"))),
        timing, [tempo, tightness], show_progress="hidden",
    )
    return SimpleNamespace(upload=upload, typed=typed, button=open_button, part=[timing, tempo, tightness, start, end])


def piece_viewer(message: str = "Choose a sound file to begin.", name: str = "pieces"):
    """Draw the text about the recording and the waveform with its pieces."""
    info = gr.Markdown(message)
    viewer = gr.HTML(
        "", html_template=PIECES_HTML, css_template=PIECES_CSS,
        js_on_load=PIECES_SCRIPT, elem_id=name,
    )
    return info, viewer


def connect_source(
    steps: SimpleNamespace, fields: SimpleNamespace, info, viewer,
    controls: dict[str, gr.components.Component], seed,
) -> SimpleNamespace:
    """Join the fields, the controls and the waveform of one recording.

    ``controls`` are the ones that ``steps`` reads. Returns the states with
    the open recording, and the event that cuts again.
    """
    source_state = gr.State(None)
    opened_state = gr.State(None)
    excluded_state = gr.State([])
    values = list(controls.values())
    upload, typed, part = fields.upload, fields.typed, fields.part
    cut_shown = [opened_state, excluded_state, info, viewer]
    shown = [source_state, *cut_shown]
    upload.upload(steps.open_file, [upload, *part, *values], shown, **SOURCE_QUEUE)
    upload.clear(
        lambda: steps.closed("Choose a sound file to begin."), None, shown, **SOURCE_QUEUE
    )
    gr.on(
        [fields.button.click, typed.submit], steps.open_typed, [typed, *part, *values], shown,
        **SOURCE_QUEUE,
    )
    # Only the way that was used last keeps showing a file.
    upload.upload(lambda: "", None, typed, show_progress="hidden")
    gr.on(
        [fields.button.click, typed.submit], lambda: None, None, upload, show_progress="hidden"
    )
    gr.on(
        [
            # Not "release": the arrow keys and the number field do not send it.
            part[0].input, part[2].change,
            *(e for field in (part[1], *part[3:]) for e in (field.submit, field.blur)),
        ],
        steps.change_part, [source_state, opened_state, *part, *values], cut_shown,
        show_progress="hidden", trigger_mode="always_last", **SOURCE_QUEUE,
    )
    # A tempo is usually chosen in order to cut by it, and without one the
    # beat grid cannot be used. The person can still choose another way.
    part[0].input(
        lambda how, cut: {"steady": "beats", "loose": "beats"}.get(
            how, "hits" if how == "none" and cut == "beats" else cut
        ),
        [part[0], controls["cut.method"]], controls["cut.method"], show_progress="hidden",
    ).then(
        lambda cut, order: [gr.update(visible=is_shown(key, cut, order)) for key in SHOWN_FOR],
        [controls["cut.method"], controls["order.method"]],
        [controls[name] for name in SHOWN_FOR], show_progress="hidden",
    )
    # The waveform follows the settings for cutting. Making loops does
    # not: that waits for the button.
    recutting = dict(
        fn=steps.recut, inputs=[opened_state, *values], outputs=cut_shown,
        show_progress="hidden", trigger_mode="always_last", **SOURCE_QUEUE,
    )
    cut_controls = [c for name, c in controls.items() if name.startswith("cut.")]
    gr.on([c.change for c in [*cut_controls, seed]], **recutting)
    methods = [controls["cut.method"], controls["order.method"]]
    gr.on(
        [m.input for m in methods],
        lambda cut, order: [gr.update(visible=is_shown(key, cut, order)) for key in SHOWN_FOR],
        methods, [controls[name] for name in SHOWN_FOR], show_progress="hidden",
    )
    viewer.select(
        steps.exclude, opened_state, excluded_state, show_progress="hidden",
        trigger_mode="multiple", **SOURCE_QUEUE,
    )
    return SimpleNamespace(
        source=source_state, opened=opened_state, excluded=excluded_state, recutting=recutting
    )


def fill_recipe(values: dict, names: list[str]) -> list:
    """Updates that put the values of a preset into the controls. Controls
    for the whole loop, whose names have no full stop, stay as they are."""
    cut, order = values["cut.method"], values["order.method"]
    return [
        gr.update(value=values[name], visible=is_shown(name, cut, order))
        if "." in name else gr.skip()
        for name in names
    ]


def check_open(opened, part: tuple, settings: SliceSettings, name: str = "") -> None:
    """Refuse to make anything while the page does not show what is used."""
    of = f" of recording {name}" if name else ""
    if opened is None:
        raise ValueError(f"Open a sound file{f' for {name}' if name else ''} first, and wait until it is shown.")
    if opened.part != part:
        raise ValueError(
            f"The timing, source tempo, tightness, From or To{of} on the page is not in use. "
            "Correct the field, press Enter in it, and wait until the waveform shows the part."
        )
    if not session.same_cut(opened.pieces, opened.material, settings):
        raise ValueError(
            f"The pieces{of} on the page do not match the settings yet. Wait until the "
            "waveform shows the new cut, and then press the button again."
        )


def results_area() -> tuple[gr.State, gr.Markdown]:
    """Draw the favourites and the finished variations.

    Returns the state that takes a new set, and the text above the players.
    """
    set_state = gr.State(None)
    marks_state = gr.State({})
    ticked_state = gr.State([])

    # The marks and ticks are kept here and not read from the browser, which
    # may not yet show the result of the previous click.
    def tick(ticked, event: gr.SelectData):
        ticked = [label for label in ticked if label != event.value]
        if event.selected:
            ticked.append(event.value)
        return ticked, gr.update(value=ticked)

    def save(marks, ticked, folder, project, mix):
        with explained():
            ticked = [label for label in ticked if label in marks]
            if not ticked:
                raise ValueError("Mark or tick at least one favourite first.")
            destination = session.favourites_folder(folder)
            saved, marks, problem = session.save_favourites(
                marks, ticked, destination, project, mix
            )
        parts = []
        if saved:
            parts.append("Saved:\n\n" + "\n".join(f"- `{path}`" for path in saved))
        if problem:
            parts.append(f"**Not everything was saved.** {problem}")
        ticked = [label for label in ticked if label in marks]
        return marks, ticked, gr.update(choices=list(marks), value=ticked), "\n\n".join(parts)

    gr.Markdown("## Favourites")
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
    with gr.Row():
        project = gr.Checkbox(
            False, label="Also save an Audacity project",
            info="One file ending in .aup3 for each favourite, to open and mix in Audacity 3.7 or 4. "
            "It has one track for each recording or voice.",
        )
        mix = gr.Checkbox(
            False, label="Add the mix to the project, muted",
            info="Only for comparison. It is the sum of the other tracks, without Make room. "
            "This works only together with the choice on the left.",
        )
    report = gr.Markdown()
    gr.Markdown(
        "## Listen\nEvery player repeats its loop, and starting one stops the "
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

    save_button.click(
        save, [marks_state, ticked_state, folder, project, mix],
        [marks_state, ticked_state, chosen, report], **FAVOURITES_QUEUE,
    )
    chosen.select(
        tick, ticked_state, [ticked_state, chosen], show_progress="hidden",
        trigger_mode="multiple", **FAVOURITES_QUEUE,
    )
    return set_state, status
