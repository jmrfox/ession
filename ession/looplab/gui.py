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
import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

# These must be set before Gradio is imported.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import gradio as gr
import soundfile as sf

from ession.audio import Audio
from ession.looplab import session
from ession.looplab.render import LAYERS, STYLES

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

PLAYER_NAMES = {"mix": "Mix", "low": "Low", "perc": "Percussion", "texture": "Texture"}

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
        f"<div><span>{PLAYER_NAMES[layer]}</span>{player(loops.folder / entry['files'][layer])}</div>"
        for layer in ("mix", *LAYERS)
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


def build_page(work: Path) -> gr.Blocks:
    """The page. Everything it makes before saving goes into ``work``."""

    def open_source(path, loop_tempo):
        with explained():
            source = session.load_source(path)
            # The browser may only read files in the work folder, so the
            # source player gets a copy.
            copy = session.new_folder(work, "source") / f"source{source.path.suffix.lower()}"
            shutil.copyfile(source.path, copy)
            tempo = source.analysis.tempo
            return (
                source,
                0 if tempo is None else round(tempo, 2),
                session.describe(source, None, loop_tempo),
                session.draw_source(source.analysis),
                f"<div class='source'>{player(copy, loop=False)}</div>",
            )

    def open_typed(text, loop_tempo):
        with explained():
            path = session.typed_path(text)
        return open_source(path, loop_tempo)

    def show_tempo(source, tempo, loop_tempo):
        if source is None:
            return gr.skip(), gr.skip()
        with explained():
            analysis = session.corrected(source, tempo)
            return session.describe(source, tempo, loop_tempo), session.draw_source(analysis)

    def make(source, tempo, fmt, *controls):
        yield gr.skip(), "**Making variations.** This can take half a minute."
        try:
            with explained():
                if source is None:
                    raise ValueError("Choose a sound file first.")
                settings = session.loop_settings(*controls)
                loops = session.make_set(source, settings, fmt, work, tempo)
        except gr.Error:
            yield gr.skip(), ""
            raise
        yield loops, f"Set {loops.number}, made from {source.name} with seed {settings.seed}."

    def save(marks, chosen, folder):
        with explained():
            if not chosen:
                raise ValueError("Mark at least one variation as a favourite first.")
            destination = session.favourites_folder(folder)
            saved = []
            marks = dict(marks)
            for label in chosen:
                saved.append(session.save_favourite(marks[label], destination))
                del marks[label]
        report = "Saved:\n\n" + "\n".join(f"- `{path}`" for path in saved)
        return marks, gr.update(choices=list(marks), value=list(marks)), report

    with gr.Blocks(title="Loop lab", analytics_enabled=False, fill_width=True) as page:
        source_state = gr.State(None)
        set_state = gr.State(None)
        marks_state = gr.State({})
        gr.Markdown("# Loop lab\nTurn one recording into loops to layer in Audacity.")
        with gr.Row():
            with gr.Column(scale=1, min_width=340):
                gr.Markdown("## 1. Source")
                upload = gr.File(
                    label="Drop in a WAV, FLAC or MP3 file",
                    file_types=[f".{f}" for f in Audio.FORMATS], height=140,
                )
                typed = gr.Textbox(
                    label="Or type the path of a file", placeholder="D:/Sounds/break.wav"
                )
                open_button = gr.Button("Open this path")
                source_tempo = gr.Number(
                    label="Tempo of the source (BPM)",
                    info="Correct the estimate here if it is wrong. 0 means: use the estimate, if there is one.",
                    value=0,
                )
                gr.Markdown("## 2. Settings")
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
                bars = gr.Radio(
                    [("Automatic", "auto"), *((str(n), str(n)) for n in (1, 2, 4, 8, 16))],
                    value="auto", label="Bars", info="Automatic is 4, or 8 with drift.",
                )
                variations = gr.Slider(1, 8, 4, step=1, label="Variations of each style")
                with gr.Row():
                    seed = gr.Number(
                        0, precision=0, minimum=0, label="Seed", min_width=120,
                        info="The same seed gives the same loops.",
                    )
                    loop_tempo = gr.Number(
                        label="Loop tempo (BPM)", value=0, min_width=120,
                        info="0 means: follow the source.",
                    )
                fmt = gr.Radio(
                    list(Audio.FORMATS), value="wav", label="File format",
                    info="MP3 adds a short silence, so MP3 loops do not repeat cleanly.",
                )
                make_button = gr.Button("Make variations", variant="primary")
                again_button = gr.Button("Make different ones (next seed)")
            with gr.Column(scale=3, min_width=480):
                info = gr.Markdown("Choose a sound file to begin.")
                plot = gr.Plot(show_label=False)
                source_player = gr.HTML()
                gr.Markdown("## 3. Favourites")
                chosen = gr.CheckboxGroup(
                    [], label="Marked favourites",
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
                                gr.update(choices=list(marks), value=ticked),
                                "★ Marked as favourite",
                            )

                        mark_button.click(
                            mark, [marks_state, chosen], [marks_state, chosen, mark_button],
                            show_progress="hidden",
                        )

        shown = [source_state, source_tempo, info, plot, source_player]
        upload.upload(open_source, [upload, loop_tempo], shown)
        gr.on([open_button.click, typed.submit], open_typed, [typed, loop_tempo], shown)
        for field in (source_tempo, loop_tempo):
            gr.on(
                [field.submit, field.blur], show_tempo,
                [source_state, source_tempo, loop_tempo], [info, plot],
                show_progress="hidden",
            )
        controls = [
            source_state, source_tempo, fmt,
            style, variations, bars, loop_tempo, density, destruction, drift, seed,
        ]
        make_button.click(make, controls, [set_state, status], show_progress="hidden")
        again_button.click(
            lambda number: int(number or 0) + 1, seed, seed, show_progress="hidden"
        ).then(make, controls, [set_state, status], show_progress="hidden")
        save_button.click(
            save, [marks_state, chosen, folder], [marks_state, chosen, report]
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
