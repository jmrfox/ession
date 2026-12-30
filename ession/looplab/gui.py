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
import itertools
import logging
import os
import sys
import tempfile
from pathlib import Path

# These must be set before Gradio is imported.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import gradio as gr

from ession import compiled
from ession.audio import Audio
from ession.kit.gui import kit_tab
from ession.kit.gui_workbench import Desk, workbench_tab
from ession.looplab import session
from ession.looplab.gui_interaction import interaction_tab
from ession.looplab.gui_parts import (
    SOURCE_QUEUE,
    check_open,
    connect_source,
    explained,
    fill_recipe,
    piece_viewer,
    recipe_controls,
    results_area,
    source_inputs,
    source_steps,
)
from ession.looplab.render import STYLES
from ession.looplab.slicer import COMPARE, PRESETS, preset_settings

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


def _not_a_reset(record: logging.LogRecord) -> bool:
    """False for messages about a connection that the browser closed.

    Browsers do that whenever they stop loading a sound early. Python on
    Windows reports each one at length, although nothing is wrong.
    """
    return not (record.exc_info and record.exc_info[0] is ConnectionResetError)


def _loop_controls(start: dict) -> dict[str, gr.components.Component]:
    """Draw the controls for the whole loop."""
    made: dict[str, gr.components.Component] = {}
    with gr.Accordion("Loop", open=True):
        made["compare"] = gr.Dropdown(
            [(text, key) for key, text in COMPARE.items()], value=start["compare"],
            label="What differs between the variations",
        )
        made["variations"] = gr.Slider(1, 24, start["variations"], step=1, label="Variations")
        with gr.Row():
            made["bars"] = gr.Number(
                0, precision=0, minimum=0, label="Bars", min_width=100, info="0 is automatic."
            )
            made["tempo"] = gr.Number(
                0, minimum=0, label="Project tempo (BPM)", min_width=100,
                info="The grid of the loop. 0 takes the source tempo, or 120 if there is none.",
            )
            made["seed"] = gr.Number(
                0, precision=0, minimum=0, label="Seed", min_width=100,
                info="The same seed gives the same loops.",
            )
    return made


def _one_recording(work: Path, numbers: itertools.count) -> None:
    """The tab that makes loops from one recording."""

    def read(values, excluded=()):
        return session.slice_settings(dict(zip(controls, values)), tuple(excluded))

    def use_preset(name):
        """Fill in the controls. Loop length, tempo, seed and so on stay."""
        return [PRESETS[name].help, *fill_recipe(preset_settings(name).values(), list(controls))]

    def make(opened, excluded, preset, fmt, timing, tempo, tightness, start, end, *values):
        yield gr.skip(), "**Making variations.**"
        try:
            with explained():
                settings = read(values, excluded)
                check_open(opened, (timing, tempo, tightness, start, end), settings)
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

    steps = source_steps(work, numbers, read)
    with gr.Row():
        with gr.Column(scale=1, min_width=340):
            gr.Markdown("## Source")
            fields = source_inputs()
            gr.Markdown("## Settings")
            preset = gr.Dropdown(
                [(p.label, name) for name, p in PRESETS.items()], value="rearrange",
                label="What do you want to do?",
                info="This fills in the controls below. You can change all of them.",
            )
            preset_help = gr.Markdown(PRESETS["rearrange"].help)
            make_button = gr.Button("Make variations", variant="primary")
            again_button = gr.Button("Make different ones (next seed)")
            start = preset_settings("rearrange").values()
            controls = {**recipe_controls(start), **_loop_controls(start)}
            fmt = gr.Radio(
                list(Audio.FORMATS), value="wav", label="File format",
                info="MP3 adds a short silence, so MP3 loops do not repeat cleanly.",
            )
            with gr.Accordion("Auto kit (in development)", open=False):
                gr.Markdown(
                    "A separate, older feature. It gives every loop fixed drum roles and may "
                    "add a synthesized kick, so different recordings can sound alike. It uses "
                    "the whole recording, its own estimate of the tempo unless you type one, and the seed and "
        "project tempo above. "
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
            info, viewer = piece_viewer()
            set_state, status = results_area()

    seed = controls["seed"]
    values = list(controls.values())
    states = connect_source(steps, fields, info, viewer, controls, seed)
    preset.input(use_preset, preset, [preset_help, *values], show_progress="hidden")
    making = dict(
        fn=make, inputs=[states.opened, states.excluded, preset, fmt, *fields.part, *values],
        outputs=[set_state, status], show_progress="hidden",
    )
    make_button.click(**making, **SOURCE_QUEUE)
    again_button.click(
        lambda number: int(number or 0) + 1, seed, seed, show_progress="hidden"
    ).then(**states.recutting).then(**making, **SOURCE_QUEUE)
    auto_button.click(
        make_auto,
        [states.source, fields.part[1], fmt, style, auto_variations, auto_bars,
         controls["tempo"], density, destruction, drift, seed],
        [set_state, status], show_progress="hidden",
    )


def build_page(work: Path, desk: Desk | None = None) -> gr.Blocks:
    """The page. Everything it makes before saving goes into ``work``."""
    numbers = itertools.count(1)
    with gr.Blocks(title="Loop lab", analytics_enabled=False, fill_width=True) as page:
        gr.Markdown(
            "# Loop lab\nCut recordings into pieces and make new loops from them. "
            "Everything you hear comes from your recordings.\n\n"
            "**Two tempos.** The *source tempo* belongs to one recording. It can be steady, loose "
            "(a human player) or missing. The *project tempo* is the one grid that all results share, and it is always set."
        )
        with gr.Tab("One recording"):
            _one_recording(work, numbers)
        with gr.Tab("Two recordings"):
            interaction_tab(work, numbers)
        with gr.Tab("Song kit"):
            kit_tab()
        with gr.Tab("Play a kit"):
            workbench_tab(desk or Desk(work))
    return page


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="loop_lab_gui", description="Open the loop lab as a page in your browser."
    )
    parser.add_argument("--port", type=int, default=None, help="Port number (default: a free one from 7860)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser")
    args = parser.parse_args(argv)
    logging.getLogger("asyncio").addFilter(_not_a_reset)
    try:
        compiled.prepare(lambda: print(
            "Preparing the sound analysis (once after an installation, about a minute).", flush=True))
    except compiled.StoreError as err:
        print(err, file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="ession_loop_lab_", ignore_cleanup_errors=True) as name:
        work = Path(name).resolve()
        # Gradio keeps uploaded files here instead of in a lasting folder.
        os.environ["GRADIO_TEMP_DIR"] = str(work / "gradio")
        print("Press Ctrl+C here to stop. Loops that you did not save are then deleted.")
        # Fonts already on the computer, so that none are fetched from Google.
        fonts = {"font": ["system-ui", "sans-serif"], "font_mono": ["ui-monospace", "monospace"]}
        desk = Desk(work)
        desk.workers.wake()  # it needs some seconds, which nobody has to wait for now
        try:
            build_page(work, desk).launch(
                **LAUNCH,
                server_port=args.port,
                inbrowser=not args.no_browser,
                allowed_paths=[str(work)],
                theme=gr.themes.Default(**fonts),
                css=CSS,
                head=HEAD,
            )
        finally:
            desk.close()
    return 0
