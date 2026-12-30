"""The tab of the loop lab's page that makes a song kit from a folder."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import gradio as gr

from ession.kit.build import MOST_SOUNDS, KitSettings, listen_to, make_kit
from ession.kit.cli import PROJECT, project_name, report
from ession.kit.listen import KINDS, Heard, find_files, unique_names
from ession.kit.recipes import GROUPS
from ession.looplab.gui_parts import explained
from ession.looplab.session import typed_path

KITS = PROJECT / "audio" / "kits"
COLUMNS = ["File", "Kind", "Tempo", "Hits per second", "Brightness (hertz)", "Length used (seconds)"]


def places(folder: str, files: list[str] | None) -> list[Path]:
    """The folder that was typed, and the files that were dropped."""
    out = [Path(f) for f in files or []]
    if (folder or "").strip():
        out.append(typed_path(folder))
    if not out:
        raise ValueError("Type a folder or drop some sound files first.")
    return out


def names_of(folder: str, files: list[str] | None) -> list[str]:
    """The names of the files that can be read. Nothing while a folder is still being typed."""
    try:
        return list(unique_names(find_files(places(folder, files))[0]))
    except (ValueError, OSError):
        return []


def heard_rows(heard: list[Heard]) -> list[list]:
    return [[h.name, KINDS[h.kind] + (" (corrected)" if h.corrected else ""),
             f"{h.tempo:.1f}" if h.tempo else "none", round(h.density, 1), round(h.brightness),
             round(h.seconds, 1)] for h in heard]


def run(folder: str, files: list[str] | None, name: str, settings: KitSettings,
        progress: Callable[[float, str], None], kits: Path = KITS) -> tuple[str, list[list]]:
    """Make a kit. Returns a text about the result, and one row for every sound."""
    chosen = places(folder, files)
    typed = (name or "").strip()
    if typed and Path(typed).name != typed:
        raise ValueError("The name of the project must be a plain name, without a folder.")
    title = typed or (project_name([typed_path(folder)]) if (folder or "").strip() else "kit")
    out = kits / title
    if files:
        # Dropped files lie in a folder that is deleted when the page stops. Copies
        # beside the project make it possible to repeat a sound later.
        before = unique_names(find_files(chosen)[0])
        kept = out / "recordings"
        kept.mkdir(parents=True, exist_ok=True)
        for i, path in enumerate(chosen[: len(files)]):
            target = kept / path.name
            if not target.exists() or target.read_bytes() != path.read_bytes():
                number = 2
                while target.exists():
                    target, number = kept / f"{path.stem} ({number}){path.suffix}", number + 1
                shutil.copyfile(path, target)
            before = {n: target.resolve() if p == path.resolve() else p for n, p in before.items()}
            chosen[i] = target
        # A copy can have another name. What was said about a file moves along.
        now = {p: n for n, p in unique_names(find_files(chosen)[0]).items()}
        renamed = {n: now[p] for n, p in before.items()}
        settings = replace(settings, structure=tuple(renamed.get(n, n) for n in settings.structure),
                           kinds={renamed.get(n, n): kind for n, kind in settings.kinds.items()})
    kit = make_kit(chosen, out, settings, progress, title)
    lines = [f"**Finished.** Open this project in Audacity:\n\n`{kit.project}`"]
    lines += report(kit.summary)
    if kit.stems:
        lines.append(f"WAV files: `{kit.stems}`")
    rows = [[s["bars"], ", ".join(s["tracks"]), ", ".join(s["sources"])]
            for s in kit.summary["sounds"]]
    return "\n\n".join(lines), rows


def kit_tab() -> None:
    """Draw the tab and join its parts."""
    gr.Markdown(
        "Choose a folder or drop sound files, and press the button. You get **one Audacity project** "
        "with many different sounds, all made from your recordings and all at one tempo. Each sound has "
        "its own track, starts at time 0 and repeats without a gap. All tracks are muted, so release "
        "the mute button of those that you want to hear. No other setting is needed."
    )
    corrections = gr.State({})
    with gr.Row():
        with gr.Column(scale=1, min_width=340):
            folder = gr.Textbox(label="Folder with sound files", placeholder="D:/Sounds")
            files = gr.File(label="Or drop files here", file_count="multiple", height=140)
            make_button = gr.Button("Make the project", variant="primary")
            again_button = gr.Button("Again, but different (next seed)")
            structure = gr.CheckboxGroup(
                [], label="Files that keep their rhythm",
                info="The hits of these files stay in their order and at their times, and most other sounds "
                     "follow them. Drum loops with a clear rhythm are good choices.")
            with gr.Row():
                sounds = gr.Slider(0, MOST_SOUNDS, 0, step=1, label="How many sounds", min_width=140,
                                   info="0 depends on the number of files.")
                wild = gr.Slider(0, 1, 0.5, step=0.05, label="How wild", min_width=140,
                                 info="0 stays close to the recordings.")
            with gr.Row():
                tempo = gr.Number(0, minimum=0, label="Tempo (BPM)", min_width=90, info="0 is automatic.")
                bars = gr.Dropdown([1, 2, 4, 8, 16], value=8, label="Bars", min_width=90,
                                   info="Usual length, with a small change halfway.")
                seed = gr.Number(1, precision=0, minimum=0, label="Seed", min_width=90,
                                 info="Same seed, same set.")
            versions = gr.Dropdown(
                [("Automatic, up to 8", -1), ("None", 0), *((str(n), n) for n in (2, 4, 8, 12, 16))], value=-1,
                label="Sounds with a calm and an intense version",
                info="Each gets two extra tracks of the same length, for the quiet and the full parts of a song.")
            with gr.Accordion("Which kinds of sounds", open=False):
                groups = gr.CheckboxGroup(
                    [(f"{label}: {text}", key) for key, (label, _, text) in GROUPS.items()],
                    value=list(GROUPS), show_label=False)
            with gr.Accordion("Project file", open=False):
                name = gr.Textbox(label="Name", placeholder="The name of the folder")
                stems = gr.Checkbox(False, label="Also write every track as a WAV file")
        with gr.Column(scale=2, min_width=480):
            status = gr.Markdown("The result is shown here.", min_height=90)  # room for the progress
            made = gr.Dataframe(headers=["Bars", "Tracks", "Made from"], interactive=False,
                                label="Sounds", wrap=True)
            with gr.Accordion("What ession hears in the files (optional)", open=False):
                gr.Markdown(
                    "Each file gets a kind, which decides what it is used for. If one is wrong, "
                    "correct it here before you make the project.")
                listen_button = gr.Button("Only listen to the files")
                table = gr.Dataframe(headers=COLUMNS, interactive=False, label="Recordings", type="array")
                with gr.Row():
                    wrong = gr.Dropdown([], label="File", min_width=200)
                    kind = gr.Dropdown([(text, key) for key, text in KINDS.items()], value="loop",
                                       label="Its real kind", min_width=160)
                    correct_button = gr.Button("Correct it", min_width=100)

    controls = [corrections, structure, sounds, wild, tempo, bars, seed, groups, stems, versions]

    def read(kinds, structure, sounds, wild, tempo, bars, seed, groups, stems, versions):
        return KitSettings(float(tempo) if tempo else None, int(sounds), int(bars), float(wild), int(seed or 0),
                           tuple(g for g in GROUPS if g in groups), bool(stems), dict(kinds),
                           tuple(structure or ()), versions=None if versions is None or versions < 0 else int(versions))

    def make(folder, files, name, *values, progress=gr.Progress()):
        with explained():
            return run(folder, files, name, read(*values), lambda share, text: progress(share, desc=text))

    def hear(folder, files, *values, progress=gr.Progress()):
        with explained():
            heard, skipped = listen_to(places(folder, files), read(*values),
                                       lambda share, text: progress(share, desc=text))
        for skipped_name, why in skipped.items():
            gr.Warning(f"Skipped {skipped_name}: {why}.")
        return heard_rows(heard), gr.update(choices=[h.name for h in heard], value=heard[0].name)

    def correct(kinds, name, kind, rows):
        if not name:
            raise gr.Error("Listen to the files first, then choose one.", print_exception=False)
        rows = [[*row[:1], f"{KINDS[kind]} (corrected)", *row[2:]] if row[0] == name else row for row in rows]
        return {**kinds, name: kind}, rows

    making = dict(fn=make, inputs=[folder, files, name, *controls], outputs=[status, made],
                  show_progress_on=status, concurrency_id="kit", concurrency_limit=1)
    make_button.click(**making)
    again_button.click(lambda n: int(n or 0) + 1, seed, seed, show_progress="hidden").then(**making)
    listen_button.click(hear, [folder, files, *controls], [table, wrong],
                        concurrency_id="kit", concurrency_limit=1)
    correct_button.click(correct, [corrections, wrong, kind, table], [corrections, table], show_progress="hidden")
    # Corrections belong to the files that were chosen when they were made.
    def other_files(folder, files):
        return {}, [], gr.update(choices=[], value=None), gr.update(choices=names_of(folder, files), value=[])

    for source in (folder, files):
        source.change(other_files, [folder, files], [corrections, table, wrong, structure], show_progress="hidden")
