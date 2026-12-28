"""What the loop lab's browser page does when a button is pressed.

Nothing here draws the page or needs Gradio (see
:mod:`ession.looplab.gui` for that), so it can be tested on its own.

Terms used here:

- A **set** is the group of variations made by one press of the button.
  Each set is written to its own folder inside a temporary work folder.
- A **favourite** is one variation, with its mix and all its layers, that
  the person marked. Saving copies the files that were played, so what
  is saved is exactly what was heard.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import soundfile as sf
from matplotlib.figure import Figure

from ession.audio import Audio
from ession.decoding import READABLE, shape
from ession.looplab.analysis import SourceAnalysis, analyze, with_tempo
from ession.looplab.autokit_cli import default_out_dir, fit_mp3
from ession.looplab.cutting import Material, PieceSet, describe_timing, prepare
from ession.looplab.interaction import (
    InteractionSettings,
    RecordingSettings,
    common_rate,
    make_interactions,
)
from ession.looplab.interaction_output import (
    mp3_rate,
    render_interactions_page,
    write_interactions,
)
from ession.looplab.output import render_page, write_loops
from ession.looplab.pitch_track import note_name
from ession.looplab.project import save_project
from ession.looplab.render import LoopSettings, make_loops, style_tempo
from ession.looplab.slice_output import credit_of, render_slices_page, write_slices
from ession.looplab.slicer import SliceSettings, key_remark, make_slices

PROJECT = Path(__file__).resolve().parents[2]
"""The project folder. Typed paths that are not complete start here."""

DEFAULT_FAVOURITES = PROJECT / "audio" / "favourites"
"""Where favourites are saved by default. Git ignores ``audio/``."""

PAGES = {
    "slices": render_slices_page, "interaction": render_interactions_page, None: render_page
}
"""The function that draws the listening page of each kind of set."""

BAND_NAMES = {"low": "Low", "mid": "Middle", "high": "High"}
BAND_COLOURS = {"low": "#257de0", "mid": "#f47230", "high": "#00b894"}


@dataclass
class Source:
    """A sound file that has been read."""

    path: Path
    audio: Audio

    @cached_property
    def analysis(self) -> SourceAnalysis:
        """The analysis for the auto kit, made when it is first needed."""
        return analyze(self.audio)

    @property
    def name(self) -> str:
        return self.path.name


@dataclass
class LoopSet:
    """The files of one set and the summary that :func:`write_loops` returns."""

    number: int
    folder: Path
    summary: dict


@dataclass
class Favourite:
    """One marked variation: its entry in the summary of its set."""

    loops: LoopSet
    entry: dict

    @property
    def label(self) -> str:
        e = self.entry
        return (
            f"Set {self.loops.number}: {e['style']} {e['variation']}, "
            f"{e['tempo']:g} BPM, from {self.loops.summary['source']}"
        )


def typed_path(text: str) -> Path:
    """A path as a person types or pastes it.

    Windows puts quotation marks around a path copied with "Copy as
    path"; they are removed. A path that is not complete starts at the
    project folder.
    """
    cleaned = (text or "").strip().strip("\"'").strip()
    if not cleaned:
        raise ValueError("Type the path of a file or folder first.")
    return PROJECT / Path(cleaned).expanduser()


def load_source(path: str | Path) -> Source:
    """Read a sound file. The file itself is never changed."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"There is no file {path}")
    if path.suffix.lower() not in READABLE:
        raise ValueError("Use a sound file, such as WAV, FLAC, MP3 or M4A.")
    try:
        channels = shape(path).channels
        if channels > 2:
            raise ValueError(
                f"{path.name} has {channels} channels. Only mono (1) and stereo (2) "
                "files can be used, so mix it down to stereo first."
            )
        audio = Audio.read(path)
    except sf.LibsndfileError as err:
        raise ValueError(
            f"{path.name} could not be read as sound. It may be damaged, or be "
            "another kind of file with a sound file's name."
        ) from err
    return Source(path, audio)


def corrected(source: Source, tempo: float | None) -> SourceAnalysis:
    """The analysis with the tempo shown on the page.

    An empty field, 0 (which the page shows for an empty field), or the estimate as the page shows it (rounded to two
    decimals), keeps the unrounded estimate.
    """
    estimate = source.analysis.tempo
    if not tempo or (estimate is not None and abs(tempo - estimate) < 0.0051):
        return source.analysis
    return with_tempo(source.analysis, tempo)


def loop_settings(
    style: str, variations: float, bars: str, loop_tempo: float | None,
    density: float, destruction: float, drift: float, seed: float | None,
) -> LoopSettings:
    """Turn the values of the page's controls into checked settings.

    ``style`` may be ``"both"``, ``bars`` may be ``"auto"``, and a loop
    tempo of 0 means that the loops follow the source.
    """
    if seed is not None and seed < 0:
        raise ValueError("The seed must be 0 or a positive whole number.")
    settings = LoopSettings(
        variations=int(variations),
        bars=None if bars == "auto" else int(bars),
        tempo=loop_tempo or None,
        density=density,
        destruction=destruction,
        drift=drift,
        seed=int(seed or 0),
    )
    if style != "both":
        settings.styles = (style,)
    settings.validate()
    return settings


def make_set(
    source: Source, settings: LoopSettings, fmt: str, work: Path,
    source_tempo: float | None = None,
) -> LoopSet:
    """Make a set of loops in a new folder inside ``work``."""
    if fmt == "mp3":
        audio = fit_mp3(source.audio)
        if audio is not source.audio:
            # The analysis holds sample positions, so a source at a new
            # sample rate is analysed again. The first tempo is kept.
            shown = source_tempo or source.analysis.tempo
            source = Source(source.path, audio)
            source_tempo = shown
    analysis = corrected(source, source_tempo)
    variations = make_loops(analysis, settings)
    folder = new_folder(work, "set", always_number=True)
    summary = write_loops(variations, folder, analysis, settings, fmt, source.name)
    return LoopSet(int(folder.name.rpartition("_")[2]), folder, summary)


def new_folder(parent: Path, name: str, always_number: bool = False) -> Path:
    """Create and return a folder that did not exist: ``name``, ``name_2``, ..."""
    parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        plain = number == 1 and not always_number
        folder = parent / (name if plain else f"{name}_{number}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            number += 1


def save_favourite(
    favourite: Favourite, destination: Path, project: bool = False, mix: bool = False
) -> Path:
    """Copy one favourite into a new folder inside ``destination``.

    The folder gets the mix, every layer, ``loops.json`` (all settings
    and the source's credit) and ``index.html``, a page to play it.
    With ``project`` it also gets an Audacity project with one track for
    each recording or voice, and with ``mix`` that project has the mix as a
    muted track. Returns the folder. Nothing that already exists is
    overwritten.
    """
    entry, summary = favourite.entry, favourite.loops.summary
    stem = summary.get("folder_name") or default_out_dir(Path(summary["source"])).name
    # A folder name with a full stop (147.4) is fine on every system.
    name = (
        f"{stem}_{entry['style']}_{entry['tempo']:g}bpm"
        f"_seed{summary['settings']['seed']}_v{entry['variation']}"
    )
    folder = new_folder(destination, re.sub(r"[^\w.-]+", "_", name))
    try:
        for file in entry["files"].values():
            shutil.copy2(favourite.loops.folder / file, folder / file)
        own = {**summary, "variations": [entry]}
        (folder / "loops.json").write_text(json.dumps(own, indent=2), encoding="utf-8")
        (folder / "index.html").write_text(PAGES[own.get("kind")](own), encoding="utf-8")
        if project:
            save_project(folder, own, [entry], mix=mix)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)  # only the folder made above
        raise
    return folder


def save_favourites(
    marks: dict[str, Favourite], ticked: list[str], destination: Path,
    project: bool = False, mix: bool = False,
) -> tuple[list[Path], dict[str, Favourite], str]:
    """Save the ticked favourites and take them out of ``marks``.

    Returns the new folders, the favourites that are still to be saved,
    and the reason why saving stopped early (empty if it did not). What
    was saved before a problem is not offered again, so that trying again
    does not save it twice.
    """
    saved, left = [], dict(marks)
    for label in ticked:
        try:
            saved.append(save_favourite(marks[label], destination, project, mix))
        except (OSError, ValueError) as err:
            return saved, left, f"{label} could not be saved: {err}"
        del left[label]
    return saved, left, ""


def favourites_folder(text: str) -> Path:
    """The folder to save in: the typed one, or the default if empty."""
    folder = typed_path(text) if (text or "").strip() else DEFAULT_FAVOURITES
    if folder.exists() and not folder.is_dir():
        raise ValueError(f"{folder} is a file, not a folder.")
    return folder


def describe(source: Source, tempo: float | None, loop_tempo: float | None) -> str:
    """What the analysis found, as Markdown text for the page."""
    analysis = corrected(source, tempo)
    found = analysis.summary()
    hits = found["hits"]
    lines = [
        f"**{source.name}**: {found['duration_seconds']:.2f} seconds, "
        f"{source.audio.sample_rate} samples per second."
    ]
    if analysis.has_clear_hits:
        lines.append(
            f"Hits found: {hits['low']} low, {hits['mid']} middle, {hits['high']} high."
        )
    if source.analysis.tempo is not None:
        lines.append(f"Estimated tempo: {source.analysis.tempo:.2f} BPM.")
    speeds = [
        f"{style} at {style_tempo(analysis.tempo, style, loop_tempo or None):g} BPM"
        for style in LoopSettings().styles
    ]
    lines.append(f"The loops will play: {', '.join(speeds)}.")
    credit = source.audio.metadata.get("comment") or source.audio.metadata.get("artist")
    if credit:
        lines.append(f"Credit in the file: {credit}")
    return "\n\n".join([*lines, *analysis.notes])


def draw_source(analysis: SourceAnalysis) -> Figure:
    """The waveform, with the hits of each band in a row of their own below."""
    data = analysis.audio.data
    duration = analysis.audio.duration
    fig = Figure(figsize=(11, 3.6), layout="constrained", facecolor="white")
    wave, rows = fig.subplots(2, 1, sharex=True, height_ratios=(3, 1.3))

    # At most 2000 columns, each drawn from its lowest to its highest sample.
    edges = np.unique(np.linspace(0, len(data), 2001).astype(int))[:-1]
    low = np.minimum.reduceat(data.min(axis=1), edges)
    high = np.maximum.reduceat(data.max(axis=1), edges)
    times = edges / analysis.sample_rate
    wave.fill_between(times, low, high, color="#666666", linewidth=0.4)
    wave.set_ylabel("Amplitude")
    title = "Waveform and detected hits"
    # More beats than this would hide the waveform.
    if 0 < len(analysis.beat_starts) <= 80:
        for beat in analysis.beat_starts / analysis.sample_rate:
            wave.axvline(beat, color="#9c9c9c", linewidth=0.7, linestyle=":", zorder=0)
        title += f" (dotted lines: beats at {analysis.tempo:.2f} BPM)"
    wave.set_title(title, loc="left", fontsize=10, color="#191919")

    for row, band in enumerate(BAND_NAMES):
        starts = [h.start / analysis.sample_rate for h in analysis.by_band(band)]
        rows.vlines(starts, row - 0.38, row + 0.38, color=BAND_COLOURS[band], linewidth=1.8)
    rows.set_yticks(range(3), [f"{name} hits" for name in BAND_NAMES.values()])
    rows.set_ylim(-0.5, 2.5)
    rows.set_xlim(0, duration)
    rows.set_xlabel("Time in the source (seconds)")
    for ax in (wave, rows):
        ax.tick_params(colors="#666666", labelsize=8, length=0)
        ax.spines[:].set_visible(False)
        ax.xaxis.label.set_color("#666666")
        ax.yaxis.label.set_color("#666666")
    return fig


# ── The slicer ──────────────────────────────────────────────────


def open_part(
    source: Source, tempo: float | None, start: float | None, end: float | None,
    timing: str = "auto", tightness: float = 0.5,
) -> Material:
    """The chosen part of a source. 0 or an empty field means "measure it"
    for the tempo and "until the end" for ``end``."""
    return prepare(
        source.audio, source.name, tempo or None, start or 0.0, end or None, timing, tightness
    )


def slice_settings(values: dict[str, object], excluded: tuple[int, ...] = ()) -> SliceSettings:
    """Turn the values of the page's controls into checked settings."""
    settings = SliceSettings(excluded=tuple(excluded))
    for name, value in values.items():
        if value is None:
            if name not in ("tempo", "bars", "seed"):
                raise ValueError(f"The field {name} is empty.")
            value = 0
        settings.set(name, value)
    settings.validate()
    return settings


def same_cut(pieces: PieceSet | None, material: Material, settings: SliceSettings) -> bool:
    """True if ``pieces`` is what these settings would cut."""
    return (
        pieces is not None and pieces.material is material and pieces.settings == settings.cut
        and (settings.cut.method != "grains" or pieces.seed == settings.seed)
    )


def make_slice_set(
    pieces: PieceSet, settings: SliceSettings, fmt: str, work: Path, preset: str = ""
) -> LoopSet:
    """Make a set of loops in a new folder inside ``work``."""
    variations = make_slices(pieces, settings)
    folder = new_folder(work, "set", always_number=True)
    summary = write_slices(variations, folder, pieces, settings, fmt, preset)
    return LoopSet(int(folder.name.rpartition("_")[2]), folder, summary)


def interaction_settings(
    values: dict[str, object], recipes: list[SliceSettings], volumes: list[float]
) -> InteractionSettings:
    """Turn the controls for several recordings into checked settings.

    ``values`` holds the controls of the interactions and of the project.
    ``recipes`` holds how each recording is cut, ordered and treated.
    """
    settings = InteractionSettings(recordings=[
        RecordingSettings(r.cut, r.order, r.treat, r.excluded, float(volume or 0))
        for r, volume in zip(recipes, volumes, strict=True)
    ])
    for name, value in values.items():
        if value is None and name not in ("tempo", "bars", "seed", "rate"):
            raise ValueError(f"The field {name} is empty.")
        settings.set(name, 0 if value is None else value)
    settings.validate()
    return settings


def make_interaction_set(
    sets: list[PieceSet], settings: InteractionSettings, fmt: str, work: Path, preset: str = ""
) -> LoopSet:
    """Make a set of variations from several recordings in a new folder."""
    if fmt == "mp3":
        settings.rate = mp3_rate(common_rate(sets, settings))
    made = make_interactions(sets, settings)
    folder = new_folder(work, "set", always_number=True)
    summary = write_interactions(made, folder, sets, settings, fmt, preset)
    return LoopSet(int(folder.name.rpartition("_")[2]), folder, summary)


def write_preview(material: Material, work: Path) -> Path:
    """Write the chosen part of the source for the browser to play.

    The pieces are played from this file. It is a 16-bit WAV file at the
    sample rate that is used, so that the cut points fit exactly.
    """
    path = new_folder(work, "source") / "part.wav"
    return Audio(material.audio.data, material.sample_rate, 16).write(path)


def piece_view(pieces: PieceSet, preview: Path, number: int) -> str:
    """What the browser needs to draw and play the pieces, as JSON text."""
    m, sr = pieces.material, pieces.material.sample_rate
    beats = []
    if m.tempo:
        beats = [round(b / sr, 5) for b in m.grid_lines(4, pieces.offset).tolist()]
    return json.dumps({
        "id": number,
        "file": preview.as_posix(),
        "rate": sr,
        "seconds": m.audio.duration,
        "fade": pieces.fade / sr,
        "beats": beats if len(beats) <= 2000 else [],
        "pieces": [
            {
                "start": round(p.start / sr, 6), "end": round(p.end / sr, 6),
                "level": round(p.level_db, 1), "silent": p.silent, "whole": p.extra,
                "pitch": None if p.pitch is None else note_name(p.pitch),
                "measured": p.clarity is not None,
            }
            for p in pieces.pieces
        ],
    })


def describe_pieces(pieces: PieceSet, settings: SliceSettings) -> str:
    """What was read and cut, as Markdown text for the page."""
    m = pieces.material
    lines = [
        f"**{m.name}**: {m.audio.duration:.2f} seconds, {m.sample_rate} samples per second. "
        f"Timing: {describe_timing(m)}. The recording is cut into **{len(pieces)} pieces**."
    ]
    if m.judgement:
        lines.append(m.judgement.text())
    credit = credit_of(m.audio)
    if credit:
        lines.append(f"Credit in the file: {credit.get('comment') or credit['artist']}")
    lines += [*m.notes, *pieces.notes]
    if remark := key_remark(pieces, settings.treat):
        lines.append(remark)
    return "\n\n".join(lines)
