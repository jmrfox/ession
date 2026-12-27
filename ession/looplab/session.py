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
from pathlib import Path

import numpy as np
import soundfile as sf
from matplotlib.figure import Figure

from ession.audio import Audio
from ession.looplab.analysis import SourceAnalysis, analyze, with_tempo
from ession.looplab.cli import default_out_dir, fit_mp3
from ession.looplab.output import render_page, write_loops
from ession.looplab.render import LoopSettings, make_loops, style_tempo

PROJECT = Path(__file__).resolve().parents[2]
"""The project folder. Typed paths that are not complete start here."""

DEFAULT_FAVOURITES = PROJECT / "audio" / "favourites"
"""Where favourites are saved by default. Git ignores ``audio/``."""

BAND_NAMES = {"low": "Low", "mid": "Middle", "high": "High"}
BAND_COLOURS = {"low": "#257de0", "mid": "#f47230", "high": "#00b894"}


@dataclass
class Source:
    """A sound file that has been read and analysed."""

    path: Path
    audio: Audio
    analysis: SourceAnalysis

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
    """Read and analyse a sound file. The file itself is never changed."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"There is no file {path}")
    if path.suffix.lower().lstrip(".") not in Audio.FORMATS:
        raise ValueError("Use a WAV, FLAC or MP3 file.")
    try:
        channels = sf.info(path).channels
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
    return Source(path, audio, analyze(audio))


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
            source = Source(source.path, audio, analyze(audio))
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


def save_favourite(favourite: Favourite, destination: Path) -> Path:
    """Copy one favourite into a new folder inside ``destination``.

    The folder gets the mix, every layer, ``loops.json`` (all settings
    and the source's credit) and ``index.html``, a page to play it.
    Returns the folder. Nothing that already exists is overwritten.
    """
    entry, summary = favourite.entry, favourite.loops.summary
    stem = default_out_dir(Path(summary["source"])).name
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
        (folder / "index.html").write_text(render_page(own), encoding="utf-8")
    except OSError:
        shutil.rmtree(folder, ignore_errors=True)  # only the folder made above
        raise
    return folder


def save_favourites(
    marks: dict[str, Favourite], ticked: list[str], destination: Path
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
            saved.append(save_favourite(marks[label], destination))
        except OSError as err:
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
