"""Turn finished variations of the loop lab into an Audacity project.

Every command of the loop lab writes sound files and ``loops.json``, which
lists them. This module reads that list, so it works for loops from one
recording, for recordings that act on each other and for the auto kit, also
long after they were made.

Example (run from the project folder):

    uv run scripts/loop_lab.py --audacity audio/loops/my_break --choose 2,5

This writes ``my_break_v2_v5.aup3`` into that folder. The two variations
follow each other in time, each on tracks of its own.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

from ession.audacity import EXTENSION, Track, write_project
from ession.audio import Audio

log = logging.getLogger("ession.looplab")


def track_names(summary: dict, entry: dict) -> dict[str, str]:
    """The name of the track for every sound file of a variation except the mix.

    With recordings that act on each other, it is the letter and the name of
    the recording. A loop with one voice has only a mix, which is then the
    track itself.
    """
    recordings = {f"track {r['label']}": r for r in summary.get("recordings", [])}
    source = Path(summary["source"]).stem
    names = {}
    for layer in entry["files"]:
        if layer in recordings:
            names[layer] = f"{recordings[layer]['label']} {Path(recordings[layer]['name']).stem}"
        elif layer != "mix":
            names[layer] = f"{source} {layer}"
    return names or {"mix": source}


def project_tags(summary: dict, chosen: list[dict]) -> dict[str, str]:
    """The title and the credits of the sources, for the project's metadata."""
    credit = summary.get("source_credit") or {}
    numbers = ", ".join(str(entry["variation"]) for entry in chosen)
    word = "variation" if len(chosen) == 1 else "variations"
    return {
        "title": f"{summary['source']}, {word} {numbers}",
        **{k: credit[k] for k in ("artist", "comment") if credit.get(k)},
        **({} if credit.get("comment") else {"comment": f"Made from {summary['source']}"}),
    }


def save_project(
    folder: str | Path, summary: dict, chosen: list[dict], path: str | Path | None = None,
    mix: bool = False, overwrite: bool = False,
) -> Path:
    """Write the chosen variations of one folder to one Audacity project.

    ``folder`` holds the sound files that ``summary`` (the contents of
    ``loops.json``) lists, and ``chosen`` are entries of its ``variations``.
    Several variations follow each other in time. They need the same tempo,
    because a project has only one. ``mix`` adds the mix of each variation as
    a muted track. It is muted because it is the sum of the other tracks, and
    would double the sound.
    """
    folder = Path(folder)
    if not chosen:
        raise ValueError("Choose at least one variation")
    if len({entry["tempo_exact"] for entry in chosen}) > 1:
        raise ValueError(
            "The chosen variations have different tempos, and an Audacity project has only one. "
            "Make a project for each."
        )
    if path is None:
        numbers = "".join(f"_v{entry['variation']}" for entry in chosen)
        # Shortened, because Windows limits the length of a whole path.
        path = folder / f"{folder.resolve().name[:48].rstrip(' ._-')}{numbers}{EXTENSION}"
    tracks, start, rate = [], 0.0, 0
    for entry in chosen:
        files = {layer: folder / name for layer, name in entry["files"].items()}
        for file in files.values():
            if not file.is_file():
                raise ValueError(f"The sound file {file} is missing")
        names = track_names(summary, entry)
        before = f"v{entry['variation']} " if len(chosen) > 1 else ""
        own = [Track(before + name, files[layer], start=start) for layer, name in names.items()]
        if mix and "mix" not in names:
            own.append(Track(f"{before}mix (muted)", _plain_mix(entry, files), start=start, muted=True))
        tracks += own
        infos = [sf.info(str(track.audio)) for track in own if not isinstance(track.audio, Audio)]
        rate = rate or infos[0].samplerate
        start += max(info.frames / info.samplerate for info in infos)
    return write_project(
        path, tracks, chosen[0]["tempo_exact"], rate, project_tags(summary, chosen), overwrite
    )


def _plain_mix(entry: dict, files: dict[str, Path]) -> Path | Audio:
    """The sum of the tracks. The mix file is that, unless room was made in it
    for listening, which must not get into a project."""
    if not entry.get("settings", {}).get("room"):
        return files["mix"]
    tracks = [Audio.read(file) for layer, file in files.items() if layer != "mix"]
    return Audio(np.sum([t.data for t in tracks], axis=0), tracks[0].sample_rate, 24)


def choose(summary: dict, text: str) -> list[dict]:
    """The variations with these numbers, such as ``2,5``, in this order.

    The auto kit can number two styles separately. Such a loop is chosen
    with its style, for example ``techno 2``.
    """
    entries = summary["variations"]
    if not text.strip():
        if len(entries) == 1:
            return entries
        raise ValueError(f"Choose from the variations {_known(entries)}, for example --choose 1")
    chosen = []
    for part in text.split(","):
        part = " ".join(part.split())
        found = [e for e in entries if part in (str(e["variation"]), f"{e['style']} {e['variation']}")]
        if len(found) != 1:
            problem = "is not clear" if found else "does not exist"
            raise ValueError(f"Variation {part!r} {problem}. There are: {_known(entries)}")
        if found[0] in chosen:
            raise ValueError(f"Variation {part!r} is chosen twice")
        chosen += found
    return chosen


def _known(entries: list[dict]) -> str:
    several = len({e["variation"] for e in entries}) < len(entries)
    return ", ".join(f"{e['style']} {e['variation']}" if several else str(e["variation"]) for e in entries)


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        prog="loop_lab --audacity", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add = parser.add_argument
    add("folder", type=Path, help="A folder that the loop lab wrote, with loops.json in it")
    add("--choose", default="", metavar="N,N",
        help="Numbers of the variations (may be left out if there is only one)")
    add("--mix", action="store_true", help="Add the mix as a muted track")
    add("--out", type=Path, help="Name of the project, ending in .aup3 (default: in the folder)")
    add("--replace", action="store_true", help="Replace a project that already exists")
    args = parser.parse_args(argv)
    try:
        listing = args.folder / "loops.json"
        if not listing.is_file():
            raise ValueError(f"There is no file {listing}. Give a folder that the loop lab wrote.")
        summary = json.loads(listing.read_text(encoding="utf-8"))
        try:
            chosen = choose(summary, args.choose)
            path = save_project(args.folder, summary, chosen, args.out, args.mix, args.replace)
        except (KeyError, TypeError, AttributeError) as err:
            raise ValueError(
                f"{listing} does not have the expected contents. Make the loops again with this "
                f"version of the loop lab. (Problem: {err!r})"
            ) from err
    except json.JSONDecodeError as err:
        log.error("%s is damaged and cannot be read: %s", listing, err)
        return 2
    except FileExistsError as err:
        log.error("%s", err)
        log.error("--out gives another name, and --replace replaces an existing project.")
        return 2
    except (ValueError, OSError, sf.LibsndfileError) as err:
        log.error("%s", err)
        return 2
    if summary.get("settings", {}).get("format") == "mp3":
        log.info("These are MP3 files. Their short silence at both ends is in the project too, so "
                 "the tracks do not loop cleanly. Use WAV or FLAC for a project.")
    log.info("Audacity project: %s", path.resolve())
    return 0
