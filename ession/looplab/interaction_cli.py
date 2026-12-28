"""Command line for two or more recordings that act on each other.

Example (run from the project folder):

    uv run scripts/loop_lab.py --interact drums.wav bass.wav

This writes eight variations into ``audio/loops/drums_bass/``: every
combination of the first three interactions. Open ``index.html`` in that folder
to listen. Each variation has one new track for each recording, and the
mix. The first file is recording A, the second is B, and so on.

A preset fills in the interactions:

  all        rhythm, matching and loudness control together
  rhythm     B plays the rhythm of A
  rebuild    A is rebuilt from similar pieces of B
  duck       A pushes B down while it is loud
  open       A opens B, which is almost silent otherwise
  exchange   A plays the rhythm of B, and B that of A
  imprint-tone, -bands, -hits, -moments, -shared
             A shapes the sound of B, in five ways

Change any setting with ``--set NAME=VALUE``. ``--list-settings`` prints
all names. Settings that start with ``a.`` or ``b.`` belong to one
recording. To hear one control at five values between 0 and 1:

    uv run scripts/loop_lab.py --interact drums.wav bass.wav --preset rhythm \\
        --sweep rhythm.share 0 1 --variations 5

Settings that end in ``-of`` name a recording first, and can be repeated:

    --timing-of A=steady  --tempo-of A=100  --timing-of B=none
    --part-of B=2:6  --exclude-of A=3,7  --pieces-of B=bass
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import soundfile as sf

from ession.audio import Audio
from ession.looplab.cutting import cut, describe_timing, prepare
from ession.looplab.interaction import (
    COMPARE,
    LABELS,
    PRESETS_BETWEEN,
    InteractionSettings,
    RecordingSettings,
    apply_preset,
    apply_recipe,
    make_interactions,
)
from ession.looplab.interaction_output import mp3_rate, short_name, write_interactions
from ession.looplab.slicer import PRESETS
from ession.looplab.tempo import TIMINGS

log = logging.getLogger("ession.looplab")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="loop_lab --interact", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add = parser.add_argument
    add("inputs", type=Path, nargs="*", help="Two or more sound files (WAV, FLAC, MP3, M4A and others)")
    add("--preset", choices=PRESETS_BETWEEN, default="all", help="Default: all")
    add("--set", action="append", default=[], metavar="NAME=VALUE",
        help="Change one setting (can be repeated)")
    add("--list-settings", action="store_true", help="Print every setting and stop")
    add("--pieces-of", action="append", default=[], metavar="A=PRESET",
        help=f"How to cut and order a recording: plain (default), {', '.join(PRESETS)}")
    add("--timing-of", action="append", default=[], metavar="A=TIMING",
        help=f"Timing of a recording: {', '.join(TIMINGS)} (default: auto, judged from the hits)")
    add("--tempo-of", action="append", default=[], metavar="A=BPM",
        help="Source tempo of a recording (default: measured, if it has one)")
    add("--tightness-of", action="append", default=[], metavar="A=0..1",
        help="Loose timing: 0 takes every beat as played, 1 changes speed smoothly (default 0.5)")
    add("--part-of", action="append", default=[], metavar="A=FROM:TO",
        help="Use only this part of a recording, in seconds")
    add("--exclude-of", action="append", default=[], metavar="A=N,N",
        help="Numbers of pieces that must not be used")
    add("--compare", choices=COMPARE, help="What differs between the variations "
        "(default: interactions)")
    add("--sweep", nargs=3, metavar=("NAME", "FROM", "TO"),
        help="Change one control in steps, from one value to another")
    add("--variations", type=int, help="How many variations (default 6; comparing the "
        "interactions always makes every combination)")
    add("--bars", type=int, help="Length in bars of four beats")
    add("--tempo", type=float, help="Project tempo: the grid of all results (default: that of "
        "the first recording with a tempo, or 120)")
    add("--seed", type=int, help="The same seed gives the same result (default 0)")
    add("--out", type=Path, help="Output folder (default: audio/loops/<names>)")
    add("--format", choices=Audio.FORMATS, default="wav", help="Default: wav")
    args = parser.parse_args(argv)
    if not args.list_settings and not 2 <= len(args.inputs) <= len(LABELS):
        parser.error(f"give 2 to {len(LABELS)} sound files")
    return args


def _by_recording(texts: list[str], option: str, count: int) -> dict[int, str]:
    out = {}
    for text in texts:
        label, equals, value = text.partition("=")
        index = LABELS.find(label.strip().upper())
        if not equals or len(label.strip()) != 1 or not 0 <= index < count:
            raise ValueError(
                f"{option} needs a recording from A to {LABELS[count - 1]}, such as "
                f"{option} A={value or '...'}, not {text!r}"
            )
        out[index] = value.strip()
    return out


def settings_from(args: argparse.Namespace, count: int) -> InteractionSettings:
    settings = InteractionSettings(recordings=[RecordingSettings() for _ in range(count)])
    settings.compare = "interactions"
    apply_preset(settings, args.preset)
    for i, name in _by_recording(args.pieces_of, "--pieces-of", count).items():
        apply_recipe(settings.recordings[i], name)
    for i, numbers in _by_recording(args.exclude_of, "--exclude-of", count).items():
        chosen = {int(n) - 1 for n in numbers.split(",") if n.strip()}
        settings.recordings[i].excluded = tuple(sorted(chosen))
    for text in args.set:
        name, equals, value = text.partition("=")
        if not equals:
            raise ValueError(f"Write --set NAME=VALUE, not {text!r}")
        settings.set(name.strip(), value.strip())
    if args.sweep:
        if args.compare not in (None, "sweep"):
            raise ValueError("--sweep already says what to compare, so leave out --compare.")
        name, first, last = args.sweep
        settings.compare, settings.sweep = "sweep", name
        settings.sweep_from, settings.sweep_to = float(first), float(last)
    for name in ("variations", "compare", "bars", "tempo", "seed"):
        if getattr(args, name) is not None:
            settings.set(name, getattr(args, name))
    settings.validate()
    return settings


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(list(sys.argv[1:] if argv is None else argv))
    count = max(2, len(args.inputs))
    try:
        settings = settings_from(args, count)
        if args.list_settings:
            for name, value in settings.values().items():
                print(f"{name}={'' if value is None else value}")
            return 0
        tempos = _by_recording(args.tempo_of, "--tempo-of", count)
        timings = _by_recording(args.timing_of, "--timing-of", count)
        tightness = _by_recording(args.tightness_of, "--tightness-of", count)
        parts = _by_recording(args.part_of, "--part-of", count)
        sets = []
        for i, path in enumerate(args.inputs):
            if not path.is_file():
                raise ValueError(f"There is no file {path}")
            first, _, last = parts.get(i, "").partition(":")
            material = prepare(
                Audio.read(path), path.name, float(tempos[i]) if i in tempos else None,
                float(first or 0), float(last) if last else None,
                timings.get(i, "auto"), float(tightness.get(i, 0.5)),
            )
            pieces = cut(material, settings.recordings[i].cut, settings.seed)
            sets.append(pieces)
            log.info("%s is %s. Timing: %s. It was cut into %d pieces.",
                     LABELS[i], path.name, describe_timing(material), len(pieces))
            if material.judgement:
                log.info("%s", material.judgement.text())
        if args.format == "mp3":
            highest = settings.rate or max(p.material.sample_rate for p in sets)
            settings.rate = mp3_rate(highest)
        out = args.out or Path("audio") / "loops" / "_".join(short_name(p.name) for p in args.inputs)
        result = write_interactions(
            make_interactions(sets, settings), out, sets, settings, args.format, args.preset
        )
    except (ValueError, sf.LibsndfileError) as err:
        log.error("%s", err)
        return 2
    for v in result["variations"]:
        log.info("%d (%s): %s", v["variation"], v["style"], v["description"])
        for warning in v["warnings"]:
            log.info("  Warning: %s", warning)
    for note in result["notes"]:
        log.info("%s", note)
    first = result["variations"][0]
    log.info("Every file has %d samples at %d samples per second. Exact tempo: %.4f BPM.",
             first["samples"], first["sample_rate"], first["tempo_exact"])
    log.info("Listen: %s", (out / "index.html").resolve())
    return 0
