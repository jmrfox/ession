"""Command line for the loop lab: cut a recording and make new loops from it.

Example (run from the project folder):

    uv run scripts/loop_lab.py my_break.wav --preset hits

This writes six loops into ``audio/loops/my_break/``. Open ``index.html``
in that folder to listen to them.

A preset fills in the settings for one use:

  rearrange  a drum loop, cut on the beat grid, with some pieces exchanged
  hits       a drum loop, cut into one piece per hit, in a new order
  bass       a bass line, cut at the notes, in a new order
  oneshot    percussion from one single sound
  texture    a track from grains of an unstructured sound

Change any setting afterwards with ``--set NAME=VALUE``, as often as you
like. ``--list-settings`` prints all names with their values. Example:

    uv run scripts/loop_lab.py my_break.wav --preset hits \\
        --set order.method=markov --set chance.reverse=0.2

Two or more recordings that act on each other are a separate command:
``uv run scripts/loop_lab.py --interact drums.wav bass.wav`` (add
``--help`` for its settings).

To mix chosen loops in Audacity, a free sound editor, write a project file
with one track for each recording or voice: ``uv run scripts/loop_lab.py
--audacity audio/loops/my_break --choose 2`` (add ``--help`` for its
settings).

The older automatic drum kit, which is still in development, is a
separate command: ``uv run scripts/loop_lab.py --auto-kit my_break.wav``
(add ``--help`` for its settings).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import soundfile as sf

from ession.audio import Audio
from ession.looplab import autokit_cli, interaction_cli, project
from ession.looplab.autokit_cli import default_out_dir
from ession.looplab.cutting import describe_timing, prepare
from ession.looplab.slice_output import write_slices
from ession.looplab.slicer import (
    COMPARE,
    PRESETS,
    cut_for,
    make_slices,
    preset_settings,
    project_tempo,
)
from ession.looplab.tempo import TIMINGS

log = logging.getLogger("ession.looplab")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="loop_lab", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", type=Path, nargs="?", help="Sound file (WAV, FLAC, MP3, M4A and others)")
    parser.add_argument("--preset", choices=PRESETS, default="rearrange", help="Default: rearrange")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="Change one setting (can be repeated)")
    parser.add_argument("--list-settings", action="store_true",
                        help="Print every setting of the preset and stop")
    parser.add_argument("--out", type=Path, help="Output folder (default: audio/loops/<input name>)")
    parser.add_argument("--variations", type=int, help="How many loops (default 6)")
    parser.add_argument("--compare", choices=COMPARE, help="What differs between the loops")
    parser.add_argument("--bars", type=int, help="Loop length in bars of four beats")
    parser.add_argument("--tempo", type=float, help="Project tempo: the grid of the loop "
                        "(default: that of the source, or 120)")
    parser.add_argument("--timing", choices=TIMINGS, default="auto",
                        help="Timing of the recording: steady (one tempo), loose (a human player), "
                        "none, or auto (default: judged from the hits)")
    parser.add_argument("--source-tempo", type=float,
                        help="Tempo of the recording (default: measured, if it has one)")
    parser.add_argument("--tightness", type=float, default=0.5,
                        help="Loose timing: 0 takes every beat as played, 1 changes speed smoothly")
    parser.add_argument("--start", type=float, default=0.0, help="Use the source from this second")
    parser.add_argument("--end", type=float, help="Use the source up to this second")
    parser.add_argument("--exclude", default="", metavar="N,N",
                        help="Numbers of pieces that must not be used, such as 3,7")
    parser.add_argument("--seed", type=int, help="The same seed gives the same loops (default 0)")
    parser.add_argument("--format", choices=Audio.FORMATS, default="wav", help="Default: wav")
    args = parser.parse_args(argv)
    if args.input is None and not args.list_settings:
        parser.error("give a sound file")
    return args


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--auto-kit" in argv:
        argv.remove("--auto-kit")
        return autokit_cli.main(argv)
    if "--interact" in argv:
        argv.remove("--interact")
        return interaction_cli.main(argv)
    if "--audacity" in argv:
        argv.remove("--audacity")
        return project.main(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    try:
        settings = preset_settings(args.preset)
        for text in args.set:
            name, equals, value = text.partition("=")
            if not equals:
                raise ValueError(f"Write --set NAME=VALUE, not {text!r}")
            settings.set(name.strip(), value.strip())
        for name in ("variations", "compare", "bars", "tempo", "seed"):
            if getattr(args, name) is not None:
                settings.set(name, getattr(args, name))
        settings.excluded = tuple(sorted({int(n) - 1 for n in args.exclude.split(",") if n.strip()}))
        settings.validate()
        if args.list_settings:
            for name, value in settings.values().items():
                print(f"{name}={'' if value is None else value}")
            return 0
        if not args.input.is_file():
            raise ValueError(f"There is no file {args.input}")
        audio = Audio.read(args.input)
        material = prepare(audio, args.input.name, args.source_tempo, args.start, args.end,
                           args.timing, args.tightness)
        pieces = cut_for(material, settings)
        beyond = [i + 1 for i in settings.excluded if not 0 <= i < len(pieces)]
        if beyond:
            raise ValueError(f"There are {len(pieces)} pieces, so {beyond} cannot be excluded.")
        tempo = describe_timing(material)
        log.info("Timing: %s. The recording was cut into %d pieces.", tempo, len(pieces))
        if material.judgement:
            log.info("%s", material.judgement.text())
        log.info("Project tempo: %.2f BPM, %s.", *project_tempo(settings.tempo, [material]))
        out = args.out or default_out_dir(args.input)
        result = write_slices(
            make_slices(pieces, settings), out, pieces, settings, args.format, args.preset
        )
    except (ValueError, sf.LibsndfileError) as err:
        log.error("%s", err)
        return 2
    for v in result["variations"]:
        log.info("%s %d, exact tempo %.4f BPM: %s",
                 v["style"], v["variation"], v["tempo_exact"], v["description"])
    for note in result["notes"]:
        log.info("%s", note)
    log.info("Listen: %s", (out / "index.html").resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
