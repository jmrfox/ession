"""Command line for song kits: from a folder of recordings to one Audacity project.

Example (run from the project folder):

    uv run scripts/song_kit.py my_sounds

This listens to every sound file in the folder, makes a varied set of new
sounds from them, and writes one Audacity project into audio/kits/my_sounds/.
Open the project in Audacity yourself. No setting is needed.

    uv run scripts/song_kit.py my_sounds --seed 2

makes another set from the same files. The list beside the project (a file
that ends in .json) holds the settings of every sound. With it, sounds can be
made again or varied:

    uv run scripts/song_kit.py --again audio/kits/my_sounds/my_sounds_seed1.json --sounds 3,7 --variations 4
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import soundfile as sf

from ession.kit.build import KitSettings, listen_to, make_again, make_kit
from ession.kit.listen import KINDS
from ession.kit.recipes import GROUPS

PROJECT = Path(__file__).resolve().parents[2]
log = logging.getLogger("ession.kit")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="song_kit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("places", type=Path, nargs="*", help="A folder with sound files, or several files")
    add("--out", type=Path, help="Folder for the project (default: audio/kits/<name>)")
    add("--name", help="Name of the project (default: that of the folder)")
    add("--seed", type=int, default=1, help="Another number gives another set of sounds (default 1)")
    add("--tempo", type=float, help="Project tempo in beats per minute (default: from the recordings)")
    add("--sounds", default="", metavar="N",
        help="How many sounds (default: depends on the number of files). With --again: which ones, such as 3,7")
    add("--bars", type=int, default=8, choices=(1, 2, 4, 8, 16), help="Usual length of a loop (default 8)")
    add("--wild", type=float, default=0.5, help="0 stays close to the recordings, 1 changes them strongly (default 0.5)")
    add("--groups", default="", metavar="A,B", help=f"Only these kinds of sounds: {', '.join(GROUPS)}")
    add("--stems", action="store_true", help="Also write every track as a WAV file")
    add("--kind", action="append", default=[], metavar="FILE=KIND",
        help=f"Correct the kind of a file (can be repeated). Kinds: {', '.join(KINDS)}")
    add("--structure", action="append", default=[], metavar="FILE",
        help="A file whose hits keep their order and times, and which leads most of the others. "
             "A part of its name is enough (can be repeated)")
    add("--versions", type=int, metavar="N",
        help="How many sounds also get a calm and an intense version, on extra tracks (default: up to 8). "
             "0 makes none, also with --again")
    add("--listen", action="store_true", help="Only describe the files and stop")
    add("--workers", type=int, default=0, help="Processes that work at once (default: half of the cores, at most 4)")
    add("--again", type=Path, metavar="LIST", help="Make sounds from the list of an earlier project again")
    add("--variations", type=int, default=1, help="With --again: versions of each sound (default 1, the same sound)")
    add("--set", action="append", default=[], metavar="NAME=VALUE",
        help="With --again: change a setting, with a name from the list, such as own.order.change=0.8")
    args = parser.parse_args(argv)
    if not args.places and not args.again:
        parser.error("give a folder or sound files")
    return args


def _pairs(texts: list[str], option: str) -> dict[str, str]:
    out = {}
    for text in texts:
        name, equals, value = text.rpartition("=") if option == "--kind" else text.partition("=")
        if not equals:
            raise ValueError(f"Write {option} NAME=VALUE, not {text!r}")
        out[name.strip()] = value.strip()
    return out


def _numbers(text: str) -> list[int]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if wrong := [part for part in parts if not part.isdecimal()]:
        raise ValueError(f"Write whole numbers after --sounds, not {wrong[0]!r}")
    return [int(part) for part in parts]


def project_name(places: list[Path]) -> str:
    """The name of the folder, or that of the first file's folder, as a safe file name."""
    first = places[0].resolve()
    text = first.name if first.is_dir() or len(places) == 1 else first.parent.name
    text = Path(text).stem if first.is_file() and len(places) == 1 else text
    return re.sub(r"[^\w\- ]+", "_", text).strip()[:40] or "kit"


def describe(heard: list, skipped: dict[str, str]) -> list[str]:
    """One line of text for each recording."""
    lines = []
    for h in heard:
        tempo = f", {h.tempo:.1f} BPM (certainty {h.certainty:.0%})" if h.tempo else ""
        used = f", {h.seconds:.0f} of {h.whole:.0f} seconds used" if h.whole > h.seconds + 1 else ""
        lines.append(f"{h.name}: {KINDS[h.kind]}{tempo}, {h.density:.1f} hits per second, "
                     f"brightness {h.brightness:.0f} hertz{used}")
    return lines + [f"Skipped {name}: {why}." for name, why in skipped.items()]


def report(summary: dict) -> list[str]:
    """What the person should know about a finished project."""
    lines = [f"Skipped {name}: {why}." for name, why in summary["skipped"].items()]
    lines += summary.get("remarks", [])
    unused = [r["name"] for r in summary["recordings"] if r.get("used") == 0]
    if unused:
        lines.append(f"No sound uses {', '.join(unused)}: there were too few places, or its sounds did not pass the tests.")
    if "made_from" in summary:
        lines += [f"{x['title']} has no calm and intense version: {x['reason']}." for x in summary["without_versions"]]
    if count := sum("versions" in s for s in summary["sounds"]):
        lines.append(f"{count} of the sounds also have a calm and an intense version, on the tracks beside them.")
    lines.append(
        f"{len(summary['sounds'])} sounds on {summary['tracks']} tracks, {summary['tempo_exact']:.4f} BPM "
        f"({summary['tempo_origin']}), {summary['megabytes']:.0f} megabytes."
    )
    return lines


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(list(sys.argv[1:] if argv is None else argv))
    told = [-1]

    def progress(share: float, text: str) -> None:
        line = f"{share:4.0%}  {text}"
        if sys.stderr.isatty():
            print(f"\r{line:<70}", end="" if share < 1 else "\n", file=sys.stderr, flush=True)
        elif int(share * 10) > told[0]:  # a file or another program reads this: a line for every tenth
            told[0] = int(share * 10)
            log.info("%s", line)

    try:
        if args.again:
            kit = make_again(args.again, _numbers(args.sounds), args.out, args.variations, _pairs(args.set, "--set"),
                             args.stems, args.workers, progress, args.versions != 0)
        else:
            count = _numbers(args.sounds) or [0]
            if len(count) > 1:
                raise ValueError("Write one number after --sounds. Several numbers belong to --again.")
            settings = KitSettings(
                tempo=args.tempo, sounds=count[0], bars=args.bars, wild=args.wild, seed=args.seed,
                groups=tuple(g.strip() for g in args.groups.split(",") if g.strip()) or tuple(GROUPS),
                stems=args.stems, kinds=_pairs(args.kind, "--kind"),
                structure=tuple(args.structure), workers=args.workers, versions=args.versions)
            if args.listen:
                for line in describe(*listen_to(args.places, settings, progress)):
                    log.info("%s", line)
                return 0
            name = args.name or project_name(args.places)
            out = args.out or PROJECT / "audio" / "kits" / name
            kit = make_kit(args.places, out, settings, progress, name)
    except (ValueError, OSError, sf.LibsndfileError) as err:
        log.error("%s", err)
        return 2
    except KeyboardInterrupt:
        log.error("\nStopped before the project was finished. Earlier projects are unchanged.")
        return 130
    for line in report(kit.summary):
        log.info("%s", line)
    log.info("Audacity project: %s", kit.project.resolve())
    log.info("List of all settings: %s", kit.listing.resolve())
    if kit.stems:
        log.info("WAV files: %s", kit.stems.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
