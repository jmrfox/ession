"""Command line for the auto kit, an automatic drum kit that is in development.

Example (run from the repository folder):

    uv run scripts/loop_lab.py --auto-kit my_sample.wav

The auto kit gives every loop fixed drum roles and, in the techno style,
a synthesized kick. Very different recordings can therefore give similar
drums. Without ``--auto-kit``, the loop lab uses only your recording.

This writes, into ``audio/loops/my_sample/``, four variations of each
style (breakbeat and techno). Each variation has a mix and three
layers (low, perc, texture) that line up exactly. Open ``index.html``
in that folder to listen to them all.

Settings:

  --density      0 to 1, how many optional hits play (default 0.5)
  --destruction  0 to 1, how harsh: distortion, lower resolution and
                 resonant feedback (default 0.3)
  --drift        0 to 1, how much the loop changes from bar to bar
                 (default 0: every bar repeats unchanged). With drift the
                 loop is 8 bars long unless --bars 16 is given.
  --tempo        tempo in BPM; overrides the estimate from the source.
                 The loops really play up to 0.05% off this tempo, because
                 each sixteenth note is a whole number of samples; the
                 exact tempo to type into a DAW is printed for each style.
  --seed         the same seed always gives the same loops

The input can be WAV, FLAC, MP3, M4A and others. The output is WAV unless --format
flac or --format mp3 is given. MP3 files carry a short silence at the
start and end, so MP3 loops do not repeat seamlessly.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import soundfile as sf

from ession.audio import Audio
from ession.looplab.analysis import analyze, resample
from ession.looplab.output import write_loops
from ession.looplab.render import STYLES, LoopSettings, make_loops

MP3_SAMPLE_RATES = (22050, 24000, 32000, 44100, 48000)

log = logging.getLogger("ession.looplab")


def _fraction(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {value}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="loop_lab --auto-kit",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="Sound file (WAV, FLAC, MP3, M4A and others)")
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Output folder (default: audio/loops/<input name>)",
    )
    parser.add_argument(
        "--style", choices=[*STYLES, "both"], default="both",
        help="Which style to make (default: both)",
    )
    parser.add_argument("--variations", type=int, default=4, help="Variations per style (default 4)")
    parser.add_argument("--bars", type=int, default=None, help="Loop length in bars (default 4, or 8 with drift)")
    parser.add_argument("--tempo", type=float, default=None, help="Tempo in BPM (default: from the source)")
    parser.add_argument("--density", type=_fraction, default=0.5)
    parser.add_argument("--destruction", type=_fraction, default=0.3)
    parser.add_argument("--drift", type=_fraction, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--format", choices=Audio.FORMATS, default="wav", help="Output format (default wav)")
    return parser.parse_args(argv)


def default_out_dir(input_path: Path) -> Path:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", input_path.stem)[:60]
    return Path("audio") / "loops" / stem


def fit_mp3(source: Audio) -> Audio:
    """``source`` at a sample rate that MP3 can store (unchanged if it is one)."""
    if source.sample_rate in MP3_SAMPLE_RATES:
        return source
    target = 48000 if source.sample_rate > 48000 else 44100
    log.info("MP3 cannot store %d samples per second; using %d", source.sample_rate, target)
    return resample(source, target)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    settings = LoopSettings(
        styles=STYLES if args.style == "both" else (args.style,),
        variations=args.variations,
        bars=args.bars,
        tempo=args.tempo,
        density=args.density,
        destruction=args.destruction,
        drift=args.drift,
        seed=args.seed,
    )
    try:
        settings.validate()
    except ValueError as err:
        log.error("%s", err)
        return 2
    out_dir = args.out or default_out_dir(args.input)

    log.info("Reading %s", args.input)
    if not args.input.is_file():
        log.error("There is no file %s", args.input)
        return 2
    try:
        source = Audio.read(args.input)
        if args.format == "mp3":
            source = fit_mp3(source)
        analysis = analyze(source)
    except (ValueError, sf.LibsndfileError) as err:
        log.error("Cannot use %s: %s", args.input, err)
        return 2
    summary = analysis.summary()
    log.info(
        "Found %d low, %d middle and %d high hits; tempo estimate: %s",
        summary["hits"]["low"], summary["hits"]["mid"], summary["hits"]["high"],
        f"{analysis.tempo:.1f} BPM" if analysis.tempo else "none",
    )
    for note in analysis.notes:
        log.info("%s", note)

    variations = make_loops(analysis, settings)
    result = write_loops(
        variations, out_dir, analysis, settings, args.format, source_name=args.input.name
    )
    for v in result["variations"]:
        log.info(
            "%s %d at %g BPM (exact tempo for a DAW grid: %.4f): %s",
            v["style"], v["variation"], v["tempo"], v["tempo_exact"], v["description"],
        )
        for w in v["warnings"]:
            log.warning("  warning: %s", w)
    for note in result["notes"]:
        log.warning("%s", note)
    log.info("Wrote %d variations to %s", len(variations), out_dir)
    log.info("Listen: %s", (out_dir / "index.html").resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
