"""Turn a recording into a grain cloud texture.

Granular synthesis cuts a recording into many very short pieces
("grains", usually 1 to 100 milliseconds long) and scatters them over
time to make a new texture. This script reads one audio file, builds a
grain cloud from it with ession.GrainCloud, and writes a stereo WAV
file.

Settings that accept a range take two numbers, low and high; each grain
then picks its own value at random between them. Give one number for
a fixed value.

Examples (run from the repository folder):

    uv run scripts/grain_cloud.py audio/example_1.wav audio/cloud.wav

    uv run scripts/grain_cloud.py audio/example_1.wav audio/cloud.wav \\
        --duration 20 --grain-length 10 40 --pitch -12 0 \\
        --position 0.3 0.4 --density 120 --pan -1 1 --seed 7

The same --seed with the same settings and input file always writes
the same output. The output may not be the input file itself, but any
other existing file with the output's name is replaced.
"""

import argparse
import logging
from pathlib import Path

import soundfile as sf

from ession import Audio, GrainCloud

log = logging.getLogger(__name__)


def _setting(values: list[float]) -> float | tuple[float, float]:
    """One number means a fixed value; two numbers mean a range."""
    return values[0] if len(values) == 1 else (values[0], values[1])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", type=Path, help="Recording to cut grains from")
    parser.add_argument("output", type=Path, help="WAV file to write")
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Length of the output in seconds (default: 10)",
    )
    range_args = [
        ("--grain-length", [50.0], "Grain length in milliseconds (default: 50)"),
        ("--pitch", [0.0], "Pitch change in semitones; 12 is one octave (default: 0)"),
        (
            "--position",
            [0.0, 1.0],
            "Where to read grains in the input, 0 = start, 1 = end (default: 0 1)",
        ),
        ("--pan", [-1.0, 1.0], "Left-right placement, -1 = left, 1 = right (default: -1 1)"),
        ("--amplitude", [1.0], "Loudness multiplier per grain (default: 1)"),
    ]
    for flag, default, help_text in range_args:
        parser.add_argument(
            flag,
            type=float,
            nargs="+",
            default=default,
            metavar=("LOW", "HIGH"),
            help=help_text + ". Give one number or two (a range).",
        )
    parser.add_argument(
        "--density",
        type=float,
        default=50.0,
        help="Average grains per second (default: 50)",
    )
    parser.add_argument(
        "--fade",
        type=float,
        default=1.0,
        help="Fraction of each grain spent fading in and out, 0 to 1 (default: 1)",
    )
    parser.add_argument(
        "--timing",
        choices=["random", "regular"],
        default="random",
        help="Random or evenly spaced grain start times (default: random)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for a repeatable result (default: none)",
    )
    parser.add_argument(
        "--peak",
        type=float,
        default=0.9,
        help="Scale the output so its loudest sample is this level (default: 0.9)",
    )
    args = parser.parse_args(argv)
    for flag, _, _ in range_args:
        name = flag.lstrip("-").replace("-", "_")
        if len(getattr(args, name)) > 2:
            parser.error(f"{flag} takes one or two numbers")
    return args


def main(argv: list[str] | None = None) -> Path:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)

    try:
        return _make_cloud(args)
    except (ValueError, OSError, sf.SoundFileError) as e:
        # Bad settings, a source that is too short, or a file that
        # cannot be read or written: report it in one line, not as a
        # Python traceback.
        raise SystemExit(f"error: {e}") from e


def _make_cloud(args: argparse.Namespace) -> Path:
    if args.output.exists() and args.input.exists() and args.output.samefile(args.input):
        raise ValueError(
            f"the output {args.output} is the input file itself, which would "
            "be overwritten; choose another output name"
        )
    source = Audio.read(args.input)
    cloud = GrainCloud(
        source,
        grain_length=_setting(args.grain_length),
        pitch=_setting(args.pitch),
        position=_setting(args.position),
        density=args.density,
        pan=_setting(args.pan),
        amplitude=_setting(args.amplitude),
        fade=args.fade,
        timing=args.timing,
        seed=args.seed,
    )
    log.info("Source: %s %s", args.input.name, source)
    log.info("%s", cloud)
    grains = cloud.schedule(args.duration)
    audio = cloud.render_grains(grains, args.duration, normalize=args.peak)
    out = audio.write(args.output)
    log.info("Wrote %d grains to %s %s", len(grains), out, audio)
    return out


if __name__ == "__main__":
    main()
