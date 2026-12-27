"""Make loops from one recording, steered by stored neural data.

First run ``uv run --extra neuro scripts/neuro_fetch.py`` once. Then, for example:
``uv run scripts/neuro_loops.py my_break.wav --mapping reach``.
For every shuffle amount it writes one WAV file. Amount 0 uses the real spike
times and amount 1 uses random ones.
"""

import argparse
from pathlib import Path

from ession import Audio
from ession.looplab import CutSettings, cut, prepare, step_samples
from ession.neuro.mapping import MAPPINGS, make, render
from ession.neuro.snippets import CACHE


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Mappings:\n" + "\n".join(f"  {k}: {v}" for k, v in MAPPINGS.items()),
    )
    parser.add_argument("recording", type=Path)
    parser.add_argument("--mapping", choices=MAPPINGS, default="reach")
    parser.add_argument("--shuffle", type=float, nargs="+", default=[0.0, 1.0],
                        help="shares of the spikes that move to random times, from 0 to 1")
    parser.add_argument("--tempo", type=float, help="beats per minute (default: the recording's)")
    parser.add_argument("--sensitivity", type=float, default=0.8,
                        help="how faint a hit may be to be cut out, from 0 to 1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=Path, default=CACHE, help="folder of the stored data")
    parser.add_argument("--out", type=Path, default=Path("audio/neuro"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        material = prepare(Audio.read(args.recording), args.recording.name)
        pieces = cut(material, CutSettings(sensitivity=args.sensitivity))
        rate = material.sample_rate
        step = step_samples(args.tempo or material.tempo or 120.0, rate)
        for amount in args.shuffle:
            plan = make(args.mapping, pieces, step, amount, args.seed, args.data)
            audio = Audio(render(plan, pieces), rate, 24)
            audio.metadata = {k: v for k, v in material.audio.metadata.items()
                              if k in ("artist", "comment")}
            name = f"{args.recording.stem}_{args.mapping}_shuffle{round(100 * amount):03d}.wav"
            args.out.mkdir(parents=True, exist_ok=True)
            print(audio.write(args.out / name))
    except (ValueError, OSError) as problem:
        print(f"Error: {problem}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
