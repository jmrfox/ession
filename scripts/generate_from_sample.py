"""Run generators using an audio file as source material.

Each generator produces a new audio file in an output
directory named after the input file.

Generators
----------
poisson     Scatter the input at random Poisson-distributed times.
brownian    Make the volume drift, following Brownian motion.
lorenz      Stereo pan the input using a Lorenz attractor.
ca          Use a cellular automaton to gate the input on/off, one
            cell per sixteenth note at --tempo.
logistic    Change the playback speed (and so the pitch) on every
            sixteenth note at --tempo, via the logistic map.
ou          Ornstein-Uhlenbeck filtered noise mixed with input.

The results keep the sample rate and bit depth of the input.
"""

import argparse
import logging
from pathlib import Path

import numpy as np

from ession import (
    Audio,
    BrownianMotion,
    CellularAutomaton,
    LogisticMap,
    LorenzAttractor,
    OrnsteinUhlenbeck,
    PoissonProcess,
)

log = logging.getLogger(__name__)

ALL_GENERATORS = [
    "poisson",
    "brownian",
    "lorenz",
    "ca",
    "logistic",
    "ou",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to the source audio file",
    )
    parser.add_argument(
        "--generators",
        "-g",
        nargs="+",
        choices=ALL_GENERATORS,
        default=ALL_GENERATORS,
        help="Which generators to run (default: all)",
    )
    parser.add_argument(
        "--duration",
        "-d",
        type=float,
        default=None,
        help="Output duration in seconds " "(default: match input length)",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--tempo",
        "-t",
        type=float,
        default=120.0,
        help="Tempo in beats per minute for ca and logistic (default: 120)",
    )
    parser.add_argument(
        "--outdir",
        "-o",
        type=Path,
        default=None,
        help="Output directory " "(default: audio/<stem>_generated)",
    )
    args = parser.parse_args(argv)
    if not (np.isfinite(args.tempo) and args.tempo > 0):
        parser.error("--tempo must be greater than 0")
    if args.duration is not None and not (
        np.isfinite(args.duration) and args.duration > 0
    ):
        parser.error("--duration must be greater than 0")
    return args


def ensure_mono(audio: Audio) -> Audio:
    """Convert to mono if stereo."""
    if audio.is_mono:
        return audio
    mono_data = audio.data.mean(axis=1)
    return Audio(mono_data, audio.sample_rate, audio.bit_depth)


# ── Generator functions ───────────────────────────────────


def gen_poisson(
    src: Audio,
    duration: float,
    seed: int,
) -> Audio:
    """Scatter copies of the source at Poisson times."""
    pp = PoissonProcess(rate=4.0, seed=seed)
    out = pp.scatter_sound(
        src,
        duration,
        amplitude_range=(0.3, 1.0),
    )
    out.normalize(0.95)
    return out


def gen_brownian(
    src: Audio,
    duration: float,
    seed: int,
) -> Audio:
    """Make the volume of the source drift with Brownian motion.

    The volume touches silence and full level once each and
    wanders between them for the whole length.
    """
    sr = src.sample_rate
    n = int(duration * sr)
    bm = BrownianMotion(seed=seed)
    env = bm.to_control(n, low=0.0, high=1.0)

    # Tile source to fill duration
    data = _tile_to_length(src.data, n)
    data = data * env[:, np.newaxis]
    out = Audio(data, sr, src.bit_depth)
    out.normalize(0.95)
    return out


def gen_lorenz(
    src: Audio,
    duration: float,
    seed: int,
) -> Audio:
    """Stereo-pan the source using a Lorenz attractor."""
    sr = src.sample_rate
    n = int(duration * sr)
    lorenz = LorenzAttractor(dt=1.0 / sr)
    ctrl = lorenz.to_control(n)
    pan = ctrl[:, 0]  # x-axis normalized to [0,1]

    mono = ensure_mono(src)
    data = _tile_to_length(mono.data, n).ravel()

    left = data * (1.0 - pan)
    right = data * pan
    stereo = np.column_stack([left, right])
    out = Audio(stereo, sr, src.bit_depth)
    out.normalize(0.95)
    return out


def gen_ca(
    src: Audio,
    duration: float,
    seed: int,
    tempo: float = 120.0,
) -> Audio:
    """Gate the source on/off using a cellular automaton.

    Each cell lasts a sixteenth note, and each generation of 16
    cells is one bar, so the rhythm changes from bar to bar by
    the rule.
    """
    sr = src.sample_rate
    n = int(duration * sr)
    step = _step_numbers(n, sr, tempo)
    ca = CellularAutomaton(rule=30, width=16, seed=seed)
    first = ca.random_initial(0.5)
    # Rows that are all off or all on lead to silence; draw again.
    while first.all() or not first.any():
        first = ca.random_initial(0.5)
    # Turn the ring of cells so that the first step is on.
    first = np.roll(first, -int(np.argmax(first)))
    grid = ca.run(step[-1] // 16 + 1, first)
    gate = grid.flatten().astype(np.float64)[step]

    # Smooth the gate to avoid clicks
    kernel_size = int(sr * 0.005)
    if kernel_size > 1:
        kernel = np.ones(kernel_size) / kernel_size
        # Keep exactly n samples, also when the output is shorter than
        # the smoothing (numpy's mode="same" would return more).
        first_kept = (kernel_size - 1) // 2
        gate = np.convolve(gate, kernel)[first_kept : first_kept + n]

    data = _tile_to_length(src.data, n)
    data = data * gate[:, np.newaxis]
    out = Audio(data, sr, src.bit_depth)
    out.normalize(0.95)
    return out


def gen_logistic(
    src: Audio,
    duration: float,
    seed: int,
    tempo: float = 120.0,
) -> Audio:
    """Change the playback speed with the logistic map.

    Every sixteenth note gets one value of the map, which
    chooses a speed between half and double. Speeds are whole
    semitones, so the source stays in tune with itself. The
    source starts again when its end is reached.
    """
    sr = src.sample_rate
    n = int(duration * sr)
    step = _step_numbers(n, sr, tempo)
    x0 = np.random.default_rng(seed).uniform(0.1, 0.9)
    ctrl = LogisticMap(r=3.99, x0=x0).to_control(step[-1] + 1)
    speed = 2.0 ** (np.round(24.0 * ctrl - 12.0) / 12.0)

    # Where to read the source for each output sample. Adding up the
    # speeds keeps the reading position continuous between steps.
    moves = speed[step]
    read_at = (np.cumsum(moves) - moves[0]) % len(src)
    before = read_at.astype(int) % len(src)
    after = (before + 1) % len(src)
    part = (read_at - before)[:, np.newaxis]
    data = src.data[before] * (1.0 - part) + src.data[after] * part
    out = Audio(data, sr, src.bit_depth)
    out.normalize(0.95)
    return out


def gen_ou(
    src: Audio,
    duration: float,
    seed: int,
) -> Audio:
    """Mix source with Ornstein-Uhlenbeck noise."""
    sr = src.sample_rate
    n = int(duration * sr)
    ou = OrnsteinUhlenbeck(
        theta=3.0,
        sigma=0.4,
        seed=seed,
    )
    noise = ou.to_audio(duration, sr)

    data = _tile_to_length(src.data, n)
    noise_data = _tile_to_length(noise.data, n)
    mixed = 0.6 * data + 0.4 * noise_data
    out = Audio(mixed, sr, src.bit_depth)
    out.normalize(0.95)
    return out


# ── Helpers ───────────────────────────────────────────────


def _step_numbers(n: int, sample_rate: int, tempo: float) -> np.ndarray:
    """For each of n samples, the sixteenth note it belongs to."""
    return (np.arange(n) * tempo * 4 / (60 * sample_rate)).astype(int)


def _tile_to_length(
    data: np.ndarray,
    n: int,
) -> np.ndarray:
    """Tile (loop) audio data to exactly n samples."""
    src_len = data.shape[0]
    if src_len >= n:
        return data[:n].copy()
    reps = (n // src_len) + 1
    tiled = np.tile(data, (reps, 1))
    return tiled[:n].copy()


GENERATOR_MAP = {
    "poisson": ("poisson_scatter", gen_poisson),
    "brownian": ("brownian_amp", gen_brownian),
    "lorenz": ("lorenz_pan", gen_lorenz),
    "ca": ("ca_gate", gen_ca),
    "logistic": ("logistic_speed", gen_logistic),
    "ou": ("ou_mix", gen_ou),
}


USES_TEMPO = ("ca", "logistic")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    args = parse_args(argv)
    src = Audio.read(args.input)
    if len(src) == 0:
        raise SystemExit(f"error: {args.input} contains no sound")
    duration = args.duration or src.duration
    if int(duration * src.sample_rate) < 1:
        raise SystemExit("error: the duration is shorter than one sample")
    stem = args.input.stem
    out_dir = args.outdir or (Path("audio") / f"{stem}_generated")
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info(
        "Source: %s (%.3fs, %s)",
        args.input.name,
        src.duration,
        src,
    )
    log.info("Output duration: %.3fs", duration)
    log.info("Output directory: %s", out_dir)
    log.info("Generators: %s", ", ".join(args.generators))

    for name in args.generators:
        suffix, fn = GENERATOR_MAP[name]
        filename = f"{stem}_{suffix}.wav"
        out_path = out_dir / filename
        log.info("Running %s ...", name)
        extra = {"tempo": args.tempo} if name in USES_TEMPO else {}
        result = fn(src, duration, args.seed, **extra)
        result.write(out_path)
        log.info("  -> %s (%s)", out_path, result)

    log.info("Done. %d files in %s/", len(args.generators), out_dir)


if __name__ == "__main__":
    main()
