"""Effects for the loop lab, built so that loops stay seamless.

A loop is **seamless** when its end leads into its start without a
click or a gap. Effects such as reverb and echo leave a *tail*: sound
that continues after the input stops. In a loop, a tail that runs past
the end must come back in at the start. Two helpers here do that:

- :func:`place` adds a sound at a position and wraps whatever runs past
  the end around to the start.
- :func:`process_loop` runs an effect over the loop several times in a
  row and keeps only the last pass. During the last pass the effect
  still holds the tails of the earlier passes, which are exactly the
  tails that wrap around in a repeating loop.

The "destruction" effects come from Spotify's ``pedalboard`` library:

- **Distortion** pushes the sound into a curve that flattens its peaks,
  adding harsh overtones.
- **Bitcrush** stores each sample with fewer bits, so the sound moves in
  coarse steps (a gritty, noisy edge).
- **Sample-rate reduction** (:func:`hold_samples`) lowers the sample rate and holds each value until the
  next one (*sample-and-hold*), which adds metallic, aliased tones.
- **Resonant feedback** is a very short echo fed back into itself (a
  *comb filter*). It rings at one pitch, tuned here to the source.
"""

from __future__ import annotations

import math

from collections.abc import Callable

import numpy as np
import pedalboard as pb


def place(buffer: np.ndarray, sound: np.ndarray, position: int, gain: float = 1.0) -> None:
    """Add ``sound`` into ``buffer`` at ``position``, wrapping at the end.

    Both arrays are ``(samples, channels)``. The buffer is changed in place.
    """
    n = len(buffer)
    position %= n
    remaining = sound * gain
    while len(remaining):
        room = n - position
        chunk = remaining[:room]
        buffer[position : position + len(chunk)] += chunk
        remaining = remaining[room:]
        position = 0


WARM_UP_SECONDS = 6.0
"""Effects run over the loop for at least this long before the pass that
is kept, so that long tails have settled even when the loop is short."""


def hold_samples(
    loop: np.ndarray, sample_rate: int, rates: np.ndarray, bar_starts: list[int]
) -> np.ndarray:
    """Lower the sample rate by holding each value until the next one.

    ``rates`` gives the new sample rate for each bar. The holding starts
    afresh at every bar, so bars with equal input and equal rate give
    exactly equal output. (Pedalboard's ``Resample`` counts on across
    bars, which made every bar of a loop sound different.)
    """
    out = loop.copy()
    bounds = [*bar_starts, len(loop)]
    for start, end, rate in zip(bounds, bounds[1:], rates):
        ratio = rate / sample_rate
        if ratio < 1:
            i = np.arange(end - start)
            held = np.ceil(np.floor(i * ratio) / ratio).astype(int)
            out[start:end] = loop[start + np.minimum(held, i)]
    return out


def envelope(x: np.ndarray, sample_rate: int, seconds: float = 0.01) -> np.ndarray:
    """The level of a loop over time: a moving average (as root mean
    square) over ``seconds``, wrapping around the ends of the loop."""
    width = min(len(x), max(1, int(seconds * sample_rate)))
    power = np.mean(np.square(x), axis=1)
    left = width // 2
    padded = np.concatenate([power[len(x) - left :], power, power[: width - left]])
    total = np.concatenate([[0.0], np.cumsum(padded)])
    mean = (total[width:] - total[:-width])[: len(x)] / width
    return np.sqrt(np.maximum(mean, 0.0))


def process_loop(
    loop: np.ndarray,
    sample_rate: int,
    board: pb.Pedalboard,
    bar_starts: list[int] | None = None,
    set_bar: Callable[[int], None] | None = None,
) -> np.ndarray:
    """Run ``board`` over a loop so that its tail wraps around.

    ``loop`` is ``(samples, channels)``. If ``bar_starts`` and
    ``set_bar`` are given, the loop is processed one bar at a time and
    ``set_bar(bar)`` is called first, so that effect settings can
    change from bar to bar (this is how drift moves the destruction).
    The effects keep their state between bars, so changes do not click.
    """
    if len(board) == 0:
        return loop.copy()
    x = loop.T.astype(np.float32)
    if bar_starts is None:
        bar_starts = [0]
    bounds = list(bar_starts) + [x.shape[1]]
    board.reset()
    n = x.shape[1]
    passes = 1 + max(1, math.ceil(WARM_UP_SECONDS * sample_rate / n))
    pieces = []
    for _pass in range(passes):
        for bar in range(len(bounds) - 1):
            if set_bar is not None:
                set_bar(bar)
            pieces.append(
                board(x[:, bounds[bar] : bounds[bar + 1]], sample_rate, reset=False)
            )
    # When processing piece by piece, some effects hold a few samples
    # back, so the output stream is ``held`` samples short and that much
    # late. Reading the last pass ``held`` samples earlier undoes both,
    # and keeps the result exactly ``n`` long.
    stream = np.concatenate(pieces, axis=1)
    held = passes * n - stream.shape[1]
    out = stream[:, (passes - 1) * n - held : passes * n - held]
    if out.shape[1] != n:
        raise RuntimeError(f"effect returned {out.shape[1]} samples, expected {n}")
    return out.T.astype(np.float64)


CONTOUR = 0.6
"""How much of the clean loudness contour (in decibels, as a fraction)
returns at full destruction."""


class Destruction:
    """The destruction chain for one layer, with a per-bar amount.

    ``amounts`` gives the destruction (0 to 1) for each bar. ``scale``
    lowers it for layers that should stay cleaner (the low end).
    ``resonance_hz`` is the pitch the resonant feedback rings at.
    ``crush`` turns on the bit and sample-rate reduction.

    Heavy distortion raises quiet moments until everything is equally
    loud, and the rhythm disappears into steady noise. So the loudness
    contour of the clean sound is partly put back afterwards, more so
    the higher the destruction: the result is harsh but keeps its shape.
    """

    def __init__(
        self,
        amounts: np.ndarray,
        sample_rate: int,
        resonance_hz: float,
        scale: float = 1.0,
        crush: bool = True,
    ) -> None:
        self.amounts = np.clip(np.asarray(amounts, dtype=float) * scale, 0, 1)
        self.sample_rate = sample_rate
        self.distortion = pb.Distortion(drive_db=0.0)
        self.bitcrush = pb.Bitcrush(bit_depth=16)
        self.crush = crush
        self.comb = pb.Delay(delay_seconds=1.0 / resonance_hz, feedback=0.0, mix=0.0)
        plugins: list = []
        if self.amounts.max() > 0.01:
            plugins = [self.comb, self.distortion]
            if crush:
                plugins.append(self.bitcrush)
        self.board = pb.Pedalboard(plugins)

    def set_bar(self, bar: int) -> None:
        d = float(self.amounts[bar])
        self.distortion.drive_db = 30.0 * d
        self.bitcrush.bit_depth = 16.0 - 11.0 * d
        self.comb.feedback = 0.85 * d
        self.comb.mix = 0.35 * d

    def __call__(self, loop: np.ndarray, bar_starts: list[int]) -> np.ndarray:
        if len(self.board) == 0:
            return loop.copy()
        sr = self.sample_rate
        out = process_loop(loop, sr, self.board, bar_starts, self.set_bar)
        if self.crush:
            rates = np.maximum(2000.0, sr * 2.0 ** (-4.0 * self.amounts))
            out = hold_samples(out, sr, rates, bar_starts)
        return self._restore_contour(loop, out, bar_starts)

    def _restore_contour(
        self, clean: np.ndarray, harsh: np.ndarray, bar_starts: list[int]
    ) -> np.ndarray:
        before, after = (envelope(x, self.sample_rate) for x in (clean, harsh))
        if before.max() <= 0 or after.max() <= 0:
            return harsh
        before, after = before / before.max(), after / after.max()
        ratio = np.clip(before / np.maximum(after, 1e-6), 1e-4, 1.0)
        # The amount glides from bar to bar, so that drift does not click.
        amount = np.interp(
            np.arange(len(clean)), bar_starts, self.amounts, period=len(clean)
        )
        return harsh * (ratio ** (CONTOUR * amount))[:, None]


def rms(x: np.ndarray) -> float:
    """Root mean square: the square root of the average squared sample.
    A common measure of how loud a sound is on average."""
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def db_to_gain(db: float) -> float:
    return 10.0 ** (db / 20.0)
