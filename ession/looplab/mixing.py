"""Keep every layer of a mix audible, and set how harsh a track sounds.

Terms used here:

- A **layer** is one finished track of a mix.
- **Masking** means that a sound cannot be heard because a louder sound has
  similar frequencies at the same moment, or just before.
- The **audibility** of a layer is the share of its loudness that is left
  when the other layers play too: 1 if nothing covers it, 0 if it cannot be
  heard. It comes from a simple model of hearing (:func:`audibility`).
- **Ducking** means that one sound becomes quieter while another one plays.

Every function treats the sound as a loop: its end leads into its start.
"""

from __future__ import annotations

import numpy as np
from scipy import fft

from ession.looplab.effects import envelope

BANDS = 36
"""Frequency bands of the hearing model, with equal distances on the ERB
scale (which follows the width of the bands in which the ear hears)."""
FRAME_SECONDS, HOP_SECONDS = 0.043, 0.01
LISTENING_LEVEL = 75.0
"""The level at which the mix is assumed to be played, in decibels (SPL)."""
GROWTH = 0.23
"""Loudness grows with the energy to this power."""
INAUDIBLE, FAINT, CLEAR = 0.095, 0.16, 0.3
"""Limits of audibility for the words in :func:`in_words`. They were chosen
after one person had rated 24 mixes of real recordings."""
ROUNDS = 16

BASS_HZ = 150.0
"""Ducking never lowers a layer below this frequency, and it is only fully
active an octave higher, so that drums keep their weight."""


TONE_DB, LEVEL_DB, DUCK_DB = 6.0, 6.0, 9.0
"""The largest changes that :func:`make_room` makes, in decibels: a fixed
filter on a covered layer, a rise of that whole layer, and the reduction of
the other layers at the moments and frequencies at which they cover it."""
RELEASE = 0.08
"""Time in seconds in which a reduction fades by 8 decibels."""


# ── The model of hearing ────────────────────────────────────────


def _scale(hz):
    """Frequency on the ERB scale (Glasberg and Moore, 1990)."""
    return 21.4 * np.log10(1 + 0.00437 * np.asarray(hz))


def _centres(rate: int) -> np.ndarray:
    return np.linspace(_scale(40), _scale(min(16000, 0.45 * rate)), BANDS)


def _curves(lines: np.ndarray, rate: int) -> np.ndarray:
    """One triangle over frequency for each band. They add up to 1. The
    outer bands also hold everything beyond them."""
    centres = _centres(rate)
    place = (_scale(lines) - centres[0]) / (centres[1] - centres[0])
    place = np.clip(place, 0, BANDS - 1)
    return np.maximum(0, 1 - np.abs(place[None] - np.arange(BANDS)[:, None]))


def _hertz(rate: int) -> np.ndarray:
    return (10 ** (_centres(rate) / 21.4) - 1) / 0.00437


def _levels(x: np.ndarray, rate: int) -> np.ndarray:
    """Energy in every frame and band, as ``(frames, bands)``."""
    n = len(x)
    size = 2 * round(FRAME_SECONDS * rate / 2)
    count = max(8, round(n / rate / HOP_SECONDS))
    starts = np.round(np.arange(count) * n / count).astype(int) - size // 2
    window = (np.sin(np.pi * (np.arange(size) + 0.5) / size) ** 2).astype(np.float32)
    curves = _curves(fft.rfftfreq(size, 1 / rate), rate).T
    out = np.empty((count, BANDS))
    for first in range(0, count, 512):  # in parts, to save memory
        places = (starts[first : first + 512, None] + np.arange(size)) % n
        frames = x[places].astype(np.float32) * window[:, None]
        power = np.mean(np.abs(fft.rfft(frames, axis=1)) ** 2, axis=2)
        out[first : first + 512] = power @ curves
    return out


def _covering(energy: np.ndarray, rate: int) -> np.ndarray:
    """What a sound covers: its energy, spread to other bands and moments.

    It falls by 25 decibels for each band width towards low frequencies, by
    10 towards high ones, and by 1.5 in each frame of 10 milliseconds after
    the sound.
    """
    width = np.diff(_centres(rate)[:2])[0]
    above = (np.arange(BANDS)[:, None] - np.arange(BANDS)[None]) * width
    out = energy @ (10 ** (-np.where(above >= 0, 10 * above, -25 * above) / 10)).T
    for k in (1, 2, 4, 8, 16, 32):  # together these reach 63 frames
        out = np.maximum(out, np.roll(out, k, axis=0) * 10 ** (-0.15 * k))
    return out


class _Listener:
    """The hearing model for one mix."""

    def __init__(self, energies: list[np.ndarray], rate: int) -> None:
        self.rate = rate
        total = float(np.sum(energies, axis=0).sum(axis=1).mean())
        self.scale = 10 ** (LISTENING_LEVEL / 10) / max(total, 1e-30)
        khz = _hertz(rate) / 1000
        # The quietest audible level at each frequency (Terhardt, 1979).
        quiet = 3.64 * khz**-0.8 - 6.5 * np.exp(-0.6 * (khz - 3.3) ** 2) + 1e-3 * khz**4
        self.quiet = 10 ** (np.minimum(quiet, 70) / 10)

    def alone(self, energy: np.ndarray) -> np.ndarray:
        return (energy * self.scale + self.quiet) ** GROWTH - self.quiet**GROWTH

    def audible(self, energies: list[np.ndarray], covers: list[np.ndarray]) -> np.ndarray:
        """The audibility of every layer."""
        everything, out = np.sum(covers, axis=0), []
        for own, cover in zip(energies, covers):
            rest = np.maximum(everything - cover, 0) * self.scale + self.quiet
            left = (own * self.scale + rest) ** GROWTH - rest**GROWTH
            whole = self.alone(own).sum()
            out.append(left.sum() / whole if whole > 0 else 0.0)
        return np.array(out)


def audibility(tracks: list[np.ndarray], rate: int) -> list[float]:
    """How much of each layer's loudness is left in the mix, from 0 to 1.

    The sound is divided into 36 bands and frames of 43 milliseconds. In
    each of these, the loudness of the layer next to the masking of the
    others is compared with its loudness alone. **Limitation:** this is a
    rough model of hearing and does not replace listening. It ignores that
    the ear separates sounds by their direction, pitch and rhythm.
    """
    energies = [_levels(x, rate) for x in tracks]
    if not any(e.any() for e in energies):
        return [0.0] * len(tracks)
    covers = [_covering(e, rate) for e in energies]
    return [float(v) for v in _Listener(energies, rate).audible(energies, covers)]


def in_words(value: float) -> str:
    """The audibility of a layer in plain words."""
    if value < INAUDIBLE:
        return "practically inaudible"
    return "faint" if value < FAINT else "audible" if value < CLEAR else "clearly audible"


# ── Making room ─────────────────────────────────────────────────


def _decibels(energy: np.ndarray) -> np.ndarray:
    return 10 * np.log10(energy + 1e-20)


def wanted_audibility(amount: float, layers: int) -> float:
    """The audibility that every layer should reach. More layers share the
    same attention, so each one needs less."""
    return 0.6 * amount / layers


def _attacks(level: np.ndarray) -> np.ndarray:
    """Where a band rises suddenly: 1 there and for 30 milliseconds after."""
    before = np.maximum(np.roll(level, 2, axis=0), np.roll(level, 3, axis=0))
    rise = np.clip((level - before - 6) / 6, 0, 1)
    return np.maximum.reduce([np.roll(rise, k, axis=0) for k in range(4)])


def _plan(
    energies: list[np.ndarray], rate: int, amount: float
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """For every layer: the fixed boost of each band, and the reduction in
    each frame and band. Both are in decibels.

    Each layer has one effort from 0 to 1, which scales its boost and how
    far the others make way for it. The efforts of layers with too little
    audibility are raised step by step, until the model hears enough.
    """
    count = len(energies)
    goal = wanted_audibility(amount, sum(bool(e.any()) for e in energies))
    listener = _Listener(energies, rate)
    covers = [_covering(e, rate) for e in energies]
    everything = np.sum(covers, axis=0)
    hertz = _hertz(rate)
    levels = [_decibels(e) for e in energies]
    important, shapes, free = [], [], []
    for level, energy, cover in zip(levels, energies, covers):
        loud = listener.alone(energy)
        top = np.percentile(loud.max(axis=1), 75) or loud.max() or 1.0
        weight = np.clip(loud / top, 0, 1)
        important.append(weight)
        near = np.clip(1 + (level - _decibels(np.maximum(everything - cover, 0))) / 20, 0, 1)
        shape = (weight * near).mean(axis=0)
        shape = shape / (shape.max() or 1.0)
        shapes.append(np.convolve(np.pad(shape, 2, "edge"), [0.1, 0.2, 0.4, 0.2, 0.1], "valid"))
        free.append(np.clip(np.log2(hertz / BASS_HZ), 0, 1) * (1 - _attacks(level)))
    # How far layer i covers what is important in layer j.
    over = {
        (i, j): important[j] * np.clip((_decibels(covers[i]) - levels[j] + 3) / 12, 0, 1)
        for i in range(count) for j in range(count) if i != j
    }
    effort = np.zeros(count)

    def gains(effort):
        boosts = [e * (LEVEL_DB + TONE_DB * shape) for e, shape in zip(effort, shapes)]
        cuts = []
        for i in range(count):
            cut = np.zeros_like(energies[i])
            for j in range(count):
                if effort[j] > effort[i]:
                    cut = np.maximum(cut, (effort[j] - effort[i]) * DUCK_DB * over[i, j])
            cut *= free[i]
            for k in (1, 2, 4, 8, 16, 32, 64):
                fall = 8 * k * HOP_SECONDS / RELEASE
                cut = np.maximum(cut, np.roll(cut, k, axis=0) - fall)
            # The slow end of a reduction must not touch the next attack.
            cut *= free[i]
            cuts.append((np.roll(cut, 1, axis=0) + 2 * cut + np.roll(cut, -1, axis=0)) / 4)
        return boosts, cuts

    silent = np.array([not e.any() for e in energies])
    for _ in range(ROUNDS):
        boosts, cuts = gains(effort)
        changed = [e * 10 ** ((b - c) / 10) for e, b, c in zip(energies, boosts, cuts)]
        heard = listener.audible(changed, [_covering(e, rate) for e in changed])
        step = np.where((effort > 0) | (heard < goal), 0.75 * (goal - heard) / goal, 0)
        new = np.where(silent, 0, np.clip(effort + step, 0, 1))
        if np.abs(new - effort).max() < 0.01:
            break
        effort = new
    return gains(effort)


def make_room(tracks: list[np.ndarray], rate: int, amount: float) -> list[np.ndarray]:
    """Change the layers so that each of them can be heard in the mix.

    ``amount`` from 0 (no change) to 1 says how audible every layer should be.
    The result is meant for listening to the mix, and not for saving the layers.

    Three means work together: a fixed filter that raises a covered layer
    where the others leave most space, a small rise of the whole layer, and
    ducking of the other layers by frequency. Layers that are audible enough
    and cover nothing important stay exactly as they are.
    """
    if amount == 0 or len(tracks) < 2 or not any(x.any() for x in tracks):
        return tracks
    boosts, cuts = _plan([_levels(x, rate) for x in tracks], rate, amount)
    out = []
    for x, boost, cut in zip(tracks, boosts, cuts):
        if boost.max() < 0.05 and cut.max() < 0.05:
            out.append(x)
            continue
        n, count = len(x), len(cut)
        curves = _curves(fft.rfftfreq(n, 1 / rate), rate)
        spectrum = fft.rfft(x, axis=0) * (10 ** (boost / 20) @ curves)[:, None]
        y = fft.irfft(spectrum, n, axis=0)
        places = np.arange(count) * n / count
        for band in np.flatnonzero(cut.max(axis=0) >= 0.05):
            lowered = np.interp(np.arange(n), places, 1 - 10 ** (-cut[:, band] / 20), period=n)
            y -= fft.irfft(spectrum * curves[band][:, None], n, axis=0) * lowered[:, None]
        out.append(y)
    return out


# ── Loudness and harshness ──────────────────────────────────────


def loudness(x: np.ndarray, rate: int) -> float:
    """The loudness of a loop in LUFS, a unit that follows hearing.

    This is the method of the standard ITU-R BS.1770: high frequencies count
    more and very low ones less, and quiet parts do not count.
    """
    n = len(x)
    z = np.exp(-2j * np.pi * fft.rfftfreq(n, 1 / rate) / rate)
    weight = np.ones(len(z), dtype=complex)
    for hz, q, gain in ((1681.974450955533, 0.7071752369554196, 3.999843853973347),
                        (38.13547087602444, 0.5003270373238773, None)):
        k = np.tan(np.pi * hz / rate)
        if gain is None:
            top = (1.0, -2.0, 1.0)
        else:
            high = 10 ** (gain / 20)
            middle = high**0.4996667741545416
            top = (high + middle * k / q + k * k, 2 * (k * k - high), high - middle * k / q + k * k)
        low = (1 + k / q + k * k, 2 * (k * k - 1), 1 - k / q + k * k)
        if gain is None:
            low = (1.0, low[1] / low[0], low[2] / low[0])
        weight *= np.polyval(top[::-1], z) / np.polyval(low[::-1], z)
    y = fft.irfft(fft.rfft(x, axis=0) * weight[:, None], n, axis=0)
    total = np.concatenate([[0.0], np.cumsum(np.sum(y**2, axis=1))])
    width, hop = min(n, round(0.4 * rate)), max(1, round(0.1 * rate))
    starts = np.arange(0, n - width + 1, hop)
    power = (total[starts + width] - total[starts]) / width
    power = power[power > 10 ** ((-70 + 0.691) / 10)]
    if not len(power):
        return -np.inf
    power = power[power >= power.mean() / 10]
    return float(-0.691 + 10 * np.log10(power.mean()))


def _equally_loud(y: np.ndarray, x: np.ndarray, rate: int) -> np.ndarray:
    before, after = loudness(x, rate), loudness(y, rate)
    if not np.isfinite(before) or not np.isfinite(after):
        before, after = (10 * np.log10(np.mean(v**2) + 1e-30) for v in (x, y))
    return y * 10 ** ((before - after) / 20)


def set_harshness(x: np.ndarray, rate: int, amount: float) -> np.ndarray:
    """Make a whole track harsher (up to 1) or softer (down to -1).

    **Harsher:** the peaks are flattened (*saturation*), which adds
    overtones. The range around 3000 hertz, where the ear is most
    sensitive, is raised first, so it gets most of them. Below about 200
    hertz the clean sound is kept. **Softer:** the range from 2000 to 9000
    hertz is lowered, by up to 4 decibels always and up to 12 at its loudest
    moments. The loudness (:func:`loudness`) stays the same in both cases.
    """
    if amount == 0 or not x.any():
        return x
    if x.ndim == 2 and x.shape[1] == 2 and np.array_equal(x[:, 0], x[:, 1]):  # one channel is enough
        return np.repeat(set_harshness(x[:, :1], rate, amount), 2, axis=1)
    if amount < 0:
        n = len(x)
        hz = np.maximum(fft.rfftfreq(n, 1 / rate), 1e-3)
        spectrum = fft.rfft(x, axis=0)
        part = 1 / np.sqrt((1 + (2000 / hz) ** 4) * (1 + (hz / 9000) ** 4))
        band = fft.irfft(spectrum * part[:, None], n, axis=0)
        level = envelope(band, rate, 0.02)
        loud = np.clip(1 + 20 * np.log10(level / max(level.max(), 1e-12) + 1e-9) / 18, 0, 1)
        gain = 10 ** (amount * (4 + 8 * loud) / 20)
        return _equally_loud(x - band * (1 - gain)[:, None], x, rate)
    return _equally_loud(harsher(x, rate, amount, max(2, int(np.ceil(352800 / rate)))), x, rate)


def harsher(x: np.ndarray, rate: int, amount: float, times: int = 4) -> np.ndarray:
    """The harsher half of :func:`set_harshness`, without setting the loudness afterwards.

    The peaks are flattened at ``times`` the sample rate. A lower number is quicker and
    lets a few more wrong tones through.
    """
    n = len(x)
    hz = np.maximum(fft.rfftfreq(n, 1 / rate), 1e-3)
    spectrum = fft.rfft(x, axis=0)
    raised = 10 ** (12 * amount * np.exp(-0.5 * (np.log2(hz / 3000) / 1.1) ** 2) / 20)
    high = 1 / (1 + (200 / hz) ** 4)
    # Strong bass would use up the curve and push the higher sound away.
    given = spectrum * (raised * (0.2 + 0.8 * high))[:, None]
    # New overtones above the highest possible frequency would come back as
    # wrong tones, so the peaks are flattened at a higher sample rate.
    # These transforms are large. 32 bits are enough for them, and take half the time.
    pushed = fft.irfft(given.astype(np.complex64), n * times, axis=0).astype(np.float64) * times
    drive = 10 ** (24 * amount / 20) / np.abs(pushed).max()
    bent = fft.rfft((_flattened(pushed * drive) / drive).astype(np.float32), axis=0)[: len(hz)] / times
    bent *= np.exp(1j * np.pi * hz / (rate * times))[:, None]  # half a sample earlier
    if n % 2 == 0:
        bent[-1] = 0  # the highest line cannot be stored correctly
    # Half clean and half flattened, so that weak high sounds are raised too.
    clean, bent = spectrum * (raised * high)[:, None], bent * high[:, None]
    bent *= np.sqrt(np.sum(np.abs(clean) ** 2) / max(np.sum(np.abs(bent) ** 2), 1e-30))
    mixed = spectrum * (1 - high)[:, None] + (clean + bent) / 2
    return fft.irfft(mixed, n, axis=0)


def _flattened(x: np.ndarray) -> np.ndarray:
    """The curve tanh, averaged between each sample and the one before.

    The average comes from the integral of the curve. It adds far fewer wrong
    tones than the curve itself (*antiderivative antialiasing*), and is half a
    sample late.
    """
    whole = np.abs(x) + np.log1p(np.exp(-2 * np.abs(x)))
    step = x - np.roll(x, 1, axis=0)
    small = np.abs(step) < 1e-4
    out = (whole - np.roll(whole, 1, axis=0)) / np.where(small, 1, step)
    out[small] = np.tanh(x[small] - step[small] / 2)
    return out
