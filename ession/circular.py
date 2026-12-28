"""Tools for sound that repeats without a click.

A **loop** here is a sound whose end continues into its start, as if the
samples lay on a circle. The functions in this module keep that property.
A window that reaches over the end reads on from the start, and an echo that
rings past the end is added to the start. No repair of the seam is needed
afterwards.

The **short-time spectrum** cuts a sound into short overlapping parts
(*frames*) and gives the strength and phase of every frequency in each frame.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable

import numpy as np
from scipy import fft

from ession.audio import Audio
from ession.looplab.analysis import resample
from ession.looplab.sounds import make_circular

QUIET = 1e-9
"""Added before a division or a logarithm, so that silence gives no error."""


class Memo:
    """Keeps results that are needed again, so that they are computed once.

    A result is found by its name, its settings and the *content* of the
    sounds it was made from. When the store is larger than ``limit`` bytes,
    the results that were not used for the longest time are dropped.
    """

    def __init__(self, limit: int = 600_000_000) -> None:
        self.limit, self.size = limit, 0
        self._kept: OrderedDict[tuple, tuple[object, int]] = OrderedDict()

    def get(self, make: Callable[[], object], name: str, *inputs):
        """The result of ``make()``, or the one that was kept for ``inputs``."""
        key = (name, *(
            (hashlib.blake2b(np.ascontiguousarray(x), digest_size=16).digest(), x.shape)
            if isinstance(x, np.ndarray) else x for x in inputs
        ))
        if key in self._kept:
            self._kept.move_to_end(key)
            return self._kept[key][0]
        result = make()
        parts = result if isinstance(result, tuple) else (result,)
        size = sum(x.nbytes for x in parts if isinstance(x, np.ndarray))
        if size <= self.limit:
            self._kept[key] = (result, size)
            self.size += size
            while self.size > self.limit:
                self.size -= self._kept.popitem(last=False)[1][1]
        return result


def as_loop(
    audio: Audio, seconds: float, sample_rate: int = Audio.DEFAULT_SAMPLE_RATE,
    start: float = 0.0, whole: bool = False, fade: float = 0.05,
) -> Audio:
    """Make a stereo loop of exactly ``seconds`` from any recording.

    Normally a piece is cut out at ``start`` (in seconds). Its beginning is
    crossfaded over ``fade`` seconds with the sound that follows the piece.
    A recording that is too short is first repeated.

    ``whole=True`` is for a recording that already is a loop. All of it is
    used, and its speed is changed so that a whole number of repetitions fits.
    This also changes the pitch, by the same factor as the tempo.
    """
    length = round(seconds * sample_rate)
    if length < 1:
        raise ValueError(f"The loop must be longer than 0 seconds, not {seconds}")
    audio = audio.to_stereo()
    if whole:
        times = max(1, round(seconds / audio.duration))
        # The Fourier method treats the sound as a circle, so the seam stays.
        spectrum = fft.rfft(audio.data, axis=0)
        one = fft.irfft(_resized(spectrum, length, len(audio) * times, times), length, axis=0)
        return Audio(one * length / (len(audio) * times), sample_rate, 32)
    first = round(start * audio.sample_rate)
    if not 0 <= first < len(audio):
        raise ValueError(f"The start, {start} s, is outside the recording ({audio.duration:.2f} s)")
    piece = Audio(audio.data[first:first + int((seconds + fade + 0.1) * audio.sample_rate)],
                  audio.sample_rate, 32)
    if piece.sample_rate != sample_rate:
        piece = resample(piece, sample_rate)
    data = piece.data
    need = length + round(fade * sample_rate)
    if len(data) < length:
        overlap = min(round(fade * sample_rate), len(data) // 4)
        data = make_circular(data, len(data) - overlap, sample_rate, fade)
        data = np.tile(data, (-(-need // len(data)), 1))
    return Audio(make_circular(data[:need], length, sample_rate, fade), sample_rate, 32)


def _resized(spectrum: np.ndarray, length: int, total: int, times: int) -> np.ndarray:
    """The spectrum of ``times`` repetitions, with room for ``length`` samples.

    Repeating a loop puts empty lines between the lines of its spectrum.
    """
    out = np.zeros((length // 2 + 1, spectrum.shape[1]), dtype=complex)
    count = min(len(spectrum), (length // 2) // times + 1)
    out[: count * times : times] = spectrum[:count] * times
    return out


def filter_loop(
    data: np.ndarray, rate: int, gain: Callable[[np.ndarray], np.ndarray], reach: float = 0.5
) -> np.ndarray:
    """Change the strength of each frequency of a loop, given by ``gain`` (of hertz).

    A Fourier transform is slow if the number of samples has a large prime
    factor. The loop is therefore extended on both sides with its own
    continuation, to a length that is fast, and cut back afterwards. ``reach``
    is the time in seconds after which the filter has died away.
    """
    length, side = len(data), round(reach * rate)
    size = fft.next_fast_len(length + 2 * side, real=True)
    longer = np.take(data, np.arange(size) - side, axis=0, mode="wrap")
    spectrum = fft.rfft(longer.T, axis=1) * gain(fft.rfftfreq(size, 1 / rate))
    return fft.irfft(spectrum, size, axis=1).T[side : side + length]


def without_rumble(audio: Audio, below: float = 25.0) -> Audio:
    """Remove a constant offset and everything too low to be heard.

    Some recordings have most of their energy there. It makes every
    measurement of loudness or tone colour misleading, so it should be removed
    before a sound is used. The timing stays the same, and a loop stays a loop.
    """
    data = filter_loop(audio.data, audio.sample_rate, lambda hz: 1 / np.sqrt(
        1 + (below / np.maximum(hz, 1e-6)) ** 12))
    out = Audio(data, audio.sample_rate, audio.bit_depth)
    out.metadata = dict(audio.metadata)
    return out


def same_shape(a: Audio, b: Audio) -> None:
    """Raise an error if two loops cannot be combined sample by sample."""
    if a.sample_rate != b.sample_rate or a.data.shape != b.data.shape:
        raise ValueError(
            "Both loops need the same length, sample rate and number of channels. "
            "Use as_loop to make them equal."
        )


def frame_size(seconds: float, sample_rate: int) -> tuple[int, int]:
    """The length of a frame and the distance between frames, in samples.

    Frames start a quarter of their length apart.
    """
    quarter = max(4, round(seconds * sample_rate / 4))
    return 4 * quarter, quarter


def _frames(length: int, size: int, hop: int) -> np.ndarray:
    """For every frame, the places of its samples on the circle."""
    count = max(4, -(-length // hop))
    starts = np.round(np.arange(count) * length / count).astype(int) - size // 2
    return (starts[:, None] + np.arange(size)[None]) % length


def _window(size: int) -> np.ndarray:
    return np.sin(np.pi * (np.arange(size) + 0.5) / size) ** 2


def spectra(data: np.ndarray, size: int, hop: int) -> np.ndarray:
    """The short-time spectrum of a loop, as (channels, frames, frequencies)."""
    places = _frames(len(data), size, hop)
    window = _window(size).astype(np.float32)
    # Numbers with 32 bits are exact enough here and take half the time.
    return np.stack([
        fft.rfft(channel[places] * window, axis=1) for channel in data.T.astype(np.float32)
    ])


def from_spectra(spectrum: np.ndarray, length: int, size: int, hop: int) -> np.ndarray:
    """The loop of ``length`` samples that belongs to a short-time spectrum."""
    places = _frames(length, size, hop).ravel()
    window = _window(size)
    weight = np.bincount(places, np.tile(window**2, spectrum.shape[1]), length)
    channels = [
        np.bincount(places, (fft.irfft(channel, size, axis=1) * window).ravel(), length)
        for channel in spectrum
    ]
    return np.stack(channels, axis=1) / np.maximum(weight, 1e-3)[:, None]


def smooth(values: np.ndarray, width: float) -> np.ndarray:
    """Average along the first axis of a loop, with a bell curve.

    ``width`` is the standard deviation of the curve, in samples.
    """
    if width <= 0:
        return values
    lines = fft.rfftfreq(len(values))
    curve = np.exp(-2 * (np.pi * lines * width) ** 2).astype(values.dtype)
    spectrum = fft.rfft(values.T, axis=-1) * curve
    return fft.irfft(spectrum, len(values), axis=-1).T


def add_wrapped(loop: np.ndarray, sound: np.ndarray, start: int) -> None:
    """Add a sound to a loop. What reaches over the end continues at the start."""
    length = len(loop)
    at, done = start % length, 0
    while done < len(sound):
        count = min(length - at, len(sound) - done)
        loop[at:at + count] += sound[done:done + count]
        at, done = 0, done + count


def convolve_loop(loop: np.ndarray, response: np.ndarray) -> np.ndarray:
    """Let every sample of a loop start its own copy of ``response``.

    This is convolution. If the response is a recorded echo, the loop sounds
    as if it were played in the place of that echo.
    """
    size = fft.next_fast_len(len(loop) + len(response) - 1, real=True)
    sound = fft.irfft(fft.rfft(loop.T, size, axis=1) * fft.rfft(response.T, size, axis=1), size, axis=1)
    out = np.zeros((len(loop), response.shape[1]))
    add_wrapped(out, sound.T[: len(loop) + len(response) - 1], 0)
    return out
