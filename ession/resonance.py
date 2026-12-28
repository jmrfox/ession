"""Measure how a recording rings.

A struck piece of metal rings at certain frequencies, and each of them fades
at its own speed. One such frequency with its strength and fading time is
called a **mode**. :func:`find_modes` measures the modes of a recording, and
:class:`Modes` holds them. A **resonator** is a filter that rings at one mode
when a sound is sent into it. A bank of resonators therefore answers any
sound, such as a drum hit, roughly as the recorded object would.

The modes of metal are *inharmonic*: they are not whole multiples of one
frequency, as those of a string are. :meth:`Modes.tuned` moves all of them by
the same factor, which changes the note and keeps this metallic character.

:mod:`ession.instrument` plays the modes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft

from ession.audio import Audio


@dataclass(frozen=True)
class Modes:
    """The frequencies at which something rings.

    ``frequencies`` are in Hz. ``decays`` are the times in seconds in which
    each mode fades by 60 decibels. ``amplitudes`` are complex numbers: their
    size is the strength at the start and their angle is the phase.
    """

    frequencies: np.ndarray
    decays: np.ndarray
    amplitudes: np.ndarray

    def __len__(self) -> int:
        return len(self.frequencies)

    @property
    def root(self) -> float:
        """The frequency of the strongest mode, used as the note of the instrument.

        Strength here is the energy of the whole ringing. For an inharmonic
        sound the note that a person hears can be another one.
        """
        return float(self.frequencies[np.argmax(np.abs(self.amplitudes) ** 2 * self.decays)])

    def tuned(self, frequency: float) -> Modes:
        """The same modes, all moved by one factor, so that the :attr:`root` lies at ``frequency``."""
        if frequency <= 0:
            raise ValueError(f"The frequency must be more than 0, not {frequency}")
        return Modes(self.frequencies * frequency / self.root, self.decays, self.amplitudes)

    def response(self, sample_rate: int, seconds: float | None = None, width: float = 0.0
                 ) -> np.ndarray:
        """The sound of the bank after one very short click, in stereo.

        ``width`` from 0 to 1 spreads neighbouring modes to the left and right.
        Modes above 45 percent of the sample rate are left out.
        """
        if seconds is None:
            seconds = float(self.decays.max())
        length, block = max(1, round(seconds * sample_rate)), 1024
        used = np.flatnonzero((self.frequencies > 0) & (self.frequencies < 0.45 * sample_rate))
        speed = -3 * np.log(10) / self.decays[used] + 2j * np.pi * self.frequencies[used]
        # Each block of samples is the first one, turned and shrunk. This saves most of the work.
        first = self.amplitudes[used, None] * np.exp(speed[:, None] * np.arange(block) / sample_rate)
        later = np.exp(speed * np.arange(-(-length // block))[:, None] * block / sample_rate)
        side = width * np.where(used % 2, -1, 1)
        channels = []
        for gain in (np.sqrt(1 - side), np.sqrt(1 + side)):
            turned = later * gain
            channels.append((turned.real @ first.real - turned.imag @ first.imag).ravel()[:length])
        return np.stack(channels, axis=1)


def _band_modes(signal: np.ndarray, rate: float, order: int) -> tuple[np.ndarray, np.ndarray]:
    """The modes in a narrow band, with the method ESPRIT.

    A sum of fading tones has a hidden regularity: the pattern of the samples
    a moment later is the same pattern, with each tone turned and shrunk by a
    fixed factor (its *pole*). ESPRIT separates the pattern from the noise and
    reads these factors from it. It separates tones that lie closer together
    than an ordinary spectrum of the same length can show.
    """
    rows = min(len(signal) // 2, 160)
    table = np.lib.stride_tricks.sliding_window_view(signal, rows).T
    # This is table @ table.conj().T. Neighbours on a diagonal of it differ only by the first and
    # the last product of their sums, so everything follows from the first row.
    products = np.empty((rows, rows), dtype=complex)
    products[0] = table[0] @ table.conj().T
    products[:, 0] = products[0].conj()
    head, tail = signal[: rows - 1], signal[table.shape[1] :]
    change = np.outer(tail, tail.conj()) - np.outer(head, head.conj())
    for i in range(1, rows):
        products[i, 1:] = products[i - 1, :-1] + change[i - 1]
    strength, pattern = np.linalg.eigh(products)  # from the weakest to the strongest
    strength, pattern = strength[::-1], pattern[:, ::-1]
    count = min(order, int(np.sum(strength > 1e-5 * strength[0])), rows - 1)
    pattern = pattern[:, :count]
    poles = np.linalg.eigvals(np.linalg.lstsq(pattern[:-1], pattern[1:], rcond=None)[0])
    poles = poles[(np.abs(poles) > 1e-3)]
    poles = poles / np.maximum(np.abs(poles), 1.0)  # a tone that grows is treated as steady
    steps = np.arange(len(signal))[:, None]

    def strengths(poles: np.ndarray) -> np.ndarray:
        return np.linalg.lstsq(poles[None] ** steps, signal, rcond=1e-3)[0]

    # Noise can split one tone into two that lie closer together than the
    # length of the signal allows to tell apart. Only the stronger is kept.
    amplitudes = strengths(poles)
    energy = np.abs(amplitudes) ** 2 * (np.abs(poles[None] ** steps) ** 2).sum(axis=0)
    kept: list[int] = []
    for i in np.argsort(-energy):
        apart = np.abs(np.angle(poles[i] / poles[kept])) * len(signal) / (2 * np.pi)
        if np.all(apart > 0.5):
            kept.append(i)
    poles = poles[kept]
    amplitudes = strengths(poles)
    return poles, amplitudes


def find_modes(
    audio: Audio, start: float = 0.0, seconds: float = 1.5, count: int = 60,
    low: float = 40.0, high: float = 9000.0, shortest: float = 0.1, longest: float = 12.0,
) -> Modes:
    """Measure the strongest ``count`` modes of a recording.

    ``start`` is best a little after a hit, when only the ringing is left. The
    sound is split into bands of a third of an octave, and each band is
    searched on its own, because the method finds only a few modes at a time.
    Modes that fade by 60 decibels in less than ``shortest`` seconds are
    noise-like and left out. For the choice of the strongest, the energy of a
    mode is multiplied by its frequency. Otherwise the low modes, which carry
    most energy but are heard less well, would take all places. Fading times above ``longest`` are set to it,
    because a sound that is held, such as an alarm, does not fade at all.
    """
    rate = audio.sample_rate
    first = round(start * rate)
    mono = audio.to_mono().data[first:first + round(seconds * rate), 0]
    if len(mono) < 0.1 * rate:
        raise ValueError("At least 0.1 seconds of sound are needed to measure the ringing")
    if not np.any(mono):
        raise ValueError("The chosen part of the recording is silent")
    duration = len(mono) / rate
    # Room at the end keeps the ringing of a band filter from reaching the start.
    size = fft.next_fast_len(len(mono) + round(0.25 * rate))
    spectrum = fft.fft(mono, size)
    line = rate / size
    found = []
    bottom = low
    high = min(high, 0.45 * rate)
    while bottom < high:
        top = min(max(bottom * 2 ** (1 / 3), bottom + 40), high)
        margin = 0.3 * (top - bottom) + 8 / duration
        lines = np.arange(int((bottom - margin) / line), int((top + margin) / line) + 1)
        place = lines * line
        rise = np.clip(np.minimum(place - bottom + margin, top + margin - place) / margin, 0, 1)
        # Taking part of the spectrum also lowers the sample rate to the band's width.
        band = fft.ifft(spectrum[lines % size] * np.sin(np.pi / 2 * rise) ** 2) * len(lines) / size
        band_rate = len(lines) * line
        skip = min(int(np.ceil(1.5 * band_rate / margin)), len(band) // 8)
        usable = band[skip: int(duration * band_rate) - skip]
        if len(usable) >= 12 and np.any(usable):
            poles, amplitudes = _band_modes(usable, band_rate, 12)
            frequency = lines[0] * line + (np.angle(poles) % (2 * np.pi)) / (2 * np.pi) * band_rate
            with np.errstate(divide="ignore"):
                decay = -3 * np.log(10) / (np.log(np.abs(poles)) * band_rate)
            decay = np.where(np.abs(poles) >= 1 - 1e-12, np.inf, decay)
            for f, d, a, p in zip(frequency, decay, amplitudes, poles):
                if bottom <= f < top and d >= shortest:
                    # A real tone is twice as strong as its complex half. The
                    # start of the band was skipped, so the strength is carried
                    # back to it, but at most doubled: a guess for a mode that
                    # fades quickly would otherwise become far too large.
                    back = p**-skip
                    found.append((f, min(d, longest), 2 * a * back * min(1, 2 / abs(back))))
        bottom = top
    if not found:
        raise ValueError("No ringing was found in this part of the recording")
    found.sort(key=lambda mode: -abs(mode[2]) ** 2 * mode[1] * mode[0])
    frequencies, decays, amplitudes = zip(*sorted(found[:count], key=lambda mode: mode[0]))
    return Modes(np.array(frequencies), np.array(decays), np.array(amplitudes))
