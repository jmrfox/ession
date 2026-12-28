"""Imprint the changing tone colour of one recording on another.

The **tone colour** of a sound at one moment is its *spectral envelope*: the
broad outline of how strong the low, middle and high frequencies are, without
the single lines. The **fine structure** is what lies below that outline: the
single tones and the noise. Two names are used throughout:

- The **carrier** is the sound that is heard. It gives the fine structure.
- The **modulator** gives the movement. It is not heard itself.

Five methods of different character are here:

- :func:`vocode` controls the loudness of many frequency bands.
- :func:`transfer_envelope` replaces the outline of the spectrum.
- :func:`common_spectrum` keeps what both sounds have in common.
- :func:`convolve_hits` lets every hit ring through a piece of the other sound.
- :func:`rebuild` adds up moments of one sound until they resemble the other.

All take loops (:func:`ession.circular.as_loop`) and return a loop. The level
of the result is that of the carrier or of the sound that is heard.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import fft

from ession.audio import Audio
from ession.circular import (
    QUIET, add_wrapped, convolve_loop, frame_size, from_spectra, same_shape, smooth, spectra,
)


def _result(data: np.ndarray, like: Audio) -> Audio:
    """The result with the typical level (root mean square) of ``like``."""
    level = np.sqrt(np.mean(data**2))
    gain = np.sqrt(np.mean(like.data**2)) / level if level > QUIET else 1.0
    return Audio(data * gain, like.sample_rate, 32)


def _check_share(name: str, value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be from 0 to 1, not {value}")


def band_curves(lines: np.ndarray, bands: int, low: float, high: float) -> np.ndarray:
    """One curve over frequency for each band. The curves add up to 1.

    The centres have equal distances in pitch. The lowest band also takes
    everything below ``low`` and the highest everything above ``high``.
    """
    place = np.log(np.maximum(lines, 1e-3) / low) / np.log(high / low) * (bands - 1)
    place = np.clip(place, 0, bands - 1)
    distance = np.abs(place[None] - np.arange(bands)[:, None])
    return np.where(distance < 1, np.cos(np.pi / 2 * distance) ** 2, 0.0)


def vocode(
    carrier: Audio, modulator: Audio, bands: int = 32, smoothing: float = 0.004,
    flatten: float = 1.0, shift: int = 0, low: float = 60.0, high: float = 12000.0,
) -> Audio:
    """Let the loudness of the modulator's bands control the carrier's bands.

    This is a channel vocoder. ``smoothing`` (seconds) is how slowly the
    loudness follows. ``flatten`` from 0 to 1 says how far the carrier's own
    changes of loudness are removed from each band first, which makes the
    imprint clearer. With ``shift`` a band controls the carrier band that lies
    so many bands higher, so that a kick can open the middle frequencies.
    """
    same_shape(carrier, modulator)
    _check_share("flatten", flatten)
    if bands < 2 or not 0 < low < high:
        raise ValueError("At least 2 bands are needed, and low must be below high")
    length, rate = len(carrier), carrier.sample_rate
    lines = fft.rfftfreq(length, 1 / rate)
    heard, control = fft.rfft(carrier.data, axis=0), fft.rfft(modulator.data, axis=0)
    curves = band_curves(lines, bands, low, high)
    out = np.zeros_like(heard)
    # Changing the loudness of a band widens it by about this many lines.
    margin = int(length / rate / (2 * min(max(smoothing, 0.002), 0.02))) + 1
    floor = 1e-3 * np.sqrt(np.mean(carrier.data**2)) + QUIET

    def band(spectrum: np.ndarray, first: int, last: int, number: int, count: int) -> np.ndarray:
        """One band as ``count`` complex numbers, whose sizes are the loudness.

        Only the lines of the band are transformed. The result has a low
        sample rate, which makes the method fast.
        """
        part = np.zeros((count, spectrum.shape[1]), dtype=complex)
        part[margin:margin + last - first] = (
            2 * spectrum[first:last] * curves[number][first:last, None])
        return fft.ifft(part, axis=0) * count / length

    for number in range(bands):
        source = number - shift
        if not 0 <= source < bands:
            continue
        used, given = np.flatnonzero(curves[number]), np.flatnonzero(curves[source])
        if not len(used) or not len(given):
            continue
        first, last = used[0], used[-1] + 1
        widest = max(last - first, given[-1] + 1 - given[0])
        count = fft.next_fast_len(int(1.5 * widest) + 2 * margin)
        own = band(heard, first, last, number, count)
        other = band(control, given[0], given[-1] + 1, source, count)
        slow = count / length
        loudness = np.maximum(smooth(np.abs(other), smoothing * rate * slow), 0)
        before = np.maximum(smooth(np.abs(own), 0.02 * rate * slow), 0) + floor
        changed = fft.fft(own * loudness / before**flatten, axis=0) * length / count / 2
        places = np.arange(count) - margin + first
        inside = (places >= 0) & (places < len(lines))
        out[places[inside]] += changed[inside]
    return _result(fft.irfft(out, length, axis=0), carrier)


def outline(size: np.ndarray, detail: int) -> np.ndarray:
    """The spectral envelope of each frame.

    The logarithm of the spectrum is itself treated as a wave over frequency,
    and only its ``detail`` slowest ripples are kept (a *cepstrum*). A larger
    ``detail`` follows the spectrum more closely.
    """
    log = np.log(np.maximum(size, 1e-4 * size.max() + QUIET))
    ripples = fft.irfft(log, axis=-1)
    keep = np.zeros(ripples.shape[-1])
    detail = min(detail, len(keep) // 2)
    keep[:detail] = 0.5 + 0.5 * np.cos(np.pi * np.arange(detail) / detail)
    keep[-detail + 1:] = keep[1:detail][::-1]
    return np.exp(fft.rfft(ripples * keep, axis=-1).real)


def evened(audio: Audio, amount: float = 1.0) -> Audio:
    """Even out the overall balance of low and high frequencies of a sound.

    ``amount`` from 0 to 1 is how far. The timing and the single tones stay.
    Two sounds that are both strongest in the bass become very dull when one
    is sent through the other, and this avoids it. The level stays the same.
    """
    _check_share("amount", amount)
    spectrum = fft.rfft(audio.data, axis=0)
    broad = outline(np.abs(spectrum).T, 30).T
    return _result(fft.irfft(spectrum / broad**amount, len(audio), axis=0), audio)


def transfer_envelope(
    carrier: Audio, modulator: Audio, detail: int = 60, flatten: float = 1.0,
    frame: float = 0.046,
) -> Audio:
    """Give the carrier the modulator's spectral envelope at every moment.

    ``flatten`` from 0 to 1 says how far the carrier's own envelope is removed
    first. The carrier keeps its single tones, its noise and its phases.
    ``frame`` is the length of a frame in seconds: longer frames separate tones
    better and blur attacks more.
    """
    same_shape(carrier, modulator)
    _check_share("flatten", flatten)
    if detail < 2:
        raise ValueError(f"detail must be at least 2, not {detail}")
    size, hop = frame_size(frame, carrier.sample_rate)
    heard = spectra(carrier.data, size, hop)
    given = outline(np.abs(spectra(modulator.data, size, hop)), detail)
    own = outline(np.abs(heard), detail)
    return _result(from_spectra(heard * given / own**flatten, len(carrier), size, hop), carrier)


def common_spectrum(
    carrier: Audio, modulator: Audio, balance: float = 0.5, contrast: float = 1.0,
    frame: float = 0.06,
) -> Audio:
    """Keep the frequencies that both sounds contain at the same moment.

    The strengths of the two short-time spectra are multiplied. ``balance`` is
    the modulator's part of the product: 0 gives the carrier alone. A
    ``contrast`` above 1 removes more of what only one of them has.
    The carrier gives the phases.
    """
    same_shape(carrier, modulator)
    _check_share("balance", balance)
    size, hop = frame_size(frame, carrier.sample_rate)
    heard = spectra(carrier.data, size, hop)
    own, other = np.abs(heard), np.abs(spectra(modulator.data, size, hop))
    own, other = own / (own.max() + QUIET), other / (other.max() + QUIET)
    strength = (own ** (1 - balance) * other**balance) ** contrast
    phase = heard / (np.abs(heard) + QUIET)
    return _result(from_spectra(strength * phase, len(carrier), size, hop), carrier)


def convolve_hits(
    loop: Audio, starts: Sequence[int], pieces: Sequence[Audio], decay: float = 0.4,
    flatten: float = 0.5,
) -> Audio:
    """Let each hit of a loop ring through its own piece of another recording.

    ``starts`` are the first samples of the hits, and hits take the pieces in
    turn. ``decay`` is the time in seconds in which a piece fades by 60
    decibels. Convolution multiplies two spectra, so low frequencies soon
    drown everything else. ``flatten`` from 0 to 1 says how far the overall
    outline of each piece's spectrum is evened out against that.
    """
    _check_share("flatten", flatten)
    order = np.unique(np.asarray(starts, dtype=int) % len(loop))
    if not len(order) or not pieces:
        raise ValueError("At least one hit and one piece are needed")
    out = np.zeros_like(loop.data)
    edge = max(1, round(0.002 * loop.sample_rate))
    ends = np.append(order[1:], order[0] + len(loop))
    for number, piece in enumerate(pieces):
        if piece.sample_rate != loop.sample_rate:
            raise ValueError("The pieces need the sample rate of the loop")
        # A loop that holds only the hits which this piece answers.
        part = np.zeros(len(loop))
        for start, end in list(zip(order, ends))[number :: len(pieces)]:
            shape = np.interp(np.arange(-edge, end - start), [-edge, 0, end - start - edge,
                                                              end - start], [0, 1, 1, 0])
            part[np.arange(start - edge, end) % len(loop)] += shape
        response = evened(piece.to_stereo(), flatten).data
        response *= 10 ** (-3 * np.arange(len(piece)) / (decay * loop.sample_rate))[:, None]
        response[-edge:] *= np.linspace(1, 0, min(edge, len(response)))[:, None]
        response /= np.sqrt(np.sum(response**2)) + QUIET
        out += convolve_loop(loop.data * part[:, None], response)
    return _result(out, loop)


def rebuild(
    target: Audio, material: Audio, rounds: int = 20, together: int = 8, run: int = 5,
    frame: float = 0.046,
) -> Audio:
    """Rebuild ``target`` by adding up moments of ``material``.

    Every frame of the result is a sum of frames of the material. Their
    amounts are found by *non-negative matrix factorization*: starting from
    random amounts, each round changes them so that the sum comes closer to
    the spectrum of the target. At most about ``together`` moments sound at
    once, and ``run`` frames in a row are preferred, so that the material stays
    recognisable. (Method: Driedger, Prätzlich and Müller, "Let it Bee", 2015.)

    ``material`` may have any length. Only the target has to be a loop.
    """
    if target.sample_rate != material.sample_rate:
        raise ValueError("Both sounds need the same sample rate")
    size, hop = frame_size(frame, target.sample_rate)
    goal = np.abs(spectra(target.to_mono().data, size, hop)[0]).T
    parts = spectra(material.to_stereo().data, size, hop)
    grey = np.abs(parts.mean(axis=0)).T
    loud = np.sqrt((grey**2).sum(axis=0))
    usable = loud > 1e-3 * loud.max()  # silent moments would be amplified
    grey, parts = grey[:, usable] / loud[usable], parts[:, usable] / loud[usable][:, None]
    amounts = np.random.default_rng(0).uniform(0.5, 1, (grey.shape[1], goal.shape[1]))
    amounts *= goal.sum() / grey.sum() / goal.shape[1]
    # Numbers with 32 bits are exact enough here and halve the time.
    goal, grey, amounts = (part.astype(np.float32) for part in (goal, grey, amounts))
    whole = grey.sum(axis=0)[:, None] + QUIET
    for step in range(rounds):
        weaken = 1 - (step + 1) / rounds
        if together < len(amounts):
            limit = -np.partition(-amounts, together, axis=0)[together]
            amounts = np.where(amounts >= limit, amounts, amounts * np.float32(weaken))
        if run > 1:  # favour moments that follow each other in both sounds
            line = np.zeros_like(amounts)
            for k in range(-(run // 2), run // 2 + 1):
                line += np.roll(amounts, (k, k), axis=(0, 1))
            amounts = np.float32((1 - weaken) / run) * line + np.float32(weaken) * amounts
        amounts *= grey.T @ (goal / (grey @ amounts + QUIET)) / whole
    result = np.stack([amounts.T @ channel for channel in parts])
    return _result(from_spectra(result, len(target), size, hop), target)
