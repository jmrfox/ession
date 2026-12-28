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

:func:`fill_missing` then adds what the heard sound cannot supply, such as the
bass of a bell or the sharp attack of a drone.

All take loops (:func:`ession.circular.as_loop`) and return a loop. The level
of the result is that of the carrier or of the sound that is heard. A
:class:`ession.circular.Memo` can be given as ``memo``, to reuse the analysis
of a sound when many versions are made.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy import fft

from ession.audio import Audio
from ession.circular import (
    QUIET, Memo, add_wrapped, filter_loop, frame_size, from_spectra, same_shape, smooth, spectra,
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
    flatten: float = 1.0, shift: int = 0, low: float = 60.0, high: float = 12000.0, memo: Memo | None = None,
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
    memo = memo or Memo(0)
    rate = carrier.sample_rate
    high = min(high, 0.45 * rate)
    # The loop is extended with its own continuation to a length for which the
    # Fourier transform is fast, and cut back at the end. The narrower the
    # lowest band is, the longer it rings, and the more continuation it needs.
    narrowest = low * ((high / low) ** (1 / (bands - 1)) - 1)
    side = round((0.2 + 4 * smoothing + 6 / narrowest) * rate)
    length = fft.next_fast_len(len(carrier) + 2 * side, real=True)
    places = np.arange(length) - side
    heard, control = (
        memo.get(
            lambda: fft.rfft(np.take(x.data, places, axis=0, mode="wrap").T.astype(np.float32), axis=1),
            "whole spectrum", x.data, length, side,
        ) for x in (carrier, modulator)
    )
    lines = heard.shape[1]
    # The place of each band's centre, and of its neighbours, in the spectrum.
    centres = low * (high / low) ** (np.arange(-1, bands + 1) / (bands - 1)) * length / rate
    first = np.maximum(np.ceil(centres[:-2]).astype(int), 0)
    last = np.minimum(np.ceil(centres[2:]).astype(int), lines)
    first[0], last[-1] = 0, lines
    out = np.zeros_like(heard)
    # Changing the loudness of a band widens it by about this many lines.
    margin = int(length / rate / (2 * min(max(smoothing, 0.002), 0.02))) + 1
    floor = 1e-3 * np.sqrt(np.mean(carrier.data**2)) + QUIET

    def band(spectrum: np.ndarray, number: int, count: int) -> np.ndarray:
        """One band as ``count`` complex numbers, whose sizes are the loudness.

        Only the lines of the band are transformed. The result has a low
        sample rate, which makes the method fast.
        """
        start, end = first[number], last[number]
        place = np.log(np.maximum(np.arange(start, end), 1e-3) / centres[number + 1])
        place = np.clip(place / np.log(high / low) * (bands - 1), -1, 1)
        if number == 0:
            place = np.maximum(place, 0)
        if number == bands - 1:
            place = np.minimum(place, 0)
        part = np.zeros((spectrum.shape[0], count), dtype=np.complex64)
        part[:, margin:margin + end - start] = (
            2 * spectrum[:, start:end] * np.cos(np.pi / 2 * place) ** 2)
        return fft.ifft(part, axis=1).T * np.float32(count / length)

    for number in range(bands):
        source = number - shift
        if not 0 <= source < bands or last[number] <= first[number]:
            continue
        widest = max(last[number] - first[number], last[source] - first[source])
        count = fft.next_fast_len(int(1.5 * widest) + 2 * margin)
        own, other = band(heard, number, count), band(control, source, count)
        slow = count / length
        loudness = np.maximum(smooth(np.abs(other), smoothing * rate * slow), 0)
        before = np.maximum(smooth(np.abs(own), 0.02 * rate * slow), 0) + floor
        changed = fft.fft((own * loudness / before**flatten).T, axis=1) * length / count / 2
        target = np.arange(count) - margin + first[number]
        inside = (target >= 0) & (target < lines)
        out[:, target[inside]] += changed[:, inside]
    return _result(fft.irfft(out, length, axis=1).T[side : side + len(carrier)], carrier)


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
    if amount == 0 or not audio.data.any():
        return Audio(audio.data, audio.sample_rate, 32)
    size, rate = fft.next_fast_len(len(audio), real=True), audio.sample_rate
    # The average strength of each frequency in both channels, as a broad outline.
    power = (np.abs(fft.rfft(audio.data.T, size, axis=1)) ** 2).sum(axis=0)
    points = np.arange(4097) / 4096 * rate / 2
    edges = np.minimum(np.round(np.arange(4097) / 4096 * (len(power) - 1)).astype(int), len(power) - 1)
    width = np.maximum(np.diff(np.r_[edges, len(power)]), 1)
    broad = outline(np.sqrt(np.add.reduceat(power, edges) / width)[None], 30)[0]
    data = filter_loop(audio.data, rate, lambda hz: np.interp(hz, points, broad) ** -amount, 0.05)
    return _result(data, audio)


def transfer_envelope(
    carrier: Audio, modulator: Audio, detail: int = 60, flatten: float = 1.0,
    frame: float = 0.046, memo: Memo | None = None,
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
    memo = memo or Memo(0)
    heard = memo.get(lambda: spectra(carrier.data, size, hop), "frames", carrier.data, size)
    own, given = (
        memo.get(
            lambda: outline(np.abs(memo.get(lambda: spectra(x, size, hop), "frames", x, size)), detail),
            "outline", x, size, detail,
        ) for x in (carrier.data, modulator.data)
    )
    return _result(from_spectra(heard * given / own**flatten, len(carrier), size, hop), carrier)


def common_spectrum(
    carrier: Audio, modulator: Audio, balance: float = 0.5, contrast: float = 1.0,
    frame: float = 0.06, memo: Memo | None = None,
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
    memo = memo or Memo(0)
    heard, control = (
        memo.get(lambda: spectra(x.data, size, hop), "frames", x.data, size)
        for x in (carrier, modulator)
    )
    own, other = np.abs(heard), np.abs(control)
    own, other = own / (own.max() + QUIET), other / (other.max() + QUIET)
    strength = (own ** (1 - balance) * other**balance) ** contrast
    phase = heard / (np.abs(heard) + QUIET)
    return _result(from_spectra(strength * phase, len(carrier), size, hop), carrier)


def convolve_hits(
    loop: Audio, starts: Sequence[int], pieces: Sequence[Audio], decay: float = 0.4,
    flatten: float = 0.5, shorten: Callable[[np.ndarray, int], np.ndarray] | None = None,
) -> Audio:
    """Let each hit of a loop ring through its own piece of another recording.

    ``starts`` are the first samples of the hits, and hits take the pieces in
    turn. ``decay`` is the time in seconds in which a piece fades by 60
    decibels. Convolution multiplies two spectra, so low frequencies soon
    drown everything else. ``flatten`` from 0 to 1 says how far the overall
    outline of each piece's spectrum is evened out against that. ``shorten``
    gets the sound of each hit and the sample at which the next hit starts, and
    can cut off what rings on.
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
        response = evened(piece.to_stereo(), flatten).data
        response *= 10 ** (-3 * np.arange(len(piece)) / (decay * loop.sample_rate))[:, None]
        response[-edge:] *= np.linspace(1, 0, min(edge, len(response)))[:, None]
        response /= np.sqrt(np.sum(response**2)) + QUIET
        for start, end in list(zip(order, ends))[number :: len(pieces)]:
            shape = np.interp(np.arange(-edge, end - start), [-edge, 0, end - start - edge,
                                                              end - start], [0, 1, 1, 0])
            hit = loop.data[np.arange(start - edge, end) % len(loop)] * shape[:, None]
            size = fft.next_fast_len(len(hit) + len(response) - 1, real=True)
            sound = fft.irfft(
                fft.rfft(hit.T, size, axis=1) * fft.rfft(response.T, size, axis=1), size, axis=1
            ).T[: len(hit) + len(response) - 1]
            if shorten:
                sound = shorten(sound, len(hit))
            add_wrapped(out, sound, start - edge)
    return _result(out, loop)


EARLY_ROUNDS, CANDIDATES = 4, 1500
"""After so many rounds, :func:`rebuild` goes on with only so many moments:
those that are used most. This halves the time, and the result comes equally
close to the target."""


def rebuild(
    target: Audio, material: Audio, rounds: int = 20, together: int = 8, run: int = 5,
    frame: float = 0.046, memo: Memo | None = None,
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
    memo = memo or Memo(0)

    def analyse() -> tuple[np.ndarray, np.ndarray]:
        parts = spectra(material.to_stereo().data, size, hop)
        grey = np.abs(parts.mean(axis=0)).T
        loud = np.sqrt((grey**2).sum(axis=0))
        usable = loud > 1e-3 * loud.max()  # silent moments would be amplified
        return grey[:, usable] / loud[usable], parts[:, usable] / loud[usable][:, None]

    goal = np.abs(spectra(target.to_mono().data, size, hop)[0]).T
    grey, parts = memo.get(analyse, "moments", material.data, size)
    if not grey.shape[1] or not goal.any():
        return Audio(np.zeros((len(target), 2)), target.sample_rate, 32)
    # Above about 1 kHz, neighbouring lines are added up. The ear hears them
    # together, and the search becomes several times faster.
    edges = _pooled(len(goal), target.sample_rate / size)
    goal, grey = (np.add.reduceat(part, edges, axis=0).astype(np.float32) for part in (goal, grey))
    amounts = np.random.default_rng(0).uniform(0.5, 1, (grey.shape[1], goal.shape[1]))
    amounts = (amounts * goal.sum() / grey.sum() / goal.shape[1]).astype(np.float32)
    whole = grey.sum(axis=0)[:, None] + np.float32(QUIET)
    chosen = np.arange(len(amounts))  # the moments that are still candidates
    for step in range(rounds):
        if step == EARLY_ROUNDS and len(chosen) > CANDIDATES:
            kept = np.sort(np.argsort(-amounts.sum(axis=1))[:CANDIDATES])
            chosen, amounts, grey, whole = chosen[kept], amounts[kept], grey[:, kept], whole[kept]
        weaken = np.float32(1 - (step + 1) / rounds)
        if together < len(amounts):
            limit = -np.partition(-amounts.T, together, axis=1)[:, together]
            amounts *= np.where(amounts >= limit, np.float32(1), weaken)
        if run > 1:  # favour moments that follow each other in both sounds
            line = np.zeros_like(amounts)
            for k in range(-(run // 2), run // 2 + 1):
                line += np.roll(amounts, (k, k), axis=(0, 1))
            amounts = (1 - weaken) / np.float32(run) * line + weaken * amounts
        amounts *= grey.T @ (goal / (grey @ amounts + np.float32(QUIET))) / whole
    result = np.stack([amounts.T @ channel[chosen] for channel in parts])
    return _result(from_spectra(result, len(target), size, hop), target)


def _pooled(count: int, line: float) -> np.ndarray:
    """The first line of each group: single lines at first, then 1/24 octaves."""
    edges, at = [], 0
    while at < count:
        edges.append(at)
        at += max(1, int(at * 0.029)) if at * line > 1000 else 1
    return np.array(edges)


def fill_missing(result: Audio, modulator: Audio, share: float = 1.0, bands: int = 24) -> Audio:
    """Add from the modulator only what the result lacks in comparison with it.

    A carrier can give only the frequencies that it has. A drone of a few
    tones, for example, has no bass and no sharp attacks, however it is
    shaped, and sounds filtered. Here the average strength of each band is
    compared between both sounds. Where the result is weaker, that band of the
    modulator is added until the gap is closed. ``share`` from 0 to 1 is how
    much of the missing part is added. At 0 nothing changes.
    """
    same_shape(result, modulator)
    _check_share("share", share)
    if share == 0 or not result.data.any() or not modulator.data.any():
        return result
    rate = result.sample_rate
    size = fft.next_fast_len(len(result), real=True)
    top = min(16000.0, 0.45 * rate)
    curves = band_curves(fft.rfftfreq(size, 1 / rate), bands, 40.0, top)
    own, wanted = (
        curves @ (np.abs(fft.rfft(x.data.T, size, axis=1)) ** 2).sum(axis=0) for x in (result, modulator)
    )
    used = wanted > 1e-7 * wanted.max()
    # Both are first set to the same level in the band in the middle of the order.
    level = np.median(own[used] / wanted[used])
    level = max(level, 1e-3 * own.sum() / wanted.sum())
    gap = np.where(used, np.maximum(level * wanted - own, 0) / np.maximum(wanted, 1e-30), 0)
    added = filter_loop(
        modulator.data, rate, lambda hz: np.sqrt(gap) @ band_curves(hz, bands, 40.0, top), 0.2)
    return Audio(result.data + share * added, result.sample_rate, 32)
