"""Make an instrument from a recording that rings, and play it.

A recording of metal, an alarm or a string contains **tones**: single
frequencies that go on for a while. :func:`judge` measures how clearly a
recording rings and what it is good for. :class:`Instrument` measures the tones
at several places of the recording (:mod:`ession.resonance`) and plays them
in four ways:

- :meth:`Instrument.drums`: a pattern on several of its sounds,
- :meth:`Instrument.bass`: a line of low notes,
- :meth:`Instrument.chords`: slow chords that fade into each other,
- :meth:`Instrument.driven`: another recording strikes it.

A :class:`Rhythm` says when the notes start. It comes from the hits of a loop
that leads, or from the pattern generators. What strikes the instrument is
always recorded: a hit of the loop that leads, or the start of a sound of the
instrument itself.

:class:`Tone` holds the settings of the sound. All results are stereo loops
without a click at the seam, and the same seed gives the same result.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy import fft
from scipy.ndimage import median_filter, uniform_filter1d

from ession.audio import Audio
from ession.circular import add_wrapped, as_loop, convolve_loop, smooth
from ession.generators.euclidean import bjorklund
from ession.imprint import evened
from ession.looplab.analysis import analyze, resample, without_rumble
from ession.looplab.mixing import loudness
from ession.looplab.patterns import STEPS, plan_pattern
from ession.resonance import Modes, find_modes

LOW, MIDDLE, HIGH = 0, 1, 2
"""The three sounds of a drum pattern."""

CLEAR = 0.5
"""A recording is suitable if at least this share of its energy lies in clear tones."""

USES = ("drums", "bass", "chords", "driven")
LEVEL, PEAK = -16.0, 0.87
"""The loudness of a result in LUFS, and the highest point of the wave that is allowed."""
PIERCING = 0.04
"""The largest share of the energy that a narrow range above 1500 hertz may have."""
DEEP = 0.6
"""The share of the energy that a bass line has below 200 hertz."""
RISE = 0.001
"""Seconds in which a strike that was cut out of a recording fades in, so that it does not start with a jump."""


# ── Settings ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class Tone:
    """How an instrument sounds. All values except ``decay`` go from 0 to 1."""

    brightness: float = 0.7
    """How strong the sound is above 4000 hertz, from 42 to 6 decibels below the
    whole. High tones also ring longer than they did in the recording."""
    roughness: float = 0.6
    """How far the peaks of the wave are flattened, which adds overtones. 0 adds none."""
    attack: float = 0.5
    """How much of the recorded hit is heard at the start of a note. For chords: how suddenly they start."""
    decay: float = 0.5
    """The longest time in seconds in which a tone fades by 60 decibels."""
    width: float = 0.5
    """How far neighbouring tones are spread to the left and right."""

    def __post_init__(self) -> None:
        for name in ("brightness", "roughness", "attack", "width"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be from 0 to 1, not {getattr(self, name)}")
        if not 0.02 <= self.decay <= 20:
            raise ValueError(f"decay must be from 0.02 to 20 seconds, not {self.decay}")


DEFAULTS = {
    "drums": Tone(decay=0.35),
    "bass": Tone(brightness=0.6, roughness=0.75, decay=0.9, width=0.25),
    "chords": Tone(brightness=0.6, roughness=0.4, attack=0.2, decay=6.0, width=0.6),
    "driven": Tone(),
}
"""The settings that each way of playing uses if none are given."""


# ── Judging a recording ──────────────────────────────────────────


@dataclass(frozen=True)
class Judgement:
    """How well a recording serves as an instrument."""

    clarity: float
    """The share of the energy that lies in clear tones, at the best places. High tones count more."""
    tones: float
    """How many tones share the energy. One tone alone gives 1."""
    fading: float
    """Seconds in which the tones fade by 60 decibels, at most 12."""
    uses: dict[str, float]
    """For each of :data:`USES`, how well the recording fits, from 0 to 1. All are 0 if it does not ring."""
    places: tuple[float, ...]
    """Where it rings most clearly, in seconds. The best place is first."""
    hits: tuple[float, ...] = ()
    """Where a loud sound starts most suddenly, in seconds. These starts strike the instrument."""

    @property
    def suitable(self) -> bool:
        return self.clarity >= CLEAR


def _tones(part: np.ndarray, rate: int) -> tuple[float, float, float]:
    """The share of clear tones, their number and their fading time, in a short part."""

    def spectrum(x):
        hz = fft.rfftfreq(len(part), 1 / rate)
        used = (hz > 60) & (hz < min(12000, 0.45 * rate))
        # Multiplied by the frequency, every octave of an even noise would count alike.
        return (np.abs(fft.rfft(x * np.hanning(len(x)), len(part))) ** 2 * hz)[used]

    power = spectrum(part)
    if power.sum() <= 0:
        return 0.0, 0.0, 0.0
    around = median_filter(power, 2 * round(60 * len(part) / rate) + 1)
    clear = power > 12 * around
    if not clear.any():
        return 0.0, 0.0, 0.0
    share = float(power[clear].sum() / power.sum())
    # Lines above the noise that lie closer together than 30 hertz count as one tone.
    lines = np.flatnonzero(clear)
    first = np.flatnonzero(np.diff(lines, prepend=-len(power)) * rate / len(part) > 30)
    each = np.add.reduceat(power[lines], first)
    each = each / each.sum()
    number = float(np.exp(-np.sum(each * np.log(each + 1e-30))))
    half = len(part) // 2
    early, late = (spectrum(x) for x in (part[:half], part[half : 2 * half]))
    fell = 10 * np.log10(early[clear].sum() / max(late[clear].sum(), 1e-30))
    fading = min(12.0, 60 * half / rate / fell) if fell > 0 else 12.0
    # A tone that glides, or is there for a moment only, has different lines in both halves.
    stays = np.minimum(early / (early.sum() + 1e-30), late / (late.sum() + 1e-30)).sum()
    share *= min(1.0, 2 * float(stays))
    return share, number, float(fading)


def judge(audio: Audio, most: int = 24) -> Judgement:
    """Measure whether a recording rings clearly, and what it is good for.

    Up to ``most`` places with strong hits are examined, half as many loud
    places spread over the recording, and 0.7 seconds after each. A
    tone counts as clear if its line in the spectrum has at least 12 times the
    middle power of the lines around it. In noise this almost never happens.
    It also has to stay at its frequency.
    """
    audio, rate = without_rumble(audio.to_mono()), audio.sample_rate
    mono = audio.data[:, 0]
    block, size = round(0.02 * rate), round(0.7 * rate)
    nothing = Judgement(0.0, 0.0, 0.0, dict.fromkeys(USES, 0.0), ())
    if len(mono) < 0.25 * rate or not np.isfinite(mono).all() or np.abs(mono).max() < 1e-5:
        return nothing
    level = 10 * np.log10((mono[: len(mono) // block * block].reshape(-1, block) ** 2).mean(axis=1) + 1e-12)
    rise = np.maximum(level - np.r_[level[:1] - 20, level[:-1]], 0).clip(max=20)
    chosen: list[int] = []
    # The places with the strongest hits come first. Half as many more are the loudest of
    # equal stretches, or many hits of noise would hide a bell that is struck between them.
    strongest = np.argsort(-(level + rise), kind="stable")
    stretches = [part[np.argmax(level[part])] for part in np.array_split(np.arange(len(level)), most // 2) if len(part)]
    for order, wanted in ((strongest, most), (stretches, most + most // 2)):
        for i in order:
            if len(chosen) == wanted:
                break
            enough = len(mono) - i * block >= 0.25 * rate
            if enough and level[i] > level.max() - 25 and all(abs(i - j) >= 20 for j in chosen):
                chosen.append(int(i))
    sudden = sorted(chosen, key=lambda i: (-rise[i], -level[i]))[:4]
    hits = tuple(round(i * block / rate, 3) for i in sudden)
    found = []
    for i in chosen:
        start = i * block + round(0.03 * rate)  # after the noise of the hit itself
        part = mono[start : start + size]
        if len(part) >= 0.2 * rate:
            found.append((*_tones(part, rate), start / rate))
    if not found:
        return nothing
    found.sort(key=lambda f: -f[0])
    best = found[:4]
    clarity, tones, fading = (float(np.median([f[k] for f in best])) for k in range(3))
    places = tuple(round(f[3], 3) for f in best if f[0] >= max(CLEAR, 0.8 * best[0][0]))
    uses = dict.fromkeys(USES, 0.0)
    if clarity >= CLEAR:
        rings = 0.4 + 0.6 * (clarity - CLEAR) / (1 - CLEAR)
        many = float(np.clip((tones - 1) / 7, 0, 1))  # 8 tones or more sound metallic
        long = float(np.clip(fading / 2, 0, 1))
        uses = {
            "drums": rings * (0.4 + 0.6 * many),
            "bass": rings * (1 - 0.5 * many),
            "chords": rings * (0.2 + 0.8 * long) * (1 - 0.3 * many),
            "driven": rings * (0.6 + 0.4 * many),
        }
    return Judgement(round(clarity, 3), round(tones, 2), round(fading, 2),
                     {name: round(value, 3) for name, value in uses.items()}, places, hits)


def _onset(data: np.ndarray, rate: int, first: int, last: int) -> int:
    """The sample between ``first`` and ``last`` at which a sound starts most suddenly, to about a millisecond."""
    step = max(1, round(0.0005 * rate))
    # The difference of neighbouring samples shows the attack of a hit better than a deep hum.
    change = np.diff(data[first : last + 8 * step], axis=0, prepend=data[first : first + 1])
    count = len(change) // step
    if count < 9:
        return first
    level = np.sqrt((change[: count * step] ** 2).reshape(count, -1).mean(axis=1))
    level = np.log(level + 0.03 * level.max() + 1e-12)
    # Four steps (2 milliseconds) after each moment are compared with the four before it.
    sums = np.cumsum(np.r_[np.full(4, level[0]), level])
    sums = np.r_[0, sums]
    rise = (sums[8:] - 2 * sums[4:-4] + sums[:-8])[: max(1, (last - first) // step + 1)]
    return first + int(np.argmax(rise)) * step


# ── Rhythm ───────────────────────────────────────────────────────


def _strongest(levels: np.ndarray, count: int, near: float) -> np.ndarray:
    """The places of the ``count`` highest levels, in order.

    Levels up to ``near`` times higher or lower than the lowest one that is kept
    count as nearly equal. They are divided into groups of neighbours, and the highest of each group is kept.
    """
    limit = np.sort(levels)[-count]
    sure = np.flatnonzero(levels > near * limit)
    equal = np.flatnonzero((levels <= near * limit) & (levels >= limit / near))
    wanted = count - len(sure)
    # The larger groups are spread over the loop as well, and do not all come first.
    groups = np.split(equal, np.arange(1, wanted) * len(equal) // wanted)
    return np.sort(np.r_[sure, [group[np.argmax(levels[group])] for group in groups]]).astype(int)


@dataclass(frozen=True)
class Rhythm:
    """When the notes of a loop start, and how strong they are."""

    starts: np.ndarray
    """First samples of the notes, in order."""
    levels: np.ndarray
    """Strength of each note, up to 1."""
    sounds: np.ndarray
    """:data:`LOW`, :data:`MIDDLE` or :data:`HIGH` for each note."""
    length: int
    """Samples in the whole loop."""
    rate: int
    leader: Audio | None = None
    """The loop that the rhythm was taken from. Its hits then strike the instrument."""
    bar: int = 0
    """Samples in a bar of a pattern. 0 if the rhythm comes from a loop."""

    @classmethod
    def from_loop(cls, loop: Audio) -> Rhythm:
        """The hits of a loop that leads. Their times and their order stay as they are.

        The analysis finds a hit up to 0.05 seconds early. The exact start is
        then searched after it, so that the notes start together with the hits.
        """
        rate, length = loop.sample_rate, len(loop)
        side = min(length, round(0.5 * rate))
        # The loop continues on both sides, so that a hit at the seam is found too.
        longer = np.take(loop.data, np.arange(-side, length + side), axis=0, mode="wrap")
        found: list[tuple[int, float, int]] = []
        if np.abs(longer).max(initial=0) > 1e-5:
            heard = analyze(Audio(longer, rate, 32))
            # A low sample rate is raised for the analysis, so the times are converted back.
            early = [round(hit.start * rate / heard.sample_rate) for hit in heard.hits]
            for hit, first, after in zip(heard.hits, early, [*early[1:], len(longer)]):
                last = min(first + round(0.05 * rate), after - round(0.01 * rate), len(longer) - 1)
                start = _onset(longer, rate, max(0, first - round(0.005 * rate)), max(first, last)) - side
                # A hit at the seam is found on both sides of it, and must be counted once.
                again = found and start - found[0][0] > length - 0.005 * rate
                if 0 <= start < length and not again:
                    found.append((start, hit.peak, ("low", "mid", "high").index(hit.band)))
        if not found:
            raise ValueError("Too few clear hits were found in the loop, so it cannot lead")
        starts, peaks, sounds = map(np.array, zip(*found))
        return cls(starts, np.maximum(peaks / peaks.max(), 0.1), sounds, length, rate, loop.to_stereo())

    @classmethod
    def from_pattern(
        cls, step: int, bars: int, rate: int, seed: int = 0, style: str = "breakbeat",
        density: float = 0.5, pulses: int = 5,
    ) -> Rhythm:
        """A rhythm from the pattern generators, with ``step`` samples in a sixteenth note.

        ``style`` is ``breakbeat`` or ``techno``, for which ``density`` sets how
        many notes there are, or ``euclid``: ``pulses`` notes spread evenly over each bar.
        """
        if step < 1 or bars < 1:
            raise ValueError("step and bars must be at least 1")
        rng = np.random.default_rng([seed, 1])
        if style == "euclid":
            bar = np.roll(bjorklund(pulses, STEPS), -int(rng.choice(np.flatnonzero(bjorklund(pulses, STEPS)))))
            notes = [(s * step, 1.0 if s % STEPS == 0 else 0.8, LOW)
                     for s in range(bars * STEPS) if bar[s % STEPS]]
        else:
            sound = {"kick": LOW, "snare": MIDDLE, "ghost": MIDDLE, "perc": MIDDLE, "hat": HIGH, "open": HIGH}
            events = plan_pattern(style, bars, density, 0.3, rng).events
            loudest: dict[tuple[int, int], float] = {}
            for e in events:  # two roles can ask for the same sound at the same time
                key = round((e.step + e.offset) * step), sound[e.role]
                loudest[key] = max(loudest.get(key, 0.0), e.velocity)
            notes = [(start, level, kind) for (start, kind), level in loudest.items()]
        starts, levels, sounds = map(np.array, zip(*sorted(notes)))
        return cls(starts, levels.astype(float), sounds, bars * STEPS * step, rate, bar=STEPS * step)

    def thinned(self, share: float) -> Rhythm:
        """Only about ``share`` of the notes, at their old times: the strongest ones.

        Notes of nearly equal strength are thinned evenly over the whole loop.
        In a pattern, the same places are kept in every bar.
        """
        if not 0 < share <= 1:
            raise ValueError(f"share must be above 0 and at most 1, not {share}")
        count = max(1, round(share * len(self.starts)))
        if not self.bar:
            kept = _strongest(self.levels, count, 2.0)  # hits of a recording are never exactly equal
        else:
            # A place is a sixteenth note of the bar and one of the three sounds.
            step = np.round(self.starts * STEPS / self.bar).astype(int) % STEPS
            _, place = np.unique(3 * step + self.sounds, return_inverse=True)
            levels = np.bincount(place, self.levels)  # a place that is used in few bars is weak
            for most in range(1, len(levels) + 1):
                kept = np.flatnonzero(np.isin(place, _strongest(levels, most, 1.4)))
                if len(kept) >= count - self.length / self.bar / 2:
                    break
        return replace(self, starts=self.starts[kept], levels=self.levels[kept], sounds=self.sounds[kept])

    def single(self) -> Rhythm:
        """Only the strongest of notes that start within 0.03 seconds of each other, for a line of single notes."""
        kept: list[int] = []
        for i in np.argsort(-self.levels, kind="stable"):
            away = np.abs(self.starts[kept] - self.starts[i])
            if np.all(np.minimum(away, self.length - away) >= 0.03 * self.rate):
                kept.append(int(i))
        kept.sort()
        return replace(self, starts=self.starts[kept], levels=self.levels[kept], sounds=self.sounds[kept])

    def lengths(self, apart: bool = False) -> np.ndarray:
        """Samples from each note to the next one. ``apart`` looks at each of the three sounds alone."""
        out = np.zeros(len(self.starts), dtype=int)
        for sound in np.unique(self.sounds) if apart else [None]:
            own = np.flatnonzero(self.sounds == sound) if apart else np.arange(len(self.starts))
            out[own] = np.diff(np.r_[self.starts[own], self.starts[own[0]] + self.length])
        return out


# ── Changing the sound ───────────────────────────────────────────


def _rms(data: np.ndarray) -> float:
    return float(np.sqrt(np.mean(data**2))) + 1e-12


def saturated(data: np.ndarray, rate: int, decibels: float, lean: float = 0.0) -> np.ndarray:
    """Flatten the peaks of a loop, after raising its level by ``decibels``.

    This adds overtones and mixes the tones into new ones. ``lean`` first
    raises high frequencies by so many decibels per octave above 200 hertz, so
    that they are not covered by the bass. The curve works at 4 times the
    sample rate, because new frequencies above half the sample rate would
    otherwise come back as wrong tones. The typical level stays the same.
    """
    level = _rms(data)
    if level < 1e-9:
        return data
    # The transform covers exactly the loop, so that the end leads into the start in every step.
    # Numbers with 32 bits are exact enough here and take half the time.
    length = len(data)
    hz = fft.rfftfreq(length, 1 / rate).astype(np.float32)
    spectrum = fft.rfft(data.T.astype(np.float32), axis=1) * (np.maximum(hz, 200) / 200) ** (lean / 6.02)
    raised = fft.irfft(spectrum, 4 * length, axis=1) * 4
    raised *= np.float32(0.3 * 10 ** (decibels / 20) / _rms(raised))
    # The small shift treats both halves of the wave differently, which also gives even overtones.
    bent = fft.rfft(np.tanh(raised + np.float32(0.2)), axis=1)[:, : len(hz)] / 4
    bent[:, hz < 25] = 0
    if length % 2 == 0:
        bent[:, -1] = 0
    out = fft.irfft(bent, length, axis=1).T.astype(float)
    return out * level / _rms(out)


def _goal(brightness: float) -> float:
    """The wanted share of the energy above 4000 hertz."""
    return 10 ** (-(42 - 36 * brightness) / 10)


def _shaped(modes: Modes, tone: Tone) -> Modes:
    """Tones with the wanted brightness and length.

    How much stronger the high tones become is not fixed. It is searched for
    each recording, so that a dull and a bright one reach a similar result.
    """
    size, hz = np.abs(modes.amplitudes), modes.frequencies
    # In recorded metal high tones fade first. Here they are given more time.
    decays = modes.decays * np.maximum(hz / modes.root, 0.5) ** (0.8 * tone.brightness)
    decays = np.clip(decays, 0.02, tone.decay)
    even = size * (size / size.max()) ** -0.5
    high = hz > 4000

    def leaning(tilt: float) -> np.ndarray:
        return even * (hz / 1000) ** (tilt / 6.02)

    low, top = -9.0, 9.0
    if high.any():
        for _ in range(12):
            tilt = (low + top) / 2
            energy = leaning(tilt) ** 2 * decays
            low, top = (low, tilt) if energy[high].sum() > _goal(tone.brightness) * energy.sum() else (tilt, top)
    else:
        top = 12 * tone.brightness - 3
    return Modes(hz, decays, modes.amplitudes / size * leaning(top))


def _power(spectrum: np.ndarray) -> np.ndarray:
    """The energy at each frequency, in both channels together."""
    return (np.abs(spectrum) ** 2).sum(axis=0) + 1e-30


def _brighter(power: np.ndarray, hz: np.ndarray, brightness: float) -> np.ndarray:
    """The gain that brings everything above about 4000 hertz to the wanted share, at most 12 decibels."""
    share, goal = power[hz > 4000].sum() / power.sum(), _goal(brightness)
    if not 0 < share < 1:
        return np.ones(len(hz))
    gain = np.clip(np.sqrt(goal / (1 - goal) * (1 - share) / share), 0.01, 4)
    return gain ** (1 / (1 + (3500 / np.maximum(hz, 1)) ** 6))


def _less_piercing(power: np.ndarray, hz: np.ndarray) -> np.ndarray:
    """The gain that lowers single high tones, by at most 26 decibels.

    Above 1500 hertz, no twelfth of an octave keeps more than :data:`PIERCING`
    of the energy. A long tone there soon becomes painful.
    """
    used = np.flatnonzero(hz > 1500)
    if not len(used):
        return np.ones(len(hz))
    band = (12 * np.log2(hz[used] / 1500)).astype(int)
    energy, gain = np.bincount(band, power[used]), np.ones(band[-1] + 1)
    rest = power.sum() - energy.sum()
    for _ in range(20):  # each step lowers the whole energy a little, and with it the limit
        now = energy * gain**2
        gain = np.maximum(gain * np.minimum(1, np.sqrt(PIERCING * (rest + now.sum()) / np.maximum(now, 1e-30))), 0.05)
    # A tone at the edge of a band also reaches into the next one.
    gain = np.minimum(gain, np.minimum(np.r_[gain[1:], 1], np.r_[1, gain[:-1]]))
    centres = 1500 * 2 ** ((np.arange(-1, len(gain) + 1) + 0.5) / 12)
    return np.interp(hz, centres, np.r_[1, gain, 1])


def _deeper(spectrum: np.ndarray, clean: np.ndarray, hz: np.ndarray) -> np.ndarray:
    """The spectrum with as much of the low notes in ``clean`` that :data:`DEEP` of the energy is below 200 hertz.

    The distortion of a bass moves much of its energy into the overtones, so
    the notes themselves are added again, as they were before it.
    """
    # Equal on both sides, because one low note would otherwise pull the whole bass to its side.
    clean = np.broadcast_to(clean.mean(axis=0), clean.shape) / (1 + (hz / 185) ** 12)
    clean = clean * np.sqrt(_power(spectrum).sum() / _power(clean).sum())
    if _power(spectrum)[hz < 200].sum() >= DEEP * _power(spectrum).sum():
        return spectrum
    # Both parts can partly cancel each other, so the amount is searched with the real sum.
    low, high = 0.0, 8.0
    for _ in range(8):
        amount = (low + high) / 2
        power = _power(spectrum + amount * clean)
        low, high = (low, amount) if power[hz < 200].sum() >= DEEP * power.sum() else (amount, high)
    return spectrum + high * clean


def _less_bass(data: np.ndarray, rate: int) -> np.ndarray:
    """Lower everything below about 160 hertz, by at most 18 decibels, until it has a quarter of the energy."""
    spectrum, hz = fft.rfft(data.T, axis=1), fft.rfftfreq(len(data), 1 / rate)
    power = _power(spectrum)
    share = power[hz < 160].sum() / power.sum()
    if share <= 0.25:
        return data
    gain = max(0.125, np.sqrt((1 - share) / (3 * share)))
    return fft.irfft(spectrum * gain ** (1 / (1 + (hz / 180) ** 6)), len(data), axis=1).T


def _finished(spectrum: np.ndarray, hz: np.ndarray, length: int, rate: int) -> np.ndarray:
    """The loop, without what is too low to be heard, and at the common loudness."""
    spectrum = spectrum / np.sqrt(1 + (30 / np.maximum(hz, 1e-3)) ** 8)
    if length % 2 == 0:
        spectrum[:, -1] = spectrum[:, -1].real
    # The wave can be higher between two samples than at them, so it is calculated at twice the rate.
    fine = 2 * fft.irfft(spectrum, 2 * length, axis=1).T
    data, peak = fine[::2].copy(), np.abs(fine).max()
    level = loudness(data, rate)
    if peak < 1e-9 or not np.isfinite(level):
        return np.zeros_like(data)
    return data * min(10 ** ((LEVEL - level) / 20), PEAK / peak)


# ── The instrument ───────────────────────────────────────────────


@dataclass(frozen=True)
class Voice:
    """One sound of an instrument: its tones, and the start of the recorded sound."""

    modes: Modes
    strike: np.ndarray


@dataclass(frozen=True)
class _Note:
    start: int
    length: int
    response: np.ndarray
    strike: np.ndarray
    gain: float


def _soft_edges(sound: np.ndarray, rate: int, rise: float = RISE, fall: float = 0.01) -> np.ndarray:
    """The sound without a jump at its first and its last sample. The times are in seconds."""
    first, last = (min(len(sound), max(2, round(t * rate))) for t in (rise, fall))
    out = sound.copy()
    out[:first] *= np.sin(np.linspace(0, np.pi / 2, first))[:, None] ** 2
    out[-last:] *= np.cos(np.linspace(0, np.pi / 2, last))[:, None] ** 2
    return out


def _play(notes: Sequence[_Note], length: int, fade: int) -> np.ndarray:
    """Add notes to a loop. Each one first gets the same typical level, and then its ``gain``."""
    out, spectra = np.zeros((length, 2)), {}
    for note in notes:
        total = note.length + fade
        key = id(note.response)
        if key not in spectra:  # many notes share a response, so it is transformed only once
            own = [n for n in notes if n.response is note.response]
            response = note.response[: max(n.length for n in own) + fade]
            size = fft.next_fast_len(max(len(n.strike) for n in own) + len(response), real=True)
            spectra[key] = fft.rfft(response.T, size, axis=1), size, len(response)
        spectrum, size, count = spectra[key]
        strike = note.strike[:total]
        sound = fft.irfft(fft.rfft(strike.T, size, axis=1) * spectrum, size, axis=1).T
        sound = sound[: min(total, len(strike) + count)].copy()
        ramp = min(fade, len(sound))
        sound[-ramp:] *= np.cos(np.linspace(0, np.pi / 2, ramp))[:, None] ** 2
        add_wrapped(out, sound * note.gain / _rms(sound[: max(1, note.length)]), note.start)
    return out


def _octaves(frequency: float, low: float) -> float:
    """The frequency moved by whole octaves, to between ``low`` and twice ``low``."""
    return frequency * 2.0 ** -np.floor(np.log2(frequency / low))


SCALE = (0, 0, 0, 0, 12, 1, 3, 5, 7, 10)
"""Notes of a bass line in semitones above the instrument's own note, which is the likeliest."""
MOVES = ((0, 0, 0, 1), (0, 0, -4, 1), (0, 0, 3, -2), (0, -2, 0, 3))
"""How far a bass line or a chord moves in four parts of a loop, in semitones."""
CHORDS = ((0, 7, 12), (0, 7, 15), (0, 5, 12), (0, 7, 13), (0, 12))


class Instrument:
    """A recording that can be played. ``rate`` is the sample rate of all results."""

    def __init__(self, voices: Sequence[Voice], recording: Audio, judgement: Judgement, rate: int) -> None:
        self.voices, self.recording, self.judgement, self.rate = list(voices), recording, judgement, rate

    @classmethod
    def from_recording(
        cls, audio: Audio, rate: int = Audio.DEFAULT_SAMPLE_RATE, judgement: Judgement | None = None,
        voices: int = 3,
    ) -> Instrument:
        """Measure the tones at up to ``voices`` places where the recording rings clearly.

        Raises ``ValueError`` if it does not ring. ``judgement`` is the result
        of :func:`judge` for the same recording, if it is known already.
        """
        judgement = judgement or judge(audio)
        if not judgement.suitable or not judgement.places:
            raise ValueError(
                f"The recording does not ring clearly enough: {judgement.clarity:.0%} of its energy lies "
                f"in clear tones, and {CLEAR:.0%} are needed")

        def part(start: float, seconds: float) -> Audio:
            # A little more is read on both sides, so that the filters do not disturb the edges.
            first = max(0, round((start - 0.2) * audio.sample_rate))
            piece = Audio(audio.data[first : round((start + seconds + 0.2) * audio.sample_rate)],
                          audio.sample_rate, 32).to_stereo()
            piece = without_rumble(piece)
            if piece.sample_rate != rate:
                piece = resample(piece, rate)
            return piece.trim(start - first / audio.sample_rate, start - first / audio.sample_rate + seconds)

        made = []
        for number, place in enumerate(judgement.places[:voices]):
            strike = part(judgement.hits[number % len(judgement.hits)], 0.15)
            # The hit is known to 0.02 seconds. A note has to start exactly with it.
            first = _onset(strike.data, rate, 0, round(0.025 * rate))
            # Without soft edges, evening out would turn the jump from the end to the start into a loud click.
            strike = Audio(_soft_edges(strike.data[first : first + round(0.12 * rate)], rate), rate, 32)
            made.append(Voice(find_modes(part(place, 1.5), 0.0, 1.5, 120, high=15000.0),
                              evened(strike, 0.8).data))
        return cls(made, audio, judgement, rate)

    # Striking

    def _strikes(self, rhythm: Rhythm, lengths: np.ndarray, voices: Sequence[Voice], drive: float
                 ) -> list[np.ndarray]:
        """What strikes each note: the hit of the loop that leads, or the voice's own start."""
        if rhythm.leader is not None:
            leader = evened(rhythm.leader, 0.8).data
            leader = saturated(leader, self.rate, drive) if drive else leader
        out = []
        for number, (start, length) in enumerate(zip(rhythm.starts, lengths)):
            count = int(min(length, round(0.12 * self.rate)))
            if rhythm.leader is not None:
                part = leader[np.arange(start, start + count) % rhythm.length]
            else:
                part = voices[number].strike[:count]
            out.append(part * np.linspace(1, 0, len(part))[:, None] ** 2)
        return out

    def _attacks(self, rhythm: Rhythm, strikes: Sequence[np.ndarray]) -> np.ndarray:
        """The first 45 milliseconds of every strike, without the ringing of the instrument."""
        out, rise = np.zeros((rhythm.length, 2)), max(2, round(0.001 * self.rate))
        for start, level, strike in zip(rhythm.starts, rhythm.levels, strikes):
            part = strike[: round(0.045 * self.rate)].copy()
            part *= np.cos(np.linspace(0, np.pi / 2, len(part)))[:, None] ** 2
            part[:rise] *= np.linspace(0, 1, len(part[:rise]))[:, None]
            add_wrapped(out, part * level / _rms(part), int(start))
        # The highest peaks are rounded, or a few of them would decide the level of the whole loop.
        limit = 2.5 * float(np.median(rhythm.levels))
        return np.tanh(out / limit) * limit

    def _finish(self, ringing: np.ndarray, attacks: np.ndarray | None, tone: Tone, deep: bool = False) -> Audio:
        """Roughness, brightness, the recorded attack and the level, in this order. ``deep`` is for a bass."""
        length, hz = len(ringing), fft.rfftfreq(len(ringing), 1 / self.rate)
        clean = fft.rfft(ringing.T, axis=1) if deep else None
        if tone.roughness:
            ringing = saturated(ringing, self.rate, 24 * tone.roughness, 3.0)
        # All filters are gains on one spectrum of the whole loop, so none of them disturbs the seam.
        spectrum = fft.rfft(ringing.T, axis=1)
        for _ in range(2 if tone.roughness else 0):  # low notes of a few tones need more than one step to become bright
            power = _power(spectrum)
            if power[hz > 4000].sum() > 0.1 * _goal(tone.brightness) * power.sum():
                break
            ringing = saturated(ringing, self.rate, 24 * tone.roughness, 9.0)
            spectrum = fft.rfft(ringing.T, axis=1)
        spectrum *= _brighter(_power(spectrum), hz, tone.brightness)
        spectrum *= _less_piercing(_power(spectrum), hz)
        sides = np.sqrt((np.abs(spectrum) ** 2).sum(axis=1, keepdims=True)) + 1e-30
        spectrum *= np.sqrt((sides**2).mean()) / sides  # both sides equally loud
        if attacks is not None and tone.attack:
            # The typical level follows from the spectrum. Its first line is the only one without a mirror image.
            spectrum *= length / np.sqrt(_power(spectrum)[1:].sum())
            # Few notes have a low average level. Without the limit their attacks would become far too loud.
            spectrum += tone.attack * min(1 / _rms(attacks), 4.0) * fft.rfft(attacks.T, axis=1)
        if deep:
            spectrum = _deeper(spectrum, clean, hz)
        return Audio(_finished(spectrum, hz, length, self.rate), self.rate, 32)

    def _check(self, rhythm: Rhythm) -> None:
        if rhythm.rate != self.rate:
            raise ValueError(f"The rhythm has {rhythm.rate} samples per second, the instrument {self.rate}")

    # Playing

    def drums(self, rhythm: Rhythm, tone: Tone | None = None, seed: int = 0) -> Audio:
        """A drum-like pattern on a low, a middle and a high sound of the instrument.

        Each sound is moved by whole octaves into its range, and then by up to
        5 semitones, which ``seed`` decides. The high one contains only tones
        above 1500 hertz and fades twice as fast.
        """
        self._check(rhythm)
        tone, rng = tone or DEFAULTS["drums"], np.random.default_rng([seed, 2])
        order = rng.permutation(len(self.voices))
        voices = [self.voices[order[k % len(order)]] for k in range(3)]
        responses = []
        for sound, (voice, bottom) in enumerate(zip(voices, (55.0, 220.0, 880.0))):
            moved = 2 ** (int(rng.integers(-5, 6)) / 12)
            modes = voice.modes.tuned(_octaves(voice.modes.root, bottom) * moved)
            own = tone
            if sound == LOW:
                own = replace(tone, brightness=0.6 * tone.brightness)
            if sound == HIGH and np.sum(modes.frequencies > 1500) >= 3:
                kept = modes.frequencies > 1500
                modes = Modes(modes.frequencies[kept], modes.decays[kept], modes.amplitudes[kept])
                own = replace(tone, decay=max(0.02, tone.decay / 2))
            responses.append(_shaped(modes, own).response(self.rate, width=tone.width))
        lengths = rhythm.lengths(apart=True)
        strikes = self._strikes(rhythm, lengths, [voices[s] for s in rhythm.sounds], 10 * tone.roughness)
        gains = np.array([1.0, 0.8, 0.5])[rhythm.sounds] * rhythm.levels
        # A long note has a lower typical level than a short one with the same start.
        rings = np.array([len(r) for r in responses])[rhythm.sounds]
        gains = gains / np.sqrt(np.maximum(lengths, rings) / rings)
        notes = [_Note(int(s), int(n), responses[k], _soft_edges(x, self.rate), g)
                 for s, n, k, x, g in zip(rhythm.starts, lengths, rhythm.sounds, strikes, gains)]
        ringing = _play(notes, rhythm.length, round(0.01 * self.rate))
        return self._finish(ringing, self._attacks(rhythm, strikes), tone)

    def bass(self, rhythm: Rhythm, tone: Tone | None = None, seed: int = 0) -> Audio:
        """A line of low notes at the times of a rhythm. Each note ends where the next one starts.

        The line is built around the instrument's own note, moved by whole octaves
        to between 41 and 82 hertz. It is not tuned to other sounds.
        At least half of the energy lies below 200 hertz.
        """
        self._check(rhythm)
        tone, rng = tone or DEFAULTS["bass"], np.random.default_rng([seed, 3])
        voice = self.voices[int(rng.integers(len(self.voices)))]
        ground = _octaves(voice.modes.root, 41.2)
        motif = np.r_[0, rng.choice(SCALE, int(rng.integers(3, 7)))]
        moves = MOVES[int(rng.integers(len(MOVES)))]
        rhythm = rhythm.single()
        lengths, responses, notes = rhythm.lengths(), {}, []
        strikes = self._strikes(rhythm, lengths, [voice] * len(lengths), 10 * tone.roughness)
        part, number = -1, 0
        for start, length, level, strike in zip(rhythm.starts, lengths, rhythm.levels, strikes):
            now = int(start * 8 // rhythm.length)  # the line starts again in every eighth of the loop
            part, number = now, (number + 1 if now == part else 0)
            pitch = int(motif[number % len(motif)] + moves[now // 2])
            if pitch not in responses:
                modes = _shaped(voice.modes.tuned(ground * 2 ** (pitch / 12)), tone)
                responses[pitch] = modes.response(self.rate, width=tone.width)
            strike = _soft_edges(strike, self.rate)
            notes.append(_Note(int(start), int(length), responses[pitch], strike, 0.6 + 0.4 * level))
        ringing = _play(notes, rhythm.length, round(0.02 * self.rate))
        return self._finish(ringing, self._attacks(rhythm, strikes), tone, deep=True)

    def _bow(self, place: float, length: int) -> Audio:
        """A steady sound without a note of its own, from the recording where it rings.

        Only the part before the next pause is used, and repeated. Its single
        tones are then lowered to the strength of what lies between them.
        Otherwise the note of the recording would be heard in every chord.
        """
        rate = self.recording.sample_rate
        rest = self.recording.data[round(place * rate) :]
        block = max(1, round(0.05 * rate))
        level = np.sqrt((rest[: len(rest) // block * block] ** 2).reshape(len(rest) // block, -1).mean(axis=1))
        quiet = np.flatnonzero(level < 0.03 * level[:10].max())
        quiet = quiet[quiet >= 5]
        if len(quiet):
            rest = rest[: quiet[0] * block]
        loop = as_loop(Audio(rest, rate, 32), length / self.rate, self.rate, fade=0.1)
        spectrum = fft.rfft(evened(loop, 0.8).data.T, axis=1)
        # The running average can fall a little below 0 by rounding.
        size = np.sqrt(uniform_filter1d(_power(spectrum), max(1, round(8 * length / self.rate))).clip(0))
        return Audio(fft.irfft(spectrum / (size + 0.001 * size.max()), length, axis=1).T, self.rate, 32)

    def chords(self, length: int, tone: Tone | None = None, seed: int = 0, changes: int = 4,
               leader: Audio | None = None) -> Audio:
        """Slow chords that fade into each other, in a loop of ``length`` samples.

        ``changes`` is the number of chords. With 1 it is a drone. They are built
        on the instrument's own note, moved by up to 5 semitones. The chords
        are kept sounding by the instrument's own recording, or by the loop
        ``leader``, whose rhythm is then heard faintly in them.
        """
        if length < 1 or changes < 1:
            raise ValueError("length and changes must be at least 1")
        if leader is not None and (len(leader) != length or leader.sample_rate != self.rate):
            raise ValueError("The leader needs the length and the sample rate of the result")
        tone, rng = tone or DEFAULTS["chords"], np.random.default_rng([seed, 4])
        voice = self.voices[int(rng.integers(len(self.voices)))]
        ground = _octaves(voice.modes.root, 82.4) * 2 ** (rng.uniform(-5, 5) / 12)
        moves = MOVES[int(rng.integers(len(MOVES)))]
        if leader is None:
            place = self.judgement.places[int(rng.integers(len(self.judgement.places)))]
            leader = self._bow(place, length)
        bow = evened(leader, 0.8).to_stereo().data
        level = np.sqrt(smooth((bow**2).mean(axis=1), 0.15 * self.rate).clip(0))
        bow = bow / (level + 0.05 * level.max() + 1e-12)[:, None]
        shapes = [CHORDS[int(rng.integers(len(CHORDS)))] for _ in range(changes)]
        out, edges = np.zeros((length, 2)), np.round(np.arange(changes + 1) * length / changes).astype(int)
        # How slowly one chord replaces another. With one chord nothing changes.
        fade = min((0.02 + 2 * (1 - tone.attack)) * self.rate, 0.5 * length / changes)
        for number, (first, last) in enumerate(zip(edges, edges[1:])):
            response = 0.0
            for step in shapes[number]:
                pitch = step + (moves[number % len(moves)] if changes > 1 else 0)
                one = _shaped(voice.modes.tuned(ground * 2 ** (pitch / 12)), tone)
                one = one.response(self.rate, tone.decay, tone.width)
                response = response + one / _rms(one)
            gate = np.ones(length)
            if changes > 1:
                gate = np.zeros(length)
                gate[first:last] = 1
                gate = np.sqrt(smooth(gate, fade / 4).clip(0, 1))
            sound = convolve_loop(bow * gate[:, None], response)
            out += sound * gate[:, None] / _rms(sound)
        return self._finish(out, None, tone)

    def driven(self, leader: Audio, tone: Tone | None = None, seed: int = 0, follow: float = 0.6) -> Audio:
        """Let another loop strike the instrument with everything it contains.

        Nothing is cut or moved, so the rhythm of ``leader`` stays. ``follow``
        from 0 to 1 is how far the loudness of the result moves as that of the
        leader, because long tones would otherwise fill all pauses. ``seed``
        chooses the measured place and moves its tones by up to 5 semitones.
        If the leader has no clear hits, no attacks are added.
        """
        if not 0 <= follow <= 1:
            raise ValueError(f"follow must be from 0 to 1, not {follow}")
        try:
            rhythm = Rhythm.from_loop(leader)
        except ValueError:
            nothing = np.zeros(0, dtype=int)
            rhythm = Rhythm(nothing, np.zeros(0), nothing, len(leader), leader.sample_rate, leader.to_stereo())
        self._check(rhythm)
        tone, rng = tone or DEFAULTS["driven"], np.random.default_rng([seed, 5])
        voice = self.voices[int(rng.integers(len(self.voices)))]
        exciter = evened(rhythm.leader, 0.8).data
        if tone.roughness:
            exciter = saturated(exciter, self.rate, 10 * tone.roughness)
        modes = voice.modes.tuned(voice.modes.root * 2 ** (rng.uniform(-5, 5) / 12))
        ringing = convolve_loop(exciter, _shaped(modes, tone).response(self.rate, width=tone.width))
        given, own = (np.sqrt(smooth((x**2).mean(axis=1), seconds * self.rate).clip(0))
                      for x, seconds in ((rhythm.leader.data, 0.006), (ringing, 0.02)))
        gain = ((given + 0.02 * given.max()) / (own + 0.05 * own.max() + 1e-12)) ** follow
        attacks = None
        if len(rhythm.starts):
            attacks = self._attacks(rhythm, self._strikes(rhythm, rhythm.lengths(), [], 0))
        # A hum in the recording would otherwise answer the bass of the leader and cover the rest.
        ringing = _less_bass(ringing * gain[:, None], self.rate)
        return self._finish(ringing, attacks, tone)
