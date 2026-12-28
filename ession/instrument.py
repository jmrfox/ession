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
from scipy.ndimage import median_filter

from ession.audio import Audio
from ession.circular import add_wrapped, as_loop, convolve_loop, filter_loop, smooth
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
"""The loudness of a result in LUFS, and the highest sample that is allowed."""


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

    Up to ``most`` loud places are examined, and 0.7 seconds after each. A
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
    for i in np.argsort(-(level + rise), kind="stable"):
        enough = len(mono) - i * block >= 0.25 * rate
        if enough and level[i] > level.max() - 25 and all(abs(i - j) >= 20 for j in chosen):
            chosen.append(int(i))
        if len(chosen) == most:
            break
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


# ── Rhythm ───────────────────────────────────────────────────────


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

    @classmethod
    def from_loop(cls, loop: Audio) -> Rhythm:
        """The hits of a loop that leads. Their times and their order stay as they are."""
        rate, length = loop.sample_rate, len(loop)
        side = min(length, round(0.5 * rate))
        # The loop continues on both sides, so that a hit at the seam is found too.
        longer = np.take(loop.data, np.arange(-side, length + side), axis=0, mode="wrap")
        found: list[tuple[int, float, int]] = []
        if np.abs(longer).max(initial=0) > 1e-5:
            heard = analyze(Audio(longer, rate, 32))
            for hit in heard.hits:
                # A low sample rate is raised for the analysis, so the times are converted back.
                start = round(hit.start * rate / heard.sample_rate) - side
                if 0 <= start < length:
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
        return cls(starts, levels.astype(float), sounds, bars * STEPS * step, rate)

    def thinned(self, share: float) -> Rhythm:
        """Only the strongest ``share`` of the notes, at their old times."""
        if not 0 < share <= 1:
            raise ValueError(f"share must be above 0 and at most 1, not {share}")
        kept = np.sort(np.argsort(-self.levels, kind="stable")[: max(1, round(share * len(self.starts)))])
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
    length, side = len(data), round(0.05 * rate)
    size = fft.next_fast_len(length + 2 * side, real=True)
    longer = np.take(data, np.arange(size) - side, axis=0, mode="wrap").T
    hz = fft.rfftfreq(size, 1 / rate)
    spectrum = fft.rfft(longer, axis=1) * (np.maximum(hz, 200) / 200) ** (lean / 6.02)
    raised = fft.irfft(spectrum, 4 * size, axis=1) * 4
    raised *= 0.3 * 10 ** (decibels / 20) / _rms(raised)
    # The small shift treats both halves of the wave differently, which also gives even overtones.
    bent = fft.rfft(np.tanh(raised + 0.2) - np.tanh(0.2), axis=1)[:, : len(hz)] / 4
    bent[:, hz < 25] = 0
    bent[:, -1] = 0
    out = fft.irfft(bent, size, axis=1).T[side : side + length]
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


def _share_above(data: np.ndarray, rate: int) -> float:
    """The share of the energy above 4000 hertz."""
    power = (np.abs(fft.rfft(data, axis=0)) ** 2).sum(axis=1)
    return float(power[fft.rfftfreq(len(data), 1 / rate) > 4000].sum() / (power.sum() + 1e-30))


def _brightened(data: np.ndarray, rate: int, brightness: float) -> np.ndarray:
    """Bring everything above about 4000 hertz to the wanted share. It is raised by at most 12 decibels."""
    share, goal = _share_above(data, rate), _goal(brightness)
    if not 0 < share < 1:
        return data
    gain = np.clip(np.sqrt(goal / (1 - goal) * (1 - share) / share), 0.01, 4)
    return filter_loop(data, rate, lambda f: gain ** (1 / (1 + (3500 / np.maximum(f, 1)) ** 6)), 0.05)


def _less_bass(data: np.ndarray, rate: int) -> np.ndarray:
    """Lower everything below about 160 hertz, by at most 18 decibels, until it has a quarter of the energy."""
    power = (np.abs(fft.rfft(data, axis=0)) ** 2).sum(axis=1)
    share = power[fft.rfftfreq(len(data), 1 / rate) < 160].sum() / (power.sum() + 1e-30)
    if share <= 0.25:
        return data
    gain = max(0.125, np.sqrt((1 - share) / (3 * share)))
    return filter_loop(data, rate, lambda f: gain ** (1 / (1 + (f / 180) ** 6)), 0.2)


def _finished(data: np.ndarray, rate: int) -> np.ndarray:
    """Without what is too low to be heard, and at the common loudness."""
    data = filter_loop(data, rate, lambda f: 1 / np.sqrt(1 + (30 / np.maximum(f, 1e-3)) ** 8), 0.2)
    level, peak = loudness(data, rate), np.abs(data).max()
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


def _play(notes: Sequence[_Note], length: int, fade: int) -> np.ndarray:
    """Add notes to a loop. Each one first gets the same typical level, and then its ``gain``."""
    out = np.zeros((length, 2))
    for note in notes:
        total = note.length + fade
        strike, response = note.strike[:total], note.response[:total]
        size = fft.next_fast_len(len(strike) + len(response), real=True)
        sound = fft.irfft(
            fft.rfft(strike.T, size, axis=1) * fft.rfft(response.T, size, axis=1), size, axis=1).T[:total]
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
            strike = part(judgement.hits[number % len(judgement.hits)], 0.12)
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
        """The first 45 milliseconds of every strike, as they were recorded."""
        out, rise = np.zeros((rhythm.length, 2)), max(2, round(0.001 * self.rate))
        for start, level, strike in zip(rhythm.starts, rhythm.levels, strikes):
            part = strike[: round(0.045 * self.rate)].copy()
            part *= np.cos(np.linspace(0, np.pi / 2, len(part)))[:, None] ** 2
            part[:rise] *= np.linspace(0, 1, len(part[:rise]))[:, None]
            add_wrapped(out, part * level / _rms(part), int(start))
        # The highest peaks are rounded, or a few of them would decide the level of the whole loop.
        limit = 2.5 * float(np.median(rhythm.levels))
        return np.tanh(out / limit) * limit

    def _finish(self, ringing: np.ndarray, attacks: np.ndarray | None, tone: Tone) -> Audio:
        """Roughness, brightness, the recorded attack and the level, in this order."""
        if tone.roughness:
            ringing = saturated(ringing, self.rate, 24 * tone.roughness, 3.0)
            for _ in range(2):  # low notes of a few tones need more than one step to become bright
                if _share_above(ringing, self.rate) > 0.1 * _goal(tone.brightness):
                    break
                ringing = saturated(ringing, self.rate, 24 * tone.roughness, 9.0)
        out = _brightened(ringing, self.rate, tone.brightness)
        if attacks is not None and tone.attack:
            out = out / _rms(out) + tone.attack * attacks / _rms(attacks)
        return Audio(_finished(out, self.rate), self.rate, 32)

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
        notes = [_Note(int(s), int(n), responses[k], x, g)
                 for s, n, k, x, g in zip(rhythm.starts, lengths, rhythm.sounds, strikes, gains)]
        ringing = _play(notes, rhythm.length, round(0.01 * self.rate))
        return self._finish(ringing, self._attacks(rhythm, strikes), tone)

    def bass(self, rhythm: Rhythm, tone: Tone | None = None, seed: int = 0) -> Audio:
        """A line of low notes at the times of a rhythm. Each note ends where the next one starts.

        The line is built around the instrument's own note, moved by whole octaves
        to between 41 and 82 hertz. It is not tuned to other sounds.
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
            notes.append(_Note(int(start), int(length), responses[pitch], strike, 0.6 + 0.4 * level))
        ringing = _play(notes, rhythm.length, round(0.02 * self.rate))
        return self._finish(ringing, self._attacks(rhythm, strikes), tone)

    def chords(self, length: int, tone: Tone | None = None, seed: int = 0, changes: int = 4,
               leader: Audio | None = None) -> Audio:
        """Slow chords that fade into each other, in a loop of ``length`` samples.

        ``changes`` is the number of chords. With 1 it is a drone. The chords
        are kept sounding by the instrument's own recording, or by the loop
        ``leader``, whose rhythm is then heard faintly in them.
        """
        if length < 1 or changes < 1:
            raise ValueError("length and changes must be at least 1")
        if leader is not None and (len(leader) != length or leader.sample_rate != self.rate):
            raise ValueError("The leader needs the length and the sample rate of the result")
        tone, rng = tone or DEFAULTS["chords"], np.random.default_rng([seed, 4])
        voice = self.voices[int(rng.integers(len(self.voices)))]
        ground = _octaves(voice.modes.root, 82.4)
        moves = MOVES[int(rng.integers(len(MOVES)))]
        if leader is None:
            place = self.judgement.places[int(rng.integers(len(self.judgement.places)))]
            leader = as_loop(self.recording, length / self.rate, self.rate, start=place, fade=0.1)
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
        leader, because long tones would otherwise fill all pauses.
        """
        if not 0 <= follow <= 1:
            raise ValueError(f"follow must be from 0 to 1, not {follow}")
        rhythm = Rhythm.from_loop(leader)
        self._check(rhythm)
        tone, rng = tone or DEFAULTS["driven"], np.random.default_rng([seed, 5])
        voice = self.voices[int(rng.integers(len(self.voices)))]
        exciter = evened(rhythm.leader, 0.8).data
        if tone.roughness:
            exciter = saturated(exciter, self.rate, 10 * tone.roughness)
        ringing = convolve_loop(exciter, _shaped(voice.modes, tone).response(self.rate, width=tone.width))
        given, own = (np.sqrt(smooth((x**2).mean(axis=1), seconds * self.rate).clip(0))
                      for x, seconds in ((rhythm.leader.data, 0.006), (ringing, 0.02)))
        gain = ((given + 0.02 * given.max()) / (own + 0.05 * own.max() + 1e-12)) ** follow
        strikes = self._strikes(rhythm, rhythm.lengths(), [], 0)
        # A hum in the recording would otherwise answer the bass of the leader and cover the rest.
        ringing = _less_bass(ringing * gain[:, None], self.rate)
        return self._finish(ringing, self._attacks(rhythm, strikes), tone)
