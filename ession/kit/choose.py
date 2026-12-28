"""Measure finished sounds, drop the bad ones, and keep a varied set.

Nobody listens before the project is written, so each candidate has to pass
a few tests that numbers can decide: it is heard, it is not damaged, it is
not close to plain noise, and it is not nearly the same as a recording or as
another candidate. These tests cannot tell whether a sound is *good*.

Variety is a distance between two sounds. It compares the balance of low and
high frequencies, and the pattern of loudness over the bar in three
frequency bands.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import librosa
import numpy as np
from scipy import fft
from scipy.signal import resample_poly

from ession.audio import Audio
from ession.circular import filter_loop
from ession.kit.recipes import MIX, Recipe
from ession.looplab.analysis import spectral_flatness, without_rumble

LOUDNESS = {"textures": -23.0, "hits": -17.0, "instrument-chords": -23.0}
"""Exceptions from the usual level, for a group or for one kind of sound."""
USUAL_LOUDNESS = -19.0
"""The level to which stems are set, in decibels below full scale."""

PEAK = 10 ** (-2 / 20)
"""No sample is higher than this: 2 decibels below the largest possible value."""

NOISE = 0.25
"""Spectral flatness above which a sound counts as noise. White noise has 0.56."""

SAME_AS_SOURCE = 0.92
"""Similarity of the waveform, from 0 to 1, that counts as the recording itself."""

TWIN = 0.10
"""Sounds that are closer than this are nearly equal."""

BASS_LOW = 0.5
"""The share of its energy that a bass must have below 200 hertz."""

SLOW_RATE = 6000
"""Sample rate at which stems are compared with the recordings."""


@dataclass
class Measured:
    """What the tests found in one candidate."""

    problem: str
    """Why it is dropped, or empty."""
    features: np.ndarray
    pulse: float
    """How far the loudness follows a regular beat, from 0 to 1."""
    low: float
    """Share of the energy below 200 hertz."""
    full: float
    """Share of the time in which something is clearly heard."""
    gains: dict[str, float]
    """For each track, the factor that gives it its final level."""
    peaks: dict[str, float]
    """The highest sample of each track at that level."""
    lows: dict[str, float] = field(default_factory=dict)
    """For each track, the share of its energy below 200 hertz."""


def is_bass(recipe: Recipe) -> bool:
    return recipe.group == "bass" or recipe.maker == "instrument-bass"


def audible(data: np.ndarray, rate: int) -> np.ndarray:
    """A finished track without what is too low to be heard.

    Low sounds that were moved further down, and some effects, create new energy
    below hearing. It would decide the level of the track, although nobody
    hears it. The filter works twice, so it takes 6 decibels at 30 hertz and
    about 24 at 15 hertz, but less than 2 at 45 hertz. If hardly anything is
    left, the track is silent.
    """
    if not np.isfinite(data).all() or not np.any(data):
        return data
    out = without_rumble(without_rumble(Audio(data, rate, 32), 30.0), 30.0).data
    return out if np.sum(out**2) > 1e-3 * np.sum(data**2) else np.zeros_like(data)


def loudness(data: np.ndarray, rate: int) -> float:
    """The level in decibels, roughly as the ear judges it.

    Deep sounds count less and bright ones a little more. Pauses do not count.
    """
    def ear(hz):
        hz = np.maximum(hz, 1e-3)
        return 1 / np.sqrt(1 + (60 / hz) ** 4) * (1 + 0.58 / (1 + (1700 / hz) ** 2))

    heard = filter_loop(data, rate, ear, 0.1)
    width = max(1, min(len(data), rate // 10))
    power = np.mean(heard[: len(heard) // width * width] ** 2, axis=1).reshape(-1, width).mean(axis=1)
    if power.max() <= 0:
        return -120.0
    return float(10 * np.log10(power[power >= power.max() * 1e-3].mean() + 1e-12))


def slow_copy(mono: np.ndarray, rate: int) -> np.ndarray:
    """One channel at :data:`SLOW_RATE`, for comparisons of the waveform."""
    whole = np.gcd(rate, SLOW_RATE)
    return resample_poly(mono, SLOW_RATE // whole, rate // whole).astype(np.float32)


def likeness(sound: np.ndarray, source: np.ndarray) -> float:
    """How well a short sound fits the best place in a recording, from 0 to 1.

    This is the largest normalized cross-correlation: 1 means that the
    recording contains exactly this waveform, at any volume.
    """
    size = len(sound)
    energy = float(np.sum(sound.astype(np.float64) ** 2))
    if energy <= 0:
        return 0.0
    padded = np.pad(source, (0, size)).astype(np.float64)
    length = fft.next_fast_len(len(padded) + size, real=True)
    product = fft.irfft(fft.rfft(padded, length) * np.conj(fft.rfft(sound, length)), length)[: len(source)]
    total = np.concatenate([[0.0], np.cumsum(padded**2)])
    own = total[size : size + len(source)] - total[: len(source)]
    floor = 1e-4 * total[-1] * size / len(padded) + 1e-20
    return float(np.max(np.abs(product) / np.sqrt(energy * np.maximum(own, floor))))


def _levels(mono: np.ndarray, rate: int, bar: int) -> tuple[np.ndarray, np.ndarray]:
    """Level in three bands for every sixteenth note, and the 24-band outline."""
    size = 1024
    spectrum = np.abs(librosa.stft(mono.astype(np.float32), n_fft=size, hop_length=size // 2)) ** 2
    bank = librosa.filters.mel(sr=rate, n_fft=size, n_mels=24, fmin=30.0, norm=None)
    bands = bank @ spectrum
    step = np.minimum((np.arange(bands.shape[1]) * (size // 2) / (bar / 16)).astype(int),
                      max(1, round(len(mono) / bar * 16)) - 1)
    three = np.stack([bands[:5].sum(axis=0), bands[5:14].sum(axis=0), bands[14:].sum(axis=0)])
    grid = np.stack([np.bincount(step, row, minlength=step.max() + 1) for row in three])
    return grid, bands.sum(axis=1)


def measure(tracks: dict[str, np.ndarray], recipe: Recipe, rate: int, bar: int,
            sources: dict[str, np.ndarray]) -> Measured:
    """Test and describe one candidate. ``sources`` are slow copies of its recordings."""
    gains, peaks, lows = {}, {}, {}
    problem = ""
    for name, data in tracks.items():
        peak = float(np.abs(data).max()) if len(data) else 0.0
        if not np.isfinite(data).all():
            problem = "it is damaged"
            gains[name] = peaks[name] = 0.0
            continue
        if peak < 1e-4:
            problem = problem or "it is silent"
            gains[name] = peaks[name] = 0.0
            continue
        power = np.sum(np.abs(fft.rfft(data, axis=0)) ** 2, axis=1)
        hz = fft.rfftfreq(len(data), 1 / rate)
        lows[name] = float(power[hz < 200].sum() / power.sum())
        if power[hz > 40].sum() < 0.5 * power.sum():
            problem = problem or "most of it is too low to be heard"
        wanted = LOUDNESS.get(recipe.maker, LOUDNESS.get(recipe.group, USUAL_LOUDNESS))
        gains[name] = min(10 ** ((wanted - loudness(data, rate)) / 20), PEAK / peak)
        peaks[name] = round(peak * gains[name], 4)
    if problem:
        return Measured(problem, np.zeros(1), 0.0, 0.0, 0.0, gains, peaks)
    whole = sum(data * gains[name] for name, data in tracks.items())
    mono = whole.mean(axis=1)
    if np.sum(mono**2) < 1e-3 * np.sum(whole**2):
        mono = whole[:, 0]  # both channels cancel each other

    grid, outline = _levels(mono, rate, bar)
    total = grid.sum(axis=0)
    level = 10 * np.log10(total / total.max() + 1e-6)
    full = _filled(whole, rate)
    if recipe.group not in ("hits", "changes"):
        heard = level > -30
        whole_bars = [heard[i : i + 16].any() for i in range(0, len(heard) - 15, 16)]
        if full < 0.2 or not all(whole_bars):
            problem = "too little is heard in it"
    spread = float(np.std(np.maximum(level, -40)))
    if spectral_flatness(whole, rate) > NOISE and spread < 6:
        problem = "it is close to plain noise"
    if recipe.group != "hits" and not problem:
        steps = np.abs(np.diff(whole, axis=0)).max(axis=1)
        jump = float(np.abs(whole[0] - whole[-1]).max())
        if jump > 0.2 * np.abs(whole).max() and jump > 3 * np.quantile(steps, 0.999):
            problem = "its end does not lead into its start"
    if not problem and _is_source(mono, recipe, rate, bar, sources):
        problem = "it is nearly the same as a recording"

    if recipe.maker == "drums-kept":
        problem = ""  # it is meant to be close to its recording

    # The pattern over one bar: the average of all bars, and how much they differ.
    bars = max(1, grid.shape[1] // 16)
    decibels = np.clip(10 * np.log10(grid / (grid.max() + 1e-20) + 1e-9), -40, 0) / 40 + 1
    per_bar = decibels[:, : bars * 16].reshape(3, bars, 16) if grid.shape[1] >= 16 else None
    rhythm = per_bar.mean(axis=1).ravel() if per_bar is not None else np.zeros(48)
    moving = float(per_bar.std(axis=1).mean()) if per_bar is not None else 0.0
    tone = np.clip(10 * np.log10(outline / outline.max() + 1e-5), -50, 0) / 10 / np.sqrt(24)
    features = np.concatenate([tone, 1.2 * rhythm / np.sqrt(48), [1.5 * moving, 0.05 * np.log2(len(mono) / bar)]])

    hz = fft.rfftfreq(len(mono), 1 / rate)
    power = np.abs(fft.rfft(mono)) ** 2
    low = float(power[hz < 200].sum() / (power.sum() + 1e-20))
    return Measured(problem, np.round(features, 4), round(_pulse(level), 3), round(low, 3), round(full, 3), gains, peaks,
                    lows)


def _filled(sound: np.ndarray, rate: int) -> float:
    """The share of blocks of 20 milliseconds within 35 decibels of the loudest one."""
    width = max(1, rate // 50)
    power = np.mean(sound[: len(sound) // width * width] ** 2, axis=1).reshape(-1, width).mean(axis=1)
    return float(np.mean(power > power.max() * 10**-3.5))


def _pulse(level: np.ndarray) -> float:
    """How much the loudness repeats after one, two or four beats."""
    x = np.maximum(level, -40)
    x = x - x.mean()
    power = float(np.sum(x**2))
    if len(x) < 16 or power < len(x):  # less than one decibel of movement
        return 0.0
    return max(0.0, max(float(np.sum(x * np.roll(x, lag))) / power for lag in (4, 8, 16) if lag < len(x)))


def _is_source(mono: np.ndarray, recipe: Recipe, rate: int, bar: int, sources: dict[str, np.ndarray]) -> bool:
    slow = slow_copy(mono, rate)
    size = round(bar * SLOW_RATE / rate)
    if recipe.group == "hits":
        heard = np.flatnonzero(np.abs(slow) > 1e-3 * np.abs(slow).max())
        slow = slow[: heard[-1] + 1]
        # A piece of a longer recording is a new sound. The whole recording is not.
        return any(
            likeness(slow, s) > SAME_AS_SOURCE and np.sum(s**2) < 1.7 * _part(slow, s) for s in sources.values()
        )
    parts = [slow[i : i + size] for i in range(0, len(slow) - size + 1, size)][:4] or [slow]
    return any(np.mean([likeness(part, s) for part in parts]) > SAME_AS_SOURCE for s in sources.values())


def _part(sound: np.ndarray, source: np.ndarray) -> float:
    """The largest energy that the recording has in a stretch as long as the sound."""
    total = np.concatenate([[0.0], np.cumsum(source.astype(np.float64) ** 2)])
    size = min(len(sound), len(source))
    return float(np.max(total[size:] - total[:-size]))


# ── Choosing the set ────────────────────────────────────────────


def quality(recipe: Recipe, m: Measured, chosen: bool = False) -> float:
    """A preference between candidates that passed, from about 0.2 to 1.

    A clear pulse and few pauses are preferred, except in single hits,
    fills and swells, and a bass should be deep. If a person has ``chosen`` the
    rhythm, it counts as clear, because a breakbeat repeats less evenly than a
    machine.
    """
    if recipe.group == "hits" or recipe.maker in ("swell", "fill"):
        return 0.85
    pulse = 1.0 if chosen else m.pulse
    if is_bass(recipe):
        value = 0.45 + 0.25 * pulse + 0.3 * min(1.0, 1.5 * m.low)
    else:
        value = 0.6 + 0.4 * pulse
    return value * (0.4 + 0.6 * min(1.0, m.full / 0.7))


def choose(recipes: list[Recipe], measured: list[Measured], wanted: dict[str, int],
           needed: list[str], structure: tuple[str, ...] = ()) -> tuple[list[int], dict[int, str]]:
    """The numbers of the kept candidates, and why each other one was dropped.

    The set grows one by one. The next sound is the one that differs most
    from its nearest neighbour in the set, weighted with its quality. A
    recording that is not used yet counts more, and one that was used often counts
    less. The group that is most behind its share chooses next, and inside a
    group a kind of sound that has filled its own share waits for the others.
    For each recording in ``structure``, the loop that is closest to it is always
    kept, and using such a recording often does not count against a sound.
    """
    dropped = {i: m.problem for i, m in enumerate(measured) if m.problem}
    left = [i for i in range(len(recipes)) if i not in dropped]
    kept: list[int] = []
    uses: Counter = Counter()
    count = sum(wanted.values())
    distance = np.full(len(recipes), np.inf)
    links = sum(len(set(recipes[i].sources)) for i in left) / max(1, len(left))
    fair = max(1.0, count * links / max(1, len(needed)))

    def have(group: str) -> int:
        return sum(recipes[i].group == group for i in kept)

    def room(maker: str) -> int:
        """How many sounds of one kind its group takes at first."""
        group = MIX[maker].group
        total = sum(part.share for part in MIX.values() if part.group == group)
        return max(1, round(wanted.get(group, 0) * MIX[maker].share / total))

    def value(i: int) -> tuple[float, int]:
        used = [uses[s] for s in set(recipes[i].sources) - set(structure)] or [fair / 2]
        fresh = 1 + sum(u == 0 for u in used)
        tired = 1 / (1 + (max(used) / fair) ** 2)
        full = 0.2 if sum(recipes[k].maker == recipes[i].maker for k in kept) >= room(recipes[i].maker) else 1
        return round(min(distance[i], 2.0) * quality(recipes[i], measured[i], recipes[i].sources[0] in structure) * fresh * tired * full, 6), -i

    def take(i: int) -> None:
        kept.append(i)
        left.remove(i)
        uses.update(set(recipes[i].sources))
        for j in list(left):
            if len(measured[j].features) == len(measured[i].features):
                gap = float(np.linalg.norm(measured[i].features - measured[j].features))
                distance[j] = min(distance[j], gap)
                if gap < TWIN and j not in must:
                    left.remove(j)
                    dropped[j] = "it is nearly the same as another sound"

    must = [i for i in left if recipes[i].values.get("first")]
    for i in must[:count]:
        take(i)
    while len(kept) < count and left:
        open_ = [g for g in wanted if have(g) < wanted[g] and any(recipes[i].group == g for i in left)]
        # When a group has too few good candidates, the others fill its places.
        group = min(open_, key=lambda g: (have(g) / wanted[g], list(wanted).index(g))) if open_ else None
        take(max((i for i in left if group in (None, recipes[i].group)), key=value))

    # A recording that is still missing replaces a sound whose recordings are all heard elsewhere.
    for name in needed:
        options = [i for i in left if name in recipes[i].sources]
        if uses[name] or not options:
            continue
        spare = [i for i in kept if i not in must and all(uses[s] > 1 for s in set(recipes[i].sources))]
        new = max(options, key=value)
        same = [i for i in spare if recipes[i].group == recipes[new].group] or spare
        if len(kept) >= count:
            if not same:
                continue
            old = same[-1]
            kept.remove(old)
            dropped[old] = "another recording needed its place"
            uses.subtract(set(recipes[old].sources))
        take(new)
    for i in left:
        dropped.setdefault(i, "others were more varied")
    return kept, dropped
