"""A small change halfway through a loop.

A loop of eight bars that only repeats four bars tires the ear. So the kit
renders four bars, repeats them, and changes one thing in the repetition. This
works on the finished sound, so every kind of sound gets it in the same way,
and nothing has to be rendered twice.

The change must be small but audible. :func:`difference` measures it in
decibels, and :func:`develop` tries other strengths and other changes until the
result lies between :data:`SMALLEST` and :data:`LARGEST`.

Every change begins and ends in the sound that was there before, so the two
halves and the loop still join without a click.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import librosa
import numpy as np
from scipy import fft

from ession.audio import Audio
from ession.circular import filter_loop
from ession.looplab.cutting import Material, find_hits
from ession.looplab.mixing import loudness, set_harshness

if TYPE_CHECKING:
    from ession.kit.bench import Bench
    from ession.kit.recipes import Recipe

SMALLEST = 1.0
"""A smaller difference between the halves, in decibels, counts as no change."""

LARGEST = 4.0
"""A larger one is not a small change. In a kit of 47 sounds,
other loops were usually about 10 away."""

LARGEST_NEXT = 8.0
"""The same limit for the next bars of a structural recording, which are allowed to differ more."""

LARGEST_JOIN = 7.5
"""The last and the first bar may differ this much in loudness, in decibels, if next bars are used."""

WORSE_JOIN = 3.0
"""More is allowed if the join is at most this much worse than with the first half repeated."""

WEAK = 10 ** (-4 / 10)
"""Sound may be left out if its loudest moment has at most this share of the energy of the loudest one."""

LONGEST = 12
"""The longest silence that leaving out weak hits may make, in sixteenth notes."""

LARGEST_LOSS = 10.0
"""Decibels by which a filter may make a strong moment quieter."""

FLOOR = 40.0
"""Decibels below the loudest place at which a sound counts as absent."""

EDGE = 0.005
"""Seconds in which one piece of sound fades into another. A piece starts this much before its place."""

STRENGTHS = (0.5, 1.0, 0.25)
"""How strong a change is, in the order in which it is tried."""

FILLS = {4: ([1, 1, 1, 1], [2, 1, 1]), 8: ([2, 2, 1, 1, 1, 1], [3, 3, 2], [2, 1, 1, 2, 1, 1]),
         16: ([4, 4, 2, 2, 1, 1, 1, 1], [3, 3, 2, 3, 3, 2], [4, 2, 2, 2, 2, 1, 1, 1, 1])}
"""Distances between the hits of a fill in sixteenth notes, for each length of the fill."""


class _Half:
    """One half of a loop, with what the changes need to know about it."""

    def __init__(self, data: np.ndarray, rate: int, bar: int) -> None:
        self.data, self.rate, self.step = data, rate, bar // 16
        self.steps = len(data) // self.step
        self.edge = max(2, round(EDGE * rate))
        self._hits: list[tuple[int, float]] | None = None
        self.width = round(0.06 * rate)
        self.power = _power(data)
        self.loudest = self.moments().max()

    def moments(self, start: int = 0, end: int | None = None, power: np.ndarray | None = None) -> np.ndarray:
        """The energy of 60 milliseconds, for places close together in a stretch of the half."""
        end, power = len(self.data) if end is None else end, self.power if power is None else power
        width = min(self.width, end - start)
        at = np.append(np.arange(start, end - width, max(1, self.width // 6)), end - width)
        return power[at + width] - power[at]

    @property
    def hits(self) -> list[tuple[int, float]]:
        """Where each hit starts, and how strong it is."""
        if self._hits is None:
            found = find_hits(Material(Audio(self.data, self.rate, 32), "", None, ""), 0.6, 50.0)
            power = self.power
            self._hits = [(int(at), float(power[min(at + self.width, len(self.data))] - power[at])) for at in found]
        return self._hits

    def part(self, start: int, length: int) -> np.ndarray:
        return np.take(self.data, np.arange(start, start + length), axis=0, mode="wrap")

    def put(self, out: np.ndarray, at: int, sound: np.ndarray) -> None:
        """Replace what is heard from ``at`` on. The new sound fades in and out at its ends."""
        length = min(len(sound), len(out) - at)
        weight = np.ones(length)
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(self.edge) + 0.5) / self.edge)
        weight[: self.edge] = ramp
        weight[-self.edge :] = np.minimum(weight[-self.edge :], ramp[::-1])
        place = slice(at, at + length)
        out[place] += (sound[:length] - out[place]) * weight[:, None]


def _power(data: np.ndarray) -> np.ndarray:
    """The energy up to each sample."""
    return np.concatenate([[0.0], np.cumsum(np.mean(data**2, axis=1))])


# Each change gets a half, a strength from 0 to 1 and random numbers, and gives
# the changed half, or None if this cannot be done well, for example because the sound does not have what it needs.


def _fill(half: _Half, strength: float, rng: np.random.Generator) -> np.ndarray | None:
    """The end of the last bar becomes a short run of strong places of the loop."""
    size = max(4, round(16 * strength))
    pattern = FILLS[size][rng.integers(len(FILLS[size]))]
    strong = sorted(half.hits, key=lambda hit: -hit[1])[:6]
    places = [at for at, _ in strong] or [int(k) * half.step for k in rng.integers(half.steps, size=2)]
    places = [places[int(i)] for i in rng.integers(len(places), size=2)]
    out, at = half.data.copy(), half.steps - size
    for number, length in enumerate(pattern):
        start = places[number * 2 // len(pattern)]
        half.put(out, at * half.step - half.edge, half.part(start - half.edge, length * half.step))
        at += length
    return out


def _thin(half: _Half, strength: float, rng: np.random.Generator) -> np.ndarray | None:
    """Some weak hits are left out: those that have less than half the energy of the loud ones.

    Everything until the next hit becomes silent, so no moment until then
    may be strong, for example a hit that was not found.
    """
    hits = half.hits
    if len(hits) < 4:
        return None
    middle, loud = np.quantile([power for _, power in hits], [0.6, 0.9])
    limit = min(middle, 0.5 * loud)
    ends = [at for at, _ in hits[1:]] + [len(half.data)]
    weak = [(at, end) for (at, power), end in zip(hits, ends) if power <= limit and at > half.step / 2]
    count = min(len(weak), max(1, round(0.4 * strength * len(hits))))
    out, silent = half.data.copy(), (0, 0)
    for at, end in sorted(weak[i] for i in rng.permutation(len(weak))[:count]):
        silent = (silent[0] if silent[1] == at else at, end)  # stretches that touch make one silence
        if half.moments(at, end - half.edge).max() > WEAK * half.loudest or end - silent[0] > LONGEST * half.step:
            return None
        at = max(0, at - half.edge)
        half.put(out, at, np.zeros((end - half.edge - at, 2)))
    return out


def _exchange(half: _Half, strength: float, rng: np.random.Generator) -> np.ndarray | None:
    """One or two pairs of pieces change places. The first beat stays."""
    size = int(rng.choice([2, 4]))
    places = rng.permutation(np.arange(4, half.steps, size))
    out = half.data.copy()
    for pair in range(2 if strength > 0.5 else 1):
        a, b = (int(k) * half.step - half.edge for k in places[2 * pair : 2 * pair + 2])
        half.put(out, a, half.part(b, size * half.step))
        half.put(out, b, half.part(a, size * half.step))
    return out


def _gap(half: _Half, strength: float, rng: np.random.Generator) -> np.ndarray | None:
    """Silence before the loop returns, for up to one beat."""
    size = max(1, round(4 * strength)) * half.step
    out = half.data.copy()
    half.put(out, len(out) - size - half.edge, np.zeros((size + half.edge, 2)))
    return out


def _moved(half: _Half, other: np.ndarray, amount: float) -> np.ndarray:
    """Go over into another version of the sound and return until the end."""
    way = np.sin(np.pi * np.arange(len(half.data)) / len(half.data)) ** 2
    return half.data + (other - half.data) * (amount * np.minimum(1, 1.6 * way))[:, None]


def _filter(half: _Half, strength: float, rng: np.random.Generator) -> np.ndarray | None:
    """The high or the low part of the sound goes away and returns. A low sound keeps its low part.

    No strong moment may nearly disappear, which :func:`difference` does not
    show if its energy lies in a few low bands.
    """
    size = len(half.data)
    hz = fft.rfftfreq(size, 1 / half.rate)
    power = np.sum(np.abs(fft.rfft(half.data, axis=0)) ** 2, axis=1)
    deep = power[hz < 200].sum() > 0.5 * power.sum()
    share = np.cumsum(power * hz)  # high sounds have less power and are heard as well
    upper = deep or rng.random() < 0.6
    corner = max(60.0, float(hz[np.searchsorted(share, share[-1] * (0.3 if upper else 0.4))]))

    def gain(f):
        x = np.maximum(f, 1e-3) / corner
        return 1 / np.sqrt(1 + (x if upper else 1 / x) ** 6)
    out = _moved(half, filter_loop(half.data, half.rate, gain), 0.3 + 0.7 * strength)
    before, after = half.moments(), half.moments(power=_power(out))
    strong = before >= 0.5 * half.loudest
    return out if np.all(after[strong] >= 10 ** (-LARGEST_LOSS / 10) * before[strong]) else None


def _harshness(half: _Half, strength: float, rng: np.random.Generator) -> np.ndarray | None:
    """The sound becomes harsher and returns."""
    return _moved(half, set_harshness(half.data, half.rate, 0.2 + 0.6 * strength), 1.0)


CHANGES: dict[str, Callable] = {
    "fill": _fill, "thin": _thin, "exchange": _exchange, "filter": _filter, "harshness": _harshness, "gap": _gap,
}
ORDERED = ("thin", "filter", "harshness")
"""The changes that keep all strong hits, their order and their times, for structural recordings."""


def plan(ordered: list[bool], seed: list[int]) -> list[dict]:
    """A change for each loop. ``ordered`` marks those with a structural recording.

    All kinds of change that are allowed occur equally often.
    """
    rng = np.random.default_rng(seed)
    waiting: dict[bool, list[str]] = {True: [], False: []}
    out = []
    for strict in ordered:
        kinds = waiting[strict]
        if not kinds:
            kinds += [str(k) for k in rng.permutation(ORDERED if strict else list(CHANGES))]
        out.append({"change": kinds.pop(), "ordered": strict, "early": bool(rng.random() < 0.3)})
    return out


def outline(sound: np.ndarray, rate: int, bar: int) -> np.ndarray:
    """The energy in 24 frequency bands for every sixteenth note."""
    size, step = 1024, bar / 16
    bank = librosa.filters.mel(sr=rate, n_fft=size, n_mels=24, fmin=30.0, norm=None)
    power = sum(np.abs(librosa.stft(channel.astype(np.float32), n_fft=size, hop_length=size // 4)) ** 2
                for channel in sound.T)
    place = np.minimum(np.arange(power.shape[1]) * (size // 4) / step, len(sound) / step - 1).astype(int)
    return np.stack([np.bincount(place, row) for row in bank @ power])


def difference(first: np.ndarray, second: np.ndarray) -> float:
    """How much two sounds of the same length differ, in decibels, from their :func:`outline`.

    This is the usual difference of the levels over all notes. Bands in
    which neither sound is heard do not count.
    """
    top = max(first.max(), second.max()) + 1e-20
    a, b = (np.maximum(10 * np.log10(level / top + 1e-12), -FLOOR) for level in (first, second))
    used = np.maximum(a, b).max(axis=1) > -FLOOR
    if not used.any():
        return 0.0
    return float(np.sqrt(np.mean(np.mean(np.abs(a - b)[used], axis=0) ** 2)))


def develop(data: np.ndarray, values: dict, rate: int, bar: int, seed: int) -> tuple[np.ndarray, str, float]:
    """A loop of twice the length. Returns it, the change that was made, and its measured size.

    ``values`` comes from :func:`plan`. If its change cannot be made or is not
    small, the others follow. ``early`` leaves hits out in the first half
    instead, so that they come in halfway.
    """
    half, before = _Half(data, rate, bar), outline(data, rate, bar)
    allowed = ORDERED if values["ordered"] else tuple(CHANGES)
    if values["change"] not in allowed:
        raise ValueError(f"The change halfway must be one of {allowed}")
    others = np.random.default_rng([seed, 8]).permutation([n for n in allowed if n != values["change"]])
    for name in (values["change"], *map(str, others)):
        for strength in STRENGTHS:
            changed = CHANGES[name](half, strength, np.random.default_rng([seed, 9]))
            if changed is None:
                continue
            size = difference(before, outline(changed, rate, bar))
            if SMALLEST <= size <= LARGEST:
                early = values["early"] and name == "thin"
                return np.concatenate([changed, data] if early else [data, changed]), name, round(size, 2)
    raise ValueError("no small change halfway can be heard")


def _joins(data: np.ndarray, rate: int, bar: int) -> bool:
    """Whether next bars lead back to the first bar without a much larger jump in loudness than half of them."""
    first, middle, last = (loudness(data[at : at + bar], rate) for at in (0, len(data) // 2 - bar, len(data) - bar))
    return abs(first - last) <= max(LARGEST_JOIN, abs(first - middle) + WORSE_JOIN)


def make(bench: Bench, recipe: Recipe, render: Callable) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """The tracks of a recipe, and for each one what changes halfway and by how much.

    ``render`` makes the tracks of a recipe. A structural recording that is heard
    alone and is long enough goes on in the second half, unless it only
    repeats itself, becomes very different or ends much louder or quieter
    than it starts. All other sounds are rendered
    for one half, because the pieces of a second recording would be chosen
    anew for every bar, which gives another loop.
    """
    values = recipe.values.get("halfway")
    if not values:
        return render(bench, recipe), {}
    size, first = recipe.bars // 2 * bench.bar, recipe.sources[0]
    alone = values["ordered"] and len(recipe.sources) == 1
    if alone and bench.reaches(first, recipe.bars, recipe.values.get("slow", 1)):
        tracks = render(bench, recipe)
        (data,) = tracks.values()
        decibels = difference(*(outline(x, bench.rate, bench.bar) for x in (data[:size], data[size:])))
        if SMALLEST <= decibels <= LARGEST_NEXT and _joins(data, bench.rate, bench.bar):
            return tracks, {"": {"change": "goes on", "decibels": round(decibels, 2)}}
    out, told = {}, {}
    for name, data in render(bench, replace(recipe, bars=recipe.bars // 2)).items():
        out[name], change, decibels = develop(data, values, bench.rate, bench.bar, recipe.seed)
        told[name] = {"change": change, "decibels": decibels}
    return out, told
