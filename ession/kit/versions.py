"""A calm and an intense version of a finished loop.

A song needs quiet and full parts. For some sounds, the kit therefore adds two
versions of the same length: a **calm** one with fewer hits and a softer tone,
and an **intense** one with more hits and a harsher tone.

Both are made from the finished loop, which is cut at its hits. So the
recordings, the pitch, the times of the hits and the change halfway stay, and
nothing is rendered or analysed twice. In the calm version, whole weak hits
are left out, and what rang before them fades on. In the intense one, a hit of
the loop itself is also played at free places that are the same in every bar.

**Joins.** At every bar line, each version goes over into the normal sound for
a few milliseconds. All three are therefore equal there, and a person can
change from any one to any other at a bar line without a click.

The settings are chosen by :func:`find`, which measures each attempt. They are
plain numbers, and :func:`make` repeats a version from them.
"""

from __future__ import annotations

from functools import lru_cache

import librosa
import numpy as np
from scipy import fft

from ession.circular import filter_loop
from ession.kit.choose import BASS_LOW, PEAK, loudness, measure
from ession.kit.halfway import _Half as Loop
from ession.kit.halfway import difference, outline
from ession.kit.recipes import Recipe
from ession.looplab.mixing import harsher

NAMES = ("calm", "intense")

GROUPS = ("drums", "percussion", "bass", "imprints", "instruments")
"""The groups whose sounds can have versions."""

UNSUITABLE = {"instrument-chords"}
"""Kinds of sounds in these groups that have no clear rhythm."""

BOTH_HEARD = {"drums-rebuilt", "imprint-shared"}
"""Sounds of two recordings in which the leading one is heard as well."""

TRIES = {
    "calm": ({"leave_out": 0.35, "softness": 0.35}, {"leave_out": 0.25, "softness": 0.25},
             {"leave_out": 0.2, "softness": 0.15}),
    "intense": ({"add": 1, "harshness": 0.4}, {"add": 1, "harshness": 0.2}, {"add": 2, "harshness": 0.7}),
}
"""The settings that are tried, in this order, until a version fits."""

LEVEL = {"calm": -2.0, "intense": 1.5}
"""How much louder a version is than the normal sound, in decibels."""

WEAK = 4.0
"""Only hits that are at least so many decibels below the loudest one are left out."""

MAIN = 0.35
"""If more than this share of the hits at a place of the bar are louder than that, the place belongs
to the main rhythm. Its hits then stay, or go in all bars if no structural recording is heard."""

OFF_BEAT = (0.0, 3.0, 1.5, 3.0)
"""Decibels by which a hit counts as weaker, for each sixteenth note of a beat."""

FEWER = 0.85
"""A calm version has at most this share of the hits."""

FALL = 6.0
"""Decibels by which the sound fades in each sixteenth note after a place where a hit was left out."""

EARLY = 0.01
"""Seconds before the time of a hit at which leaving it out begins, because some hits start slowly."""

LONGEST = 8
"""The longest time without a hit that leaving out may make, in sixteenth notes."""

PLACES = ((2, 6, 10, 14), (3, 7, 11, 15), (1, 5, 9, 13), (3.5, 7.5, 11.5, 15.5))
"""Where hits are added in every bar, in sixteenth notes. The first free rows are used."""

BELOW = 6.0
"""Added hits are so many decibels below the strong hits, which stay the accents."""

CLEAR = 3.0
"""An added hit is heard if it is so many decibels above the sound at its place, in its three clearest bands."""

COVERED = 0.25
"""A row of places is used if at most this share of its added hits is covered by the sound."""

PIECES = 4
"""So many different hits of the loop are tried as the added one."""

SMALLEST = 1.5
"""A smaller difference from the normal sound (:func:`ession.kit.halfway.difference`) is not enough."""

JOIN = 0.002
"""Seconds in which a version goes over into the normal sound before a bar line, and back after it."""


class Unfit(ValueError):
    """A version cannot be made from this sound, or does not differ from it as it should."""


def ordered(recipe: Recipe, structure: list[str]) -> bool:
    """Whether hits of a structural recording are heard, so that none may be added."""
    first = recipe.sources[0]
    return first in structure and (len(recipe.sources) == 1 or recipe.maker in BOTH_HEARD)


# ── Which hits play ─────────────────────────────────────────────


def _spans(loop: Loop) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each hit its start, its end (the next start), and the level of its loudest moment in decibels."""
    starts = np.array([at for at, _ in loop.hits], dtype=int)
    if len(starts) < 2:
        raise Unfit("it has too few clear hits")
    ends = np.append(starts[1:], len(loop.data))
    level = [loop.moments(a, max(b - loop.edge, a + 2)).max() for a, b in zip(starts, ends)]
    return starts, ends, 10 * np.log10(np.array(level) + 1e-20)


def _leave_out(loop: Loop, share: float, strict: bool, halves: bool = False) -> np.ndarray:
    """The loop without about ``share`` of its hits.

    The weakest places of the bar go first, in all bars that have them, so that
    the rhythm still repeats. This may include loud hits, because a place that is
    missing in every bar is no gap, but the first beat and the strongest other
    place stay. No bar becomes empty, and no long pause arises. Only if too few hits
    can go in this way, weak hits are also left out in some bars. Loud hits and the
    places of the main rhythm (:data:`MAIN`) then stay. Of a structural recording
    (``strict``) they always stay, and only the loudness decides about the others.
    With ``halves``, a hit and its repetition in the other half go or stay together,
    so that the change halfway stays the same.
    """
    starts, ends, level = _spans(loop)
    bar, count = 16 * loop.step, len(starts)
    place = np.round(starts / loop.step).astype(int) % 16
    score = level if strict else level - np.array(OFF_BEAT)[place % 4]
    in_bar = np.round(starts / loop.step).astype(int) // 16 % (loop.steps // 16)
    kept = np.ones(count, dtype=bool)

    def pause(which: np.ndarray) -> int:
        return int(np.diff(np.append(starts[which], starts[which][0] + len(loop.data))).max())

    def twins(hits: np.ndarray) -> np.ndarray:
        """The hits, with their repetitions in the other half."""
        if not halves:
            return hits
        apart = np.abs(np.abs(starts[:, None] - starts[hits]) - len(loop.data) / 2)
        return np.union1d(hits, np.flatnonzero((apart < loop.step / 4).any(axis=1)))

    def leave_out(hits: np.ndarray) -> None:
        left = kept.copy()
        left[hits] = False
        if len(set(in_bar[left])) == len(set(in_bar)) and pause(left) <= limit:
            kept[:] = left

    limit = max(LONGEST * loop.step + loop.edge, pause(kept))
    loud = level > level.max() - WEAK
    # A sound that goes on over a bar line would be cut off at a join.
    over = ends // bar * bar
    crossing = (starts < over) & (over < ends - loop.step / 4)
    places = sorted(set(place) - {0}, key=lambda p: score[place == p].mean())
    if places and not strict:
        places.remove(max(places, key=lambda p: np.sum(10 ** (level[place == p] / 10))))
    for whole in (True, False):
        for p in places:
            if np.sum(~kept) >= share * count or (not whole and np.mean(kept) <= FEWER):
                break
            here = twins(np.flatnonzero(kept & (place == p)))
            everywhere = whole and not strict
            if loud[place == p].mean() > MAIN and not everywhere:
                continue
            # A repetition can belong to the next place, which would then lose a loud hit in this bar only.
            fixed = crossing | (loud & (place != p) if everywhere else loud)
            for hits in [here] if whole else [twins(np.array([i])) for i in here]:
                if len(hits) and not fixed[hits].any():
                    leave_out(hits)
    if np.mean(kept) > FEWER:
        raise Unfit("it has too few weak hits that can be left out")
    out, i = loop.data.copy(), 0
    while i < count:
        if kept[i]:
            i += 1
            continue
        first = i
        while i < count and not kept[i]:
            i += 1
        at = max(0, starts[first] - round(EARLY * loop.rate))
        loop.put(out, at, _faded(loop, at, ends[i - 1] - loop.edge))
    return out


def _faded(loop: Loop, start: int, end: int) -> np.ndarray:
    """A stretch of the loop without the hits in it: what rang before them fades on.

    The stretch is lowered wherever it is louder than the sound just before it, which falls by
    :data:`FALL` decibels in a sixteenth note. After a pause, this gives silence.
    """
    width, power = 2 * loop.edge, loop.power
    before = (power[start] - power[max(0, start - width)]) / width
    at = np.arange(start, end)
    first, last = np.maximum(at - width // 2, 0), np.minimum(at + width // 2, len(loop.data))
    now = (power[last] - power[first]) / (last - first)
    wanted = before * 10 ** (-FALL * (at - start) / loop.step / 10)
    return loop.data[start:end] * np.sqrt(np.minimum(1, wanted / (now + 1e-20)))[:, None]


@lru_cache
def _bands(rate: int, size: int) -> np.ndarray:
    return librosa.filters.mel(sr=rate, n_fft=size, n_mels=24, fmin=30, norm=None)


def _covered(piece: np.ndarray, loop: Loop, places: list[int]) -> float:
    """The share of the ``places`` at which the sound of the loop covers the ``piece``."""
    size = round(0.06 * loop.rate)

    def bands(x: np.ndarray) -> np.ndarray:
        x = np.pad(x[:size].mean(axis=1), (0, max(0, size - len(x))))
        return _bands(loop.rate, size) @ np.abs(np.fft.rfft(x * np.hanning(size))) ** 2

    new = bands(piece)
    used = new > new.max() * 10**-2.5
    above = [np.sort(10 * np.log10((new[used] + 1e-12) / (bands(loop.data[at:at + size])[used] + 1e-12)))[-3:].mean()
             for at in places]
    return float(np.mean(np.array(above) < CLEAR))


def _added(loop: Loop, rows: int, low: bool, halves: bool) -> np.ndarray:
    """The loop with one of its own hits at free places.

    The places are the same in every bar. One that already has a hit is left
    as it is, and so is one that the change halfway made silent. A row of places
    is used only with a hit that the sound does not cover at most of them.
    """
    starts, ends, level = _spans(loop)
    bars, step = loop.steps // 16, loop.step
    grid = starts / step
    if np.mean(np.abs(grid - np.round(grid)) < 0.25) < 0.6:
        raise Unfit("its hits are not on the sixteenth notes, so no regular hits can be added")

    def taken(at: float) -> bool:
        away = np.abs(starts - at)
        return bool(np.minimum(away, len(loop.data) - away).min() < 0.35 * step)

    def silenced(at: int) -> bool:
        half = len(loop.data) // 2
        here, there = (loop.power[min(a + step, len(loop.data))] - loop.power[a] for a in (at, (at + half) % (2 * half)))
        return halves and here < 0.1 * there

    free = [row for row in PLACES
            if np.mean([taken((16 * b + p) * step) for b in range(bars) for p in row]) <= 0.35]
    if not free:
        raise Unfit("it has no free places for more hits")
    strong = float(np.quantile(level, 0.8))
    # A bright hit is heard between the others without covering them. A bass repeats a strong note.
    change = np.concatenate([[0.0], np.cumsum(np.mean(np.diff(loop.data, axis=0, prepend=0) ** 2, axis=1))])

    def bright(i: int) -> float:
        a, b = starts[i], min(starts[i] + step, len(loop.data))
        return (change[b] - change[a]) / (loop.power[b] - loop.power[a] + 1e-20)

    def cut(i: int, size: int) -> np.ndarray:
        piece = loop.part(starts[i] - loop.edge, min(size, ends[i] - starts[i])).copy()
        piece[: loop.edge] *= np.linspace(0, 1, loop.edge)[:, None]
        tail = len(piece) // 2
        piece[-tail:] *= np.cos(np.linspace(0, np.pi / 2, tail))[:, None] ** 2
        return piece * 10 ** ((strong - BELOW - level[i]) / 20)

    out, used, long_enough = loop.data.copy(), 0, False
    for row in free:
        size = step if all(p % 1 == 0 for p in row) else step // 2
        choice = [i for i in range(len(starts)) if ends[i] - starts[i] >= 0.8 * size and level[i] > strong - 15
                  and starts[i] >= loop.edge]
        long_enough |= bool(choice)
        at = [round((16 * b + p) * step) for b in range(bars) for p in row]
        at = [a - loop.edge for a in at if not taken(a) and not silenced(a)]
        if not at:
            continue
        for i in sorted(choice, key=(lambda i: level[i]) if low else bright, reverse=True)[:PIECES]:
            piece = cut(i, size)
            if _covered(piece, loop, at) <= COVERED:
                for a in at:
                    part = piece[: len(out) - a]
                    out[a : a + len(part)] += part
                used += 1
                break
        if used == rows:
            break
    if not long_enough:
        raise Unfit("none of its hits is long enough to be added")
    if not used:
        raise Unfit("its own sound would cover the added hits")
    return out


# ── Tone, level and joins ───────────────────────────────────────


def _softer(data: np.ndarray, rate: int, amount: float) -> np.ndarray:
    """The bright half of the sound becomes weaker, by up to 20 decibels at an ``amount`` of 1.

    It is lowered and not cut off, because the sound would otherwise become another one.
    """
    hz = fft.rfftfreq(len(data), 1 / rate)
    share = np.cumsum(np.sum(np.abs(fft.rfft(data.T.astype(np.float32), axis=1)) ** 2, axis=0, dtype=float) * hz)  # high sounds have less power
    corner = max(80.0, float(hz[np.searchsorted(share, 0.4 * share[-1])]))
    least = 10 ** (-amount)

    def gain(f):
        x = (f / corner) ** 4
        return np.sqrt((1 + least**2 * x) / (1 + x))
    return filter_loop(data, rate, gain, 0.1)


def _limited(data: np.ndarray) -> np.ndarray:
    """Peaks above the limit of the kit are rounded, and all others stay."""
    knee, size = 0.7 * PEAK, np.abs(data)
    round_ = knee + (PEAK - knee) * np.tanh((size - knee) / (PEAK - knee))
    return np.where(size > knee, np.sign(data) * round_, data)


def _joined(data: np.ndarray, normal: np.ndarray, rate: int, bar: int) -> np.ndarray:
    """The version, which is equal to the normal sound at every bar line."""
    at = np.arange(len(data)) % bar
    away = np.minimum(at, bar - 1 - at) / (JOIN * rate)
    weight = 0.5 - 0.5 * np.cos(np.pi * np.minimum(away, 1))
    return normal + (data - normal) * weight[:, None]


def make(name: str, normal: np.ndarray, rate: int, bar: int, values: dict, strict: bool = False,
         low: bool = False, halves: bool = False, loop: Loop | None = None,
         level: float | None = None) -> np.ndarray:
    """One version of a finished loop. ``strict`` adds no hits, ``low`` is for a bass, and
    ``halves`` says that something changes halfway. ``loop`` and ``level`` (the loudness) are measured if not given."""
    v, loop = {k: float(x) for k, x in values.items()}, loop or Loop(normal, rate, bar)
    if name == "calm":
        out = _softer(_leave_out(loop, v["leave_out"], strict, halves), rate, v["softness"])
    else:
        out = harsher(normal, rate, v["harshness"])
        if not strict and v["add"] >= 1:
            # Hits are added after this, because harshness raises bright ones up to the level of the accents.
            harsh = Loop(out, rate, bar)
            harsh._hits = loop.hits  # the times are the same
            out = _added(harsh, int(v["add"]), low, halves)
    wanted = (loudness(normal, rate) if level is None else level) + LEVEL[name]
    for _ in range(3):  # rounding the peaks makes the sound a little quieter
        louder = out * 10 ** ((wanted - loudness(out, rate)) / 20)
        out = _limited(louder)
        if np.array_equal(out, louder):
            break
    return _joined(out, normal, rate, bar)


# ── Checking ────────────────────────────────────────────────────


def describe(loop: Loop) -> dict[str, float]:
    """What a person should hear as different, in numbers."""
    data, rate = loop.data, loop.rate
    power = np.sum(np.abs(fft.rfft(data.T.astype(np.float32), axis=1)) ** 2, axis=0, dtype=float)
    hz = fft.rfftfreq(len(data), 1 / rate)
    sharp = power[(hz > 2000) & (hz < 9000)].sum() / power.sum()
    return {"hits_per_bar": round(len(loop.hits) * 16 / loop.steps, 2),
            "brightness": round(float((power * hz).sum() / power.sum()), 1),
            "sharpness": round(float(10 * np.log10(sharp + 1e-9)), 2),
            "loudness": round(loudness(data, rate), 2), "peak": round(float(np.abs(data).max()), 4)}


def _nearest(features: np.ndarray, others: list[np.ndarray]) -> float:
    """The distance to the most similar other sound, as the kit measures it when it chooses a varied set."""
    return min((float(np.linalg.norm(features - o)) for o in others if len(o) == len(features)), default=np.inf)


def _check(name: str, now: dict, before: dict, strict: bool) -> None:
    """Whether a version differs in the right direction."""
    hits = now["hits_per_bar"] / max(before["hits_per_bar"], 1e-9)
    bright, louder = now["brightness"] / before["brightness"], now["loudness"] - before["loudness"]
    sharper = now["sharpness"] - before["sharpness"]
    if now["peak"] > PEAK + 1e-4:
        raise Unfit("its peaks are too high")
    if name == "calm":
        wrong = (hits > FEWER and "it hardly has fewer hits" or bright > 0.9 and "it is hardly softer"
                 or not -5 <= louder <= 0 and "its loudness does not fit")
    else:
        wrong = (not strict and hits < 1.15 and "it hardly has more hits"
                 or (bright < 1.1 or sharper < 1) and "it is hardly harsher"
                 or not 0 <= louder <= 5 and "its loudness does not fit")
    if wrong:
        raise Unfit(wrong)


def find(normal: np.ndarray, recipe: Recipe, rate: int, bar: int, strict: bool, low: bool,
         features: np.ndarray, others: list[np.ndarray]) -> dict[str, tuple[np.ndarray, dict, dict]]:
    """Both versions of a sound: the sound, its settings and its measurements.

    ``features`` describe the normal sound, and ``others`` the other sounds of the
    kit (:class:`ession.kit.choose.Measured`). A version must be nearest to its own. Raises
    :class:`Unfit` with the reason if one of the versions does not fit.
    """
    loop, own, halves = Loop(normal, rate, bar), outline(normal, rate, bar), "halfway" in recipe.values
    try:  # this is quick, and many sounds end here
        _leave_out(loop, min(v["leave_out"] for v in TRIES["calm"]), strict, halves)
    except Unfit as err:
        raise Unfit(f"calm: {err}") from err
    level = loudness(normal, rate)  # exact, so that the same settings give the same version later
    before, half, out = describe(loop), 8 * recipe.bars, {}
    changed = difference(own[:, :half], own[:, half:]) if halves else 0.0
    for name in NAMES:
        reason = ""
        for values in TRIES[name]:
            try:
                data = make(name, normal, rate, bar, values, strict, low, halves, loop, level)
                lines = outline(data, rate, bar)  # the quick comparisons come first
                size = difference(own, lines)
                if size < SMALLEST:
                    raise Unfit("the difference is too small to be heard")
                if halves and not 0.5 * changed <= difference(lines[:, :half], lines[:, half:]) <= 2 * changed + 1:
                    raise Unfit("the change halfway does not stay the same")
                found = measure({"": data}, recipe, rate, bar, {})
                if found.problem:
                    raise Unfit(found.problem)
                if low and found.low < BASS_LOW:
                    raise Unfit("it is not low enough for a bass")
                if np.linalg.norm(found.features - features) >= _nearest(found.features, others):
                    raise Unfit("it is nearer to another sound than to its own")
                now = describe(Loop(data, rate, bar))
                _check(name, now, before, strict)
            except Unfit as err:
                reason = reason or str(err)
                continue
            out[name] = data, values, {**now, "difference": round(size, 2)}
            break
        else:
            raise Unfit(f"{name}: {reason}")
    return out


def order(sounds: list[tuple[int, Recipe, float]], structure: list[str]) -> list[int]:
    """The sounds that can have versions, the best first, spread over groups and recordings.

    Each sound is given with its number and its pulse (:class:`ession.kit.choose.Measured`).
    The rhythm of a structural recording counts as clear.
    """
    left = {i: (r, 1.0 if r.sources[0] in structure else pulse) for i, r, pulse in sounds
            if r.group in GROUPS and r.maker not in UNSUITABLE}
    left = {i: x for i, x in left.items() if x[1] >= 0.3}
    groups, used, out = dict.fromkeys(GROUPS, 0), {}, []
    while left:
        def worth(i: int) -> tuple:
            recipe, pulse = left[i]
            return -groups[recipe.group], -sum(used.get(s, 0) for s in recipe.sources) / len(recipe.sources), pulse, -i
        best = max(left, key=worth)
        recipe, _ = left.pop(best)
        groups[recipe.group] += 1
        for s in recipe.sources:
            used[s] = used.get(s, 0) + 1
        out.append(best)
    return out
