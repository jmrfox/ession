"""Pitch and harshness of a finished sound, for the page on which a person changes the sounds of a kit.

These two work on the finished tracks, so every kind of sound has them, and a
new value does not need a new rendering. A recipe asks for them with ``finish``
in its values. Recipes without it, which are all that :func:`ession.kit.make_kit`
plans, are not touched.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
from scipy import fft

from ession.kit.bench import Bench
from ession.kit.recipes import Recipe
from ession.looplab.mixing import _flattened, set_harshness
from ession.looplab.treatment import stretched

AROUND = 0.5
"""Seconds of the loop that are added on both sides while its pitch is moved."""

JOIN = 0.02
"""Seconds at the end that go over into the sound before the start, so that the loop still joins."""


def moved(data: np.ndarray, rate: int, semitones: float) -> np.ndarray:
    """A loop at another pitch, with the same length and the same times."""
    if not semitones:
        return data
    if data.shape[1] == 2 and np.array_equal(data[:, 0], data[:, 1]):  # one channel is enough
        return np.repeat(moved(data[:, :1], rate, semitones), 2, axis=1)
    side = min(len(data), round(AROUND * rate))
    longer = np.take(data, np.arange(-side, len(data) + side), axis=0, mode="wrap")
    found = stretched(longer, rate, 1.0, semitones)
    out, size = found[side : side + len(data)].copy(), round(JOIN * rate)
    weight = np.linspace(0, 1, size)[:, None]
    out[-size:] = out[-size:] * (1 - weight) + found[side - size : side] * weight
    return out


def harsher(data: np.ndarray, rate: int, amount: float) -> np.ndarray:
    """A finished track, harsher (up to 1) or softer (down to -1).

    :func:`set_harshness` keeps everything below 200 hertz clean, so it would hardly
    change a bass. The peaks of a low sound are therefore flattened first.
    """
    if amount > 0 and data.any():
        power = np.sum(np.abs(fft.rfft(data, axis=0)) ** 2, axis=1)
        if power[fft.rfftfreq(len(data), 1 / rate) < 200].sum() > 0.5 * power.sum():
            data = _flattened(data * 10 ** (24 * amount / 20) / np.abs(data).max())
    return set_harshness(data, rate, amount)


def finished(bench: Bench, recipe: Recipe, make: Callable[[Bench, Recipe], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """The tracks of a recipe, with the pitch and the harshness that ``finish`` asks for."""
    wanted = recipe.values.get("finish")
    if not wanted:
        return make(bench, recipe)
    rest = {k: v for k, v in recipe.as_dict().items() if k != "title"}
    rest["values"] = {k: v for k, v in recipe.values.items() if k not in ("finish", "halfway")}
    tracks = bench.keep(("before the finish", json.dumps(rest)), lambda: make(bench, recipe))
    return {name: harsher(moved(data, bench.rate, float(wanted.get("pitch", 0))), bench.rate,
                          float(wanted.get("harshness", 0)))
            for name, data in tracks.items()}
