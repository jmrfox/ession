"""Judge whether a recording has a steady tempo at all.

Two tempos are kept apart in the loop lab:

- The **source tempo** belongs to one recording, and a recording may have
  none: a drone, a voice or a field recording often has no steady beat.
- The **project tempo** is the one grid that all results share. It is
  always set.

A recording has one of three kinds of timing:

- **steady:** one exact tempo, as in a drum machine loop,
- **loose:** beats that a person played, whose speed drifts,
- **none:** no beat, as in a drone.

An estimate of the tempo can be computed for any recording with a few
hits, also for hits at random times. :func:`judge` therefore asks whether
the hits really fall on a regular grid. Its answer is only a suggestion:
the person chooses the timing. :func:`track_beats` finds the single beats
of a loose recording.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.fft import next_fast_len

MIN_HITS = 4
"""With fewer hits no tempo is estimated."""

TIMINGS = {
    "auto": "Automatic: use the suggestion",
    "steady": "Steady: one exact tempo",
    "loose": "Loose: a human player, the beats may drift",
    "none": "No tempo",
}
"""How the timing of one recording can be chosen."""

MIN_REGULARITY = 0.5
"""An estimate below this is never trusted, however many hits there are."""

RANDOM_TRIALS = 200
BIN_SECONDS = 0.0025
SLOWEST, FASTEST = 60.0, 200.0
"""Range of tempos that is searched, in beats per minute."""

WINDOW_SECONDS = 5.0
"""Length of the parts that are judged on their own to find a loose beat."""

BEAT_HOP = 256
"""Samples between the moments at which a beat can lie before it is refined."""


@dataclass(frozen=True)
class TempoJudgement:
    """An estimated tempo, and how well the hits fit it."""

    tempo: float
    hits: int
    regularity: float
    """From 0 (the hits are spread evenly between the grid lines) to 1
    (every hit is exactly on a line of the sixteenth-note grid)."""
    needed: float
    """The regularity that only 1 in 100 sets of random hits would reach."""
    regular_parts: float = 0.0
    """Share of parts of 5 seconds that are regular when judged alone. It
    is high if a beat is there but its speed drifts."""

    @property
    def trusted(self) -> bool:
        return self.regularity >= max(self.needed, MIN_REGULARITY)

    @property
    def timing(self) -> str:
        """The suggested timing (:data:`TIMINGS`)."""
        return "steady" if self.trusted else "loose" if self.regular_parts >= 0.5 else "none"

    def text(self) -> str:
        """The judgement in one or two sentences."""
        limit = max(self.needed, MIN_REGULARITY)
        out = (
            f"Measured tempo: {self.tempo:.2f} BPM, from {self.hits} hits. On a scale from 0 to 1, "
            f"the hits fit one regular grid with {self.regularity:.2f}, and {limit:.2f} is needed "
            "to rule out chance. "
        )
        return out + {
            "steady": "Suggestion: steady. The tempo can still be half or twice the one you hear.",
            "loose": f"But {self.regular_parts:.0%} of the parts of {WINDOW_SECONDS:g} seconds are "
                     "regular on their own. Suggestion: loose, with beats that drift.",
            "none": "Suggestion: no tempo.",
        }[self.timing]


def regularity(seconds: np.ndarray, tempo: float) -> float:
    """How well moments fit a grid of sixteenth notes that may start anywhere.

    Each moment becomes an angle: its place between two grid lines, as part
    of a full turn. The result is the length of the average of these
    directions. It is 1 if all are equal, and near 0 if they are spread out.
    """
    turns = np.asarray(seconds) * tempo / 15.0
    return float(np.abs(np.exp(2j * np.pi * turns).mean()))


def _best_fits(rows: np.ndarray, duration: float) -> np.ndarray:
    """The best regularity over all tempos in the range, for each row of moments."""
    size = next_fast_len(2 * int(np.ceil(duration / BIN_SECONDS) + 1), real=True)
    lines = np.fft.rfftfreq(size, BIN_SECONDS)
    searched = (lines >= SLOWEST / 15) & (lines <= FASTEST / 15)
    best = []
    for row in rows:
        train = np.bincount((row / BIN_SECONDS).astype(int), minlength=size)[:size]
        found = np.abs(np.fft.rfft(train))[searched]
        best.append(found.max() / len(row) if len(found) else 1.0)
    return np.array(best)


@lru_cache(maxsize=256)
def _random_level(count: int, duration: float, gap: float) -> float:
    """The regularity that 99 of 100 sets of random moments stay below, even
    if the best of all tempos in the range is chosen for each set.

    The moments are at least ``gap`` seconds apart, like real hits.
    """
    rng = np.random.default_rng(0)  # the same recording is always judged the same way
    free = max(duration - gap * (count - 1), 0.01 * duration)
    moments = np.sort(rng.uniform(0, free, (RANDOM_TRIALS, count)), axis=1)
    moments += np.arange(count) * min(gap, duration / count)
    return float(np.quantile(_best_fits(moments, duration + gap), 0.99))


def _regular_parts(seconds: np.ndarray, gap: float) -> float:
    """The share of overlapping parts whose hits are regular on their own."""
    starts = np.arange(0, max(seconds[-1] - WINDOW_SECONDS / 2, 0.1), WINDOW_SECONDS / 2)
    if len(starts) > 24:  # enough to judge a long recording
        starts = np.linspace(0, starts[-1], 24)
    levels: dict[int, float] = {}
    passed = []
    for start in starts:
        part = seconds[(seconds >= start) & (seconds < start + WINDOW_SECONDS)] - start
        if len(part) < 6:
            passed.append(False)
            continue
        if len(part) not in levels:
            levels[len(part)] = max(_random_level(len(part), WINDOW_SECONDS, gap), MIN_REGULARITY)
        passed.append(_best_fits(part[None], WINDOW_SECONDS)[0] >= levels[len(part)])
    return float(np.mean(passed))


def judge(seconds: np.ndarray, tempo: float, gap: float = 0.06) -> TempoJudgement:
    """Judge an estimated tempo from the times of the hits.

    An estimate is a little inexact, which matters in a long recording. A
    tempo within 2 percent that fits the hits clearly better replaces it.
    """
    seconds = np.asarray(seconds, dtype=float)
    seconds = seconds - seconds[0]
    duration = float(max(seconds[-1], 0.1))
    count = max(3, 2 * int(np.ceil(0.02 * tempo / 15 * duration * 10)) + 1)
    near = tempo * np.linspace(0.98, 1.02, min(count, 4001))
    fits = [regularity(seconds, t) for t in near]
    needed, best = _random_level(len(seconds), duration, gap), int(np.argmax(fits))
    out = TempoJudgement(float(tempo), len(seconds), regularity(seconds, tempo), needed)
    if fits[best] > out.regularity + 0.03:
        closer = TempoJudgement(float(near[best]), len(seconds), fits[best], needed)
        out = closer if closer.trusted else out
    return out if out.trusted else replace(out, regular_parts=_regular_parts(seconds, gap))


def smoothed(beats: np.ndarray, tightness: float) -> np.ndarray:
    """Move beats towards a smooth change of speed.

    A straight line through each beat and up to 4 beats on either side says
    where it would lie if the player had kept an even speed there.
    ``tightness`` says how much of the way to that place the beat moves.
    """
    out = beats.astype(float)
    for i, beat in enumerate(beats):
        reach = min(4, i, len(beats) - 1 - i)
        if reach:  # the average of evenly spread neighbours lies on their line
            out[i] = beat + tightness * (beats[i - reach : i + reach + 1].mean() - beat)
    return out


def track_beats(
    strength: np.ndarray, per_second: float, tempo: float, tightness: float
) -> np.ndarray:
    """Find beats whose distance may change slowly. Returns moments (indices).

    ``strength`` says how strongly a sound starts at each moment. Every way
    to place beats gets a score: the sum of the strengths at its beats, less
    a penalty each time the distance from beat to beat changes. The best
    one is found with dynamic programming, which keeps the best score for
    every moment and every distance. ``tightness`` from 0 to 1 sets the
    penalty: at 1 the distance changes slowly, and at 0 it follows every
    change. Distances may lie up to 25 percent from that of ``tempo``. A wider
    range would let the beats change to two thirds of the right tempo.
    """
    n = len(strength)
    middle = 60.0 / tempo * per_second
    gaps = np.arange(max(2, int(middle / 1.25)), int(np.ceil(middle * 1.25)) + 1)
    x = strength / (np.std(strength) + 1e-12)
    penalty = 10.0 * 10.0 ** (3.0 * tightness)
    reach = max(1, int(np.ceil(0.12 * middle)))  # change of distance from beat to beat
    moves = np.arange(-reach, reach + 1)
    before = np.arange(len(gaps))[:, None] + moves[None]  # the previous distance
    inside = (before >= 0) & (before < len(gaps))
    before = np.clip(before, 0, len(gaps) - 1)
    cost = np.where(inside, penalty * np.log2(gaps[:, None] / gaps[before]) ** 2, np.inf)
    # The score of a beat at a moment, if the beat before it lies ``gap`` earlier.
    score = np.zeros((n, len(gaps)))
    origin = np.full((n, len(gaps)), -1, dtype=np.int32)
    rows = np.arange(len(gaps))
    for t in range(n):
        earlier = t - gaps
        ok = earlier >= 0
        options = score[np.maximum(earlier, 0)[:, None], before] - cost
        best = options.argmax(axis=1)
        score[t] = x[t] + np.where(ok, options[rows, best], 0.0)
        origin[t] = np.where(ok, before[rows, best], -1)
    tail = score[max(0, n - int(gaps[-1])):]
    t, g = np.unravel_index(int(tail.argmax()), tail.shape)
    t += n - len(tail)
    beats = [int(t)]
    while origin[t, g] >= 0:
        t, g = t - gaps[g], origin[t, g]
        beats.append(int(t))
    return np.array(beats[::-1])
