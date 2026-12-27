"""Turn neural statistics into loops made from one recording.

Every mapping takes the same ``shuffle`` setting (see
:func:`ession.neuro.statistics.shuffled`). Whatever a mapping learns from the
data, such as which neurons form a voice, is learned from real trials that are
not played. It is the same for every shuffle amount. The number of
hits in a bar is also the same wherever a mapping sets it, so the only thing
that shuffling can change is how the hits are organized.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ession.looplab.cutting import EDGE_SECONDS, PieceSet
from ession.looplab.effects import Destruction, place
from ession.looplab.ordering import (
    STEPS_PER_BAR, Chooser, Event, Grid, OrderSettings, arrange, usable,
)
from ession.looplab.render import PEAK
from ession.looplab.treatment import TreatSettings, treat
from ession.neuro.snippets import CACHE, Trials, load
from ession.neuro.statistics import (
    along_track, fit_components, fit_scale, groups_by_peak, rates, shuffled,
)


@dataclass
class Plan:
    """What to play, before any sound is made."""

    events: list[Event]
    grid: Grid
    labels: np.ndarray
    """The kind of trial behind each bar."""
    hits: np.ndarray
    """True where something plays: ``(bar, voice or piece, step)``."""
    destruction: np.ndarray | None = None
    """Amount from 0 to 1 for every beat."""
    density: np.ndarray | None = None
    fit: str = "whole"


def divide(trials: Trials, form: str, average: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Choose the trials behind each bar, and the trials to learn from.

    ``form`` has one letter per bar. ``A`` stands for the first kind of
    trial, ``B`` for the second, and so on. Returns ``(bar, average)`` trial
    numbers, and the trials that are never played.
    """
    kinds = np.unique(trials.labels)
    rng = np.random.default_rng([seed, 5])
    played = np.zeros((len(form), average), int)
    rest = []
    if not form or not set(form) <= set("ABCDEFGH"[: len(kinds)]):
        raise ValueError(f"The form may only use the letters {'ABCDEFGH'[: len(kinds)]}")
    for i, kind in enumerate(kinds):
        bars = [b for b, letter in enumerate(form) if letter == "ABCDEFGH"[i]]
        own = rng.permutation(np.flatnonzero(trials.labels == kind))
        need = len(bars) * average
        if need > len(own) // 2:
            raise ValueError(
                f"{need} trials of kind {kind} are needed, and at least as many more to learn "
                f"from, but there are only {len(own)}. Use a shorter form or a lower average."
            )
        played[bars] = own[:need].reshape(len(bars), average)
        rest.append(own[need:])
    return played, np.concatenate(rest)


def strongest(activity: np.ndarray, hits: int, luck: float, rng: np.random.Generator) -> np.ndarray:
    """The ``hits`` steps to play, strongest first.

    With ``luck`` 0 these are the steps with the highest activity. Otherwise
    random numbers are added first (from a Gumbel distribution). A step is
    then drawn with a chance that grows as ``exp(activity / luck)``, and no
    step is drawn twice.
    """
    noise = rng.gumbel(size=len(activity))
    return np.argsort(-(activity + luck * noise), kind="stable")[:hits]


def rate_loop(
    trials: Trials, pieces: PieceSet, step: int, form: str = "AAABAAAC", shuffle: float = 0.0,
    voices: int = 3, hits: int = 4, luck: float = 0.0, average: int = 1, smooth: float = 0.6,
    seed: int = 0,
) -> Plan:
    """One trial (or the average of a few) per bar; firing rate sets the
    chance of a hit.

    The neurons form ``voices`` groups by the time at which they usually
    peak. In every bar, each voice plays ``hits`` of the 16 steps, and prefers
    those in which its neurons fire more than usual. ``step`` is the length
    of a sixteenth note in samples.

    The groups are found from the average over all kinds of trial, so this
    works best if the kinds share most of their timing, as reaches do.
    """
    if not 1 <= hits <= STEPS_PER_BAR:
        raise ValueError(f"hits must be between 1 and {STEPS_PER_BAR}")
    played, rest = divide(trials, form, average, seed)
    learned = rates(trials, STEPS_PER_BAR, smooth)[rest].mean(axis=0)
    scale = fit_scale(learned)
    groups = groups_by_peak(learned, scale.active, voices)
    now = scale(rates(shuffled(trials, shuffle, seed), STEPS_PER_BAR, smooth)[played].mean(axis=1))
    activity = np.stack([now[:, :, g].mean(axis=2) for g in groups], axis=1)
    activity = activity / activity_spread(scale(learned), groups)[None, :, None]

    sounds = [
        sorted(g, key=lambda i: -pieces.pieces[i].level_db)
        for g in Chooser(pieces, usable(pieces)).split(voices)
    ]
    grid, events = Grid(step, len(form)), []
    pattern = np.zeros((len(form), voices, STEPS_PER_BAR), bool)
    for bar in range(len(form)):
        for voice in range(voices):
            rng = np.random.default_rng([seed, 6, bar, voice])
            for rank, k in enumerate(strongest(activity[bar, voice], hits, luck, rng)):
                pattern[bar, voice, k] = True
                # The strongest step gets the loudest piece of the voice.
                piece = sounds[voice][min(rank // 2, len(sounds[voice]) - 1)]
                start = (bar * STEPS_PER_BAR + int(k)) * step
                events.append(Event(start, step, piece, 1.0 - 0.4 * rank / hits, voice))
    return Plan(events, grid, np.array(list(form)), pattern)


def activity_spread(z: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """How much the activity of each group usually varies over a trial."""
    return np.array([z[:, g].mean(axis=1).std() for g in groups]) + 1e-9


def sequence_loop(
    trials: Trials, pieces: PieceSet, step: int, form: str = "AAABAAAB", shuffle: float = 0.0,
    sounds: int = 8, hits: int = 12, average: int = 1, smooth: float = 0.8, seed: int = 0,
) -> Plan:
    """The order in which neurons fire becomes the order of the pieces.

    Each kind of trial is divided into ``sounds`` stages, and every stage gets
    a piece. Neighbouring stages get pieces that sound alike. At every step,
    the spikes of all neurons are compared with their average rates in each
    stage, and the piece of the most likely stage plays. (The comparison
    assumes that spikes are independent and follow a Poisson distribution,
    the usual simple model of spike counts.) Each stage is judged against its
    own average over the bar. Otherwise shuffled data, which resembles the
    average of all stages, would always give the one stage closest to that
    average, and would sound more regular than the real data. The ``hits``
    steps of a bar in which the likeliest stage is clearest are played, each
    until the next one.
    """
    if not 1 <= hits <= STEPS_PER_BAR:
        raise ValueError(f"hits must be between 1 and {STEPS_PER_BAR}")
    played, rest = divide(trials, form, average, seed)
    if not 2 <= sounds <= STEPS_PER_BAR:
        raise ValueError(f"sounds must be between 2 and {STEPS_PER_BAR}")
    kinds = np.unique(trials.labels)
    real = rates(trials, STEPS_PER_BAR, smooth)
    stages = np.concatenate([
        np.stack([part.mean(axis=0) for part in np.array_split(
            real[rest[trials.labels[rest] == kind]].mean(axis=0), sounds)])
        for kind in kinds
    ]) + 0.1  # a rate of zero would rule a stage out because of one stray spike
    line = Chooser(pieces, usable(pieces)).line()
    chosen = [line[i] for i in
              np.linspace(0, len(line) - 1, len(stages)).round().astype(int)]

    moved = shuffled(trials, shuffle, seed)
    # Counts, not smoothed rates: the Poisson model needs whole spikes.
    seconds = trials.seconds[played][:, :, None, None] / STEPS_PER_BAR
    counts = (rates(moved, STEPS_PER_BAR)[played] * seconds).sum(axis=1)
    time = seconds.sum(axis=1)
    fit = counts @ np.log(stages).T - time * stages.sum(axis=1)

    grid, events = Grid(step, len(form)), []
    pattern = np.zeros((len(form), len(stages), STEPS_PER_BAR), bool)
    for bar in range(len(form)):
        # First which kind of trial this is, judged over the whole bar.
        by_kind = fit[bar].reshape(STEPS_PER_BAR, len(kinds), sounds)
        kind = int(np.argmax(by_kind.max(axis=2).sum(axis=0)))
        own = by_kind[:, kind] - by_kind[:, kind].mean(axis=0)
        winner = kind * sounds + np.argmax(own, axis=1)
        ranked = np.sort(own, axis=1)
        clear = np.sort(np.argsort(ranked[:, -2] - ranked[:, -1], kind="stable")[:hits])
        for k, after in zip(clear, [*clear[1:], STEPS_PER_BAR]):
            pattern[bar, winner[k], k] = True
            start = (bar * STEPS_PER_BAR + int(k)) * step
            events.append(Event(start, int(after - k) * step, chosen[winner[k]]))
    return Plan(events, grid, np.array(list(form)), pattern, fit="cut")


def trajectory_loop(
    trials: Trials, pieces: PieceSet, step: int, bars: int = 8, kind: str = "A",
    shuffle: float = 0.0, destruction: tuple[float, float] = (0.0, 0.8),
    density: tuple[float, float] = (0.25, 1.0), seed: int = 0,
) -> Plan:
    """One average trial is stretched over the whole loop and steers it.

    The pieces play in the order and rhythm of the recording. The first
    principal component sets the destruction in every beat, and the second one
    the density: the share of the hits that is kept. The loudest hits of each
    bar are kept longest. Both numbers are ranges ``(low, high)``.
    """
    beats = bars * 4
    kinds = np.unique(trials.labels)
    own = kinds["ABCDEFGH".index(kind)]
    learn = np.zeros(len(trials), bool)
    for name in kinds:  # learn from one half of the trials and play the other
        learn[np.flatnonzero(trials.labels == name)[::2]] = True
    smooth = beats / 32
    real = rates(trials, beats, smooth)
    parts = fit_components(np.stack([real[learn & (trials.labels == n)].mean(axis=0)
                                     for n in kinds]))
    play = ~learn & (trials.labels == own)
    path = parts(rates(shuffled(trials, shuffle, seed), beats, smooth)[play].mean(axis=0))
    known = parts(real[learn & (trials.labels == own)].mean(axis=0))
    low, high = known.min(axis=0), known.max(axis=0)
    level = np.clip((path - low) / (high - low), 0, 1)
    harsh = destruction[0] + (destruction[1] - destruction[0]) * level[:, 0]
    dense = density[0] + (density[1] - density[0]) * level[:, 1]

    grid = Grid(step, bars)
    base = arrange(pieces, pieces, OrderSettings(), grid, seed=seed)
    events = []
    pattern = np.zeros((bars, 1, STEPS_PER_BAR), bool)
    for bar in range(bars):
        own_events = [e for e in base if int(e.start // (STEPS_PER_BAR * step)) == bar]
        own_events.sort(key=lambda e: -pieces.pieces[e.piece].level_db)
        for rank, e in enumerate(own_events):
            if rank / len(own_events) < dense[min(int(e.start // (4 * step)), beats - 1)]:
                events.append(e)
                pattern[bar, 0, min(int(e.start / step) % STEPS_PER_BAR, 15)] = True
    return Plan(events, grid, np.array([own] * bars), pattern, harsh, dense)


def render(plan: Plan, pieces: PieceSet) -> np.ndarray:
    """The sound of a plan, ``(samples, 2)``, as a seamless loop."""
    sr = pieces.material.sample_rate
    edge = int(EDGE_SECONDS * sr)
    out = np.zeros((plan.grid.length, 2))
    settings = TreatSettings(fit=plan.fit)
    for e in plan.events:
        sound, lead = treat(pieces.raw(e.piece), sr, settings, {}, max(8, int(round(e.length))),
                            plan.grid.step, pieces.fade, edge)
        place(out, sound, int(round(e.start)) - lead, e.gain)
    if plan.destruction is not None:
        beats = [4 * plan.grid.step * i for i in range(len(plan.destruction))]
        out = Destruction(plan.destruction, sr, resonance_hz=110.0)(out, beats)
    peak = np.abs(out).max()
    return out * (PEAK / peak) if peak > 0 else out


MAPPINGS = {
    "reach": "Motor cortex: one arm movement per bar, firing rates choose the hits",
    "trajectory": "Motor cortex: one average movement steers destruction and density",
    "sequence": "Hippocampus: one run along the track per bar, firing order picks the pieces",
    "theta": "Hippocampus: the theta rhythm, slowed down to one cycle per bar",
}


def make(mapping: str, pieces: PieceSet, step: int, shuffle: float = 0.0, seed: int = 0,
         cache: Path = CACHE, **settings) -> Plan:
    """Plan a loop from the stored neural data. ``settings`` go to the mapping."""
    if mapping == "reach":
        return rate_loop(load("reach", cache), pieces, step, shuffle=shuffle, seed=seed, **settings)
    if mapping == "trajectory":
        return trajectory_loop(load("reach", cache), pieces, step, shuffle=shuffle, seed=seed,
                               **settings)
    if mapping == "sequence":
        return sequence_loop(along_track(load("lap", cache)), pieces, step, shuffle=shuffle,
                             seed=seed, **settings)
    if mapping == "theta":
        cycles = load("theta", cache)
        cycles.labels = np.full(len(cycles), "cycle")  # the direction does not matter here
        # One cycle holds only about 65 spikes, so many are averaged for a bar.
        settings = {"form": "A" * 8, "average": 75, "voices": 2, **settings}
        return rate_loop(cycles, pieces, step, shuffle=shuffle, seed=seed, **settings)
    raise ValueError(f"Unknown mapping {mapping!r}; use one of {tuple(MAPPINGS)}")
