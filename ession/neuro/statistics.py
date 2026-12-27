"""Find what repeats in the spikes of many neurons.

One neuron in one trial looks nearly random. Three things are steadier: the
average over neurons that behave alike, the average over trials, and the few
patterns that the whole population shares (its principal components).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ession.neuro.snippets import Trials


def shuffled(trials: Trials, amount: float, seed: int = 0) -> Trials:
    """Move a share ``amount`` of the spikes to random times in their trial.

    0 returns the real data and 1 moves every spike. Each neuron keeps its
    exact number of spikes in every trial, so its average rate and the
    differences between trials stay. What is lost is *when* in the trial
    the neurons fire, and so also their order and the pauses between spikes.
    A larger amount moves the same spikes as a smaller one, and more.
    """
    if not 0 <= amount <= 1:
        raise ValueError("The shuffle amount must be between 0 and 1")
    rng = np.random.default_rng([seed, 77])
    chance, place = rng.random((2, len(trials.phase)))
    return replace(trials, phase=np.where(chance < amount, place, trials.phase))


def rates(trials: Trials, steps: int, smooth: float = 0.0) -> np.ndarray:
    """Spikes per second, as an array ``(trial, step, neuron)``.

    ``smooth`` is the width (standard deviation) of a Gaussian average over
    neighbouring steps, counted in steps.
    """
    shape = (len(trials), steps, trials.neurons)
    step = np.minimum((trials.phase * steps).astype(int), steps - 1)
    index = np.ravel_multi_index((trials.trial, step, trials.neuron), shape)
    counts = np.bincount(index, minlength=int(np.prod(shape))).reshape(shape)
    out = counts * steps / trials.seconds[:, None, None]
    return gaussian_filter1d(out, smooth, axis=1, mode="nearest") if smooth else out


def along_track(laps: Trials, longest: float = 4.0) -> Trials:
    """Measure the phase of each run by distance covered instead of time.

    The rat does not always run equally fast, so the same time after the
    start is not the same place. Runs of more than ``longest`` seconds, in
    which the rat stopped, are left out.
    """
    position = laps.extra["position"]
    covered = np.maximum.accumulate(np.abs(position - position[:, :1]), axis=1)
    # A tiny slope keeps the distance growing while the rat stands still.
    covered = covered / covered[:, -1:] + np.linspace(0, 1e-6, position.shape[1])
    covered /= covered[:, -1:]
    keep = laps.seconds <= longest
    number = np.cumsum(keep) - 1
    inside = keep[laps.trial]
    trial, at = laps.trial[inside], laps.phase[inside] * (position.shape[1] - 1)
    low = np.minimum(at.astype(int), position.shape[1] - 2)
    a, b = covered[trial, low], covered[trial, low + 1]
    return replace(
        laps, neuron=laps.neuron[inside], trial=number[trial],
        phase=np.minimum(a + (at - low) * (b - a), np.nextafter(1.0, 0.0)),
        labels=laps.labels[keep], seconds=laps.seconds[keep],
        extra={**laps.extra, "position": position[keep]},
    )


@dataclass
class Scale:
    """The average and spread of each neuron, measured on real data only.

    Real and shuffled data must be scaled with the same numbers. If each were
    scaled to its own range, the shuffled data would be blown up until its
    chance variations looked like structure.
    """

    mean: np.ndarray
    spread: np.ndarray
    active: np.ndarray
    """Neurons with at least ``MIN_RATE`` spikes per second."""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.spread


MIN_RATE = 0.5


def fit_scale(average: np.ndarray) -> Scale:
    """``average`` is ``(step, neuron)``, averaged over trials."""
    mean = average.mean(axis=0)
    # One spike per second is added so that quiet neurons do not dominate.
    return Scale(mean, average.std(axis=0) + 1.0, mean >= MIN_RATE)


def groups_by_peak(average: np.ndarray, use: np.ndarray, count: int) -> list[np.ndarray]:
    """Neurons in ``count`` groups of equal size, ordered by when they peak."""
    neurons = np.flatnonzero(use)
    if len(neurons) < count:
        raise ValueError(f"Only {len(neurons)} neurons are usable, for {count} groups")
    order = neurons[np.argsort(np.argmax(average[:, neurons], axis=0), kind="stable")]
    return np.array_split(order, count)


@dataclass
class Components:
    """Principal components: the patterns across neurons that explain most
    of the changes of the average rates over time."""

    scale: Scale
    axes: np.ndarray
    explained: np.ndarray
    """The share of the variance that each component explains."""

    def __call__(self, average: np.ndarray) -> np.ndarray:
        """Positions ``(..., component)`` of rates ``(..., neuron)``."""
        return self.scale(average)[..., self.scale.active] @ self.axes.T


def fit_components(averages: np.ndarray, count: int = 3) -> Components:
    """``averages`` is ``(label, step, neuron)``, averaged over trials."""
    flat = averages.reshape(-1, averages.shape[-1])
    scale = fit_scale(flat)
    z = scale(flat)[:, scale.active]
    _, size, axes = np.linalg.svd(z, full_matrices=False)
    axes = axes[:count]
    path = z @ axes.T
    # The sign of a component is arbitrary. Up is made to mean "further
    # from the average", so that the largest excursion is a peak.
    axes = axes * np.where(np.abs(path.max(axis=0)) >= np.abs(path.min(axis=0)), 1, -1)[:, None]
    return Components(scale, axes, size[:count] ** 2 / np.sum(size**2))


def overlap(hits: np.ndarray, labels: np.ndarray, same: bool = True) -> float:
    """How alike the patterns of two bars are, averaged over pairs of bars.

    ``hits`` is ``(bar, ...)`` of True and False. The value for one pair is
    the number of shared hits divided by the number of places where either
    has a hit: 1 for equal bars, 0 for bars that share nothing. ``same``
    compares bars with the same label, otherwise bars with different ones.
    """
    flat = hits.reshape(len(hits), -1)
    values = []
    for i in range(len(flat)):
        for j in range(i):
            if (labels[i] == labels[j]) == same:
                either = np.sum(flat[i] | flat[j])
                values.append(np.sum(flat[i] & flat[j]) / either if either else 1.0)
    return float(np.mean(values)) if values else float("nan")
