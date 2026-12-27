"""Fetch two small excerpts of neural recordings and keep them on disk.

Both excerpts are stored as a :class:`Trials` table: one row per spike,
with the neuron, the trial, and the **phase**, which is where in the trial
the spike fell, from 0 (start) to 1 (end). A *spike* is the short electrical
pulse with which a neuron signals. A *trial* is one repetition of something:
one reach of the arm, one run along the track, or one cycle of a brain rhythm.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from ession.neuro.remote import Budget, open_nwb

CACHE = Path(".cache/neuro")
"""Git ignores this folder."""
LEDGER = CACHE / "transferred.jsonl"

MOTOR = {
    "archive": "dandi", "dandiset": "000128", "version": "0.220113.0400",
    "path": "sub-Jenkins/sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb",
    "license": "CC-BY-4.0",
    "citation": "Churchland, Mark; Kaufman, Matthew (2022) MC_Maze: macaque primary motor "
    "and dorsal premotor cortex spiking activity during delayed reaching (Version "
    "0.220113.0400) [Data set]. DANDI archive. "
    "https://doi.org/10.48324/dandi.000128/0.220113.0400",
}
HIPPOCAMPUS = {
    "archive": "dandi", "dandiset": "000044", "version": "0.261106.0236",
    "path": "sub-Achilles/sub-Achilles_ses-Achilles-10252013_behavior+ecephys.nwb",
    "license": "CC-BY-4.0",
    "citation": "Grosmark, Andres D.; Buzsáki, György (2026) Diversity in neural firing "
    "dynamics supports both rigid and learned hippocampal sequences (Version "
    "0.261106.0236) [Data set]. DANDI Archive. "
    "https://doi.org/10.48324/dandi.000044/0.261106.0236",
}

REACH_WINDOW = (-0.7, 0.9)
"""Seconds before and after the start of the movement."""
THETA_BAND = (6.0, 11.0)
"""Theta is a rhythm of 6 to 11 cycles per second in a running rat."""


@dataclass
class Trials:
    """Spikes of many neurons in many trials. One array entry per spike."""

    neuron: np.ndarray
    trial: np.ndarray
    phase: np.ndarray
    labels: np.ndarray
    """The kind of each trial, such as the reach that was made."""
    neurons: int
    seconds: np.ndarray
    """The length of each trial."""
    extra: dict[str, np.ndarray] = field(default_factory=dict)
    """Further measurements, used only for the plots."""
    source: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.labels)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, neuron=self.neuron, trial=self.trial, phase=self.phase, labels=self.labels,
            neurons=self.neurons, seconds=self.seconds,
            **{f"extra_{k}": v for k, v in self.extra.items()},
        )
        path.with_suffix(".json").write_text(
            json.dumps(self.source, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> Trials:
        with np.load(path) as f:
            extra = {k[6:]: f[k] for k in f.files if k.startswith("extra_")}
            main = {k: f[k] for k in ("neuron", "trial", "phase", "labels", "seconds")}
            neurons = int(f["neurons"])
        source = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return cls(**main, neurons=neurons, extra=extra, source=source)


def collect(
    spikes: list[np.ndarray], starts: np.ndarray, stops: np.ndarray, labels: np.ndarray
) -> Trials:
    """Keep the spikes that fall inside the trials. Trials may not overlap.

    ``spikes`` holds the sorted spike times of each neuron in seconds.
    """
    order = np.argsort(starts)
    starts, stops, labels = starts[order], stops[order], labels[order]
    if np.any(starts[1:] < stops[:-1] - 1e-9):
        raise ValueError("The trials overlap.")
    neuron, trial, phase = [], [], []
    for n, times in enumerate(spikes):
        t = np.searchsorted(starts, times, side="right") - 1
        inside = (t >= 0) & (times < stops[np.maximum(t, 0)])
        t, times = t[inside], times[inside]
        neuron.append(np.full(len(t), n, np.int32))
        trial.append(t.astype(np.int32))
        phase.append((times - starts[t]) / (stops[t] - starts[t]))
    phase_all = np.minimum(np.concatenate(phase), np.nextafter(1.0, 0.0))
    return Trials(
        np.concatenate(neuron), np.concatenate(trial), phase_all, labels, len(spikes),
        stops - starts,
    )


def _per_unit(values: np.ndarray, ends: np.ndarray) -> list[np.ndarray]:
    return np.split(values, ends[:-1].astype(int))


def fetch_motor(budget: Budget) -> Trials:
    """Reaches to four targets in four directions, about 20 trials of each."""
    f, remote, record = open_nwb(*(MOTOR[k] for k in ("archive", "dandiset", "version", "path")),
                                 budget)
    table = f["intervals/trials"]
    kind = table["maze_id"][:] * 10 + table["trial_version"][:]
    onset = table["move_onset_time"][:]
    ends = table["target_pos_index"][:].astype(int)
    first = np.r_[0, ends[:-1]]
    target = table["target_pos"][:][first + table["active_target"][:]].astype(float)
    # In each quarter of the plane, take the kind of reach with most trials.
    quarter = (np.arctan2(target[:, 1], target[:, 0]) // (np.pi / 2)).astype(int)
    kinds = []
    for q in np.unique(quarter):
        names, counts = np.unique(kind[quarter == q], return_counts=True)
        kinds.append(names[np.argmax(counts)])
    chosen = np.flatnonzero(np.isin(kind, kinds))
    letters = np.array(["ABCDEFGH"[kinds.index(k)] for k in kind[chosen]])

    units = f["units"]
    spikes = _per_unit(units["spike_times"][:], units["spike_times_index"][:])
    low, high = REACH_WINDOW
    out = collect(spikes, onset[chosen] + low, onset[chosen] + high, letters)

    # Hand velocity for six trials of each kind. The samples are 1 ms apart
    # within a trial but not between trials, so the clock is read as well.
    clock = f["processing/behavior/hand_vel/timestamps"]
    velocity = f["processing/behavior/hand_vel/data"]
    before = np.r_[0, np.cumsum(table["stop_time"][:] - table["start_time"][:])]
    shown = np.concatenate([np.flatnonzero(letters == a)[:6] for a in np.unique(letters)])
    count, traces = int(round((high - low) * 1000)), []
    for i in shown:
        t = chosen[i]
        begin = onset[t] + low
        guess = int((before[t] + begin - table["start_time"][t]) * 1000)
        near = max(0, guess - 3000)
        times = clock[near : guess + 3000]
        at = int(np.searchsorted(times, begin))
        if at in (0, len(times)) or abs(times[at] - begin) > 0.002:
            raise ValueError(f"The hand velocity of trial {t} was not where it was expected.")
        traces.append(velocity[near + at : near + at + count])
    out.extra = {
        "hand_velocity": np.array(traces, dtype=np.float32), "hand_trials": shown,
        "target": np.array([target[chosen][letters == a][0] for a in np.unique(letters)]),
    }
    out.source = {
        **MOTOR, "file_bytes": record["size"], "session_bytes": remote.received,
        "kinds": {a: int(k) for a, k in zip("ABCD", kinds)},
        "window_seconds": REACH_WINDOW,
    }
    return out


def theta_cycles(lfp: np.ndarray, rate: float) -> tuple[np.ndarray, np.ndarray]:
    """The theta wave in a signal, and the sample at which each cycle starts.

    A cycle runs from one trough (lowest point) of the wave to the next.
    """
    wave = sosfiltfilt(butter(3, THETA_BAND, "bandpass", fs=rate, output="sos"), lfp)
    angle = np.angle(hilbert(wave))
    return wave, np.flatnonzero(np.diff(angle) < -np.pi) + 1


def fetch_hippocampus(budget: Budget) -> tuple[Trials, Trials]:
    """Runs along a track, and the theta cycles during some of those runs."""
    f, remote, record = open_nwb(
        *(HIPPOCAMPUS[k] for k in ("archive", "dandiset", "version", "path")), budget)
    table = f["intervals/trials"]
    starts, stops = table["start_time"][:], table["stop_time"][:]
    labels = np.array([d.decode() for d in table["direction"][:]])
    units = f["units"]
    spikes = _per_unit(units["spike_times"][:], units["spike_times_index"][:])
    laps = collect(spikes, starts, stops, labels)
    pyramidal = units["cell_type"][:] == b"pyramidal cell"
    place = f["processing/behavior/position/linearized_position"]
    where = place["data"][:]
    when = place["starting_time"][()] + np.arange(len(where)) / place["starting_time"].attrs["rate"]
    grid = starts[:, None] + (stops - starts)[:, None] * np.linspace(0, 1, 50)
    good = np.isfinite(where)
    laps.extra = {"pyramidal": pyramidal, "position": np.interp(grid, when[good], where[good])}

    # One stored block of the LFP: 16 channels for about 14 minutes.
    data = f["processing/ecephys/LFP/lfp/data"]
    rate = float(f["processing/ecephys/LFP/lfp/starting_time"].attrs["rate"])
    row = int(starts[0] * rate) // data.chunks[0] + 1
    first = row * data.chunks[0]
    block = data[first : first + data.chunks[0], : data.chunks[1]].astype(float)
    inside = (starts >= first / rate + 1) & (stops <= (first + len(block)) / rate - 1)
    running = np.zeros(len(block), bool)
    for a, b in zip(starts[inside], stops[inside]):
        running[int(a * rate) - first : int(b * rate) - first] = True
    # Use the channel in which theta is largest compared with all activity.
    share = [np.var(theta_cycles(x, rate)[0][running]) / np.var(x[running]) for x in block.T]
    channel = int(np.argmax(share))
    wave, troughs = theta_cycles(block[:, channel], rate)
    a, b = troughs[:-1], troughs[1:]
    seconds = (b - a) / rate
    keep = running[a] & running[b] & (seconds > 1 / 12) & (seconds < 1 / 5)
    a, b = a[keep], b[keep]
    lap = np.searchsorted(starts, (first + a) / rate, side="right") - 1
    cycles = collect(spikes, (first + a) / rate, (first + b) / rate, labels[lap])
    middle = int((starts[inside][3]) * rate) - first
    piece = slice(middle, middle + int(2 * rate))
    volts = data.attrs["conversion"]
    cycles.extra = {
        "pyramidal": pyramidal, "lap": lap, "lfp_rate": np.array(rate),
        "lfp": block[piece, channel] * volts, "theta": wave[piece] * volts,
        "theta_share": np.array(share),
    }
    common = {**HIPPOCAMPUS, "file_bytes": record["size"], "session_bytes": remote.received}
    laps.source = {**common, "trials": "runs along the track"}
    cycles.source = {
        **common, "trials": "theta cycles, trough to trough, during runs",
        "lfp_channel": channel, "lfp_seconds": [first / rate, (first + len(block)) / rate],
    }
    return laps, cycles


FILES = {"reach": "motor_reaches.npz", "lap": "hippocampus_laps.npz",
         "theta": "hippocampus_theta.npz"}


def load(name: str, cache: Path = CACHE) -> Trials:
    """Read a stored excerpt. This never uses the network."""
    path = Path(cache) / FILES[name]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Run: uv run --extra neuro scripts/neuro_fetch.py"
        )
    return Trials.load(path)
