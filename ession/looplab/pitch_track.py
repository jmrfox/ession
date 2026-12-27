"""Find the pitch of a recording over time, and move notes within a key.

The **pitch** of a sound is the rate at which its waveform repeats. The
YIN method (de Cheveigné and Kawahara, 2002) compares the sound with a
copy of itself that is delayed by a **lag**. At the lag where the
difference is smallest, one period of the wave has passed.

The method also tells how well the sound repeats. This is called the
**clarity** here: 1 is a perfect repetition and 0 is none. Noise, drums,
chords and several notes that ring together have no single period, so
their clarity is low. The code then reports no pitch instead of a guess.

Pitches are written as MIDI numbers: 69 is the A at 440 Hz, and one
semitone (the step between two neighbouring piano keys) is 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

LOWEST_HZ = 30.0
HIGHEST_HZ = 2000.0
TRACK_RATE = 11025
WINDOW = 1024
"""Samples compared at each moment (0.093 seconds at :data:`TRACK_RATE`)."""

CLEAR = 0.8
"""Clarity from which a moment counts as having a pitch."""

SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "harmonic minor": (0, 2, 3, 5, 7, 8, 11),
    "minor pentatonic": (0, 3, 5, 7, 10),
    "chromatic": tuple(range(12)),
}
"""The notes of each scale, in semitones above its first note."""

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

# How strongly each note of the octave belongs to a key, measured in
# listening tests by Krumhansl and Kessler (1982).
_PROFILES = {
    "major": (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
    "minor": (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
}


@dataclass
class PitchTrack:
    """The pitch at regular moments: ``midi`` and ``clarity`` per frame."""

    midi: np.ndarray
    clarity: np.ndarray
    seconds_per_frame: float

    def within(self, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
        """The frames between two times (in seconds); at least one frame."""
        a = min(len(self.midi) - 1, int(round(start / self.seconds_per_frame)))
        b = max(a + 1, int(round(end / self.seconds_per_frame)))
        return self.midi[a:b], self.clarity[a:b]


def track_pitch(mono: np.ndarray, sample_rate: int, hop_seconds: float = 0.01) -> PitchTrack:
    """Follow the pitch of a one-channel sound with the YIN method."""
    x = librosa.resample(mono.astype(np.float32), orig_sr=sample_rate, target_sr=TRACK_RATE)
    # Silence is judged against the loudest sample, so that the volume of the
    # file does not matter.
    x = x / (np.abs(x).max() or 1.0)
    longest = int(TRACK_RATE / LOWEST_HZ) + 2
    shortest = int(TRACK_RATE / HIGHEST_HZ)
    hop = max(1, int(round(hop_seconds * TRACK_RATE)))
    size = WINDOW + longest
    x = np.pad(x, (size // 2, size))
    starts = np.arange(0, max(1, len(x) - size - size // 2 + 1), hop)
    n_fft = 4096
    midi, clarity = [], []
    for block in np.array_split(starts, max(1, len(starts) // 1000)):
        frames = x[block[:, None] + np.arange(size)].astype(np.float64)
        frames -= frames.mean(axis=1, keepdims=True)
        # Difference d(lag) = energy(0) + energy(lag) - 2 * correlation(lag).
        head = np.fft.rfft(frames[:, :WINDOW], n_fft)
        corr = np.fft.irfft(np.conj(head) * np.fft.rfft(frames, n_fft), n_fft)[:, :longest]
        total = np.cumsum(np.pad(frames**2, ((0, 0), (1, 0))), axis=1)
        energy = total[:, WINDOW : WINDOW + longest] - total[:, :longest]
        diff = np.maximum(energy[:, :1] + energy - 2 * corr, 0.0)
        # Divided by its running mean, so that short lags do not win by default.
        lags = np.arange(1, longest)
        mean = np.cumsum(diff[:, 1:], axis=1) / lags
        norm = np.ones_like(diff)
        norm[:, 1:] = diff[:, 1:] / np.maximum(mean, 1e-12)
        norm[energy[:, 0] < 1e-7 * WINDOW] = 1.0  # 70 dB below the peak
        inner = norm[:, 1:-1]
        dip = (inner <= norm[:, :-2]) & (inner <= norm[:, 2:])
        dip[:, : shortest - 1] = False
        # The true lowest point lies between the lags. A parabola through
        # three neighbours finds its depth. This matters for high notes,
        # whose period is only a few lags long.
        left, right = norm[:, :-2], norm[:, 2:]
        bend = np.maximum(left - 2 * inner + right, 1e-9)
        depth = np.maximum(inner - (left - right) ** 2 / (8 * bend), 0.0)
        value = np.where(dip, depth, 2.0)
        deepest = value.min(axis=1)
        # The first dip that is nearly as deep as the deepest one: later
        # dips are whole multiples of the period.
        first = np.argmax(value <= deepest[:, None] + 0.1, axis=1) + 1
        rows = np.arange(len(first))
        a, b, c = norm[rows, first - 1], norm[rows, first], norm[rows, first + 1]
        bend = a - 2 * b + c
        offset = np.where(bend > 1e-9, 0.5 * (a - c) / np.where(bend > 1e-9, bend, 1), 0.0)
        hz = TRACK_RATE / (first + np.clip(offset, -0.5, 0.5))
        midi.append(69 + 12 * np.log2(hz / 440.0))
        clarity.append(np.clip(1.0 - deepest, 0.0, 1.0))
    return PitchTrack(np.concatenate(midi), np.concatenate(clarity), hop / TRACK_RATE)


def steady_pitch(midi: np.ndarray, clarity: np.ndarray) -> tuple[float | None, float]:
    """The pitch of one piece and its mean clarity.

    The pitch is None unless at least half of the piece is clear, and
    the middle half of its clear moments lies within 1.5 semitones.
    """
    if len(midi) == 0:
        return None, 0.0
    clear = midi[clarity >= CLEAR]
    average = float(clarity.mean())
    if len(clear) < max(1, len(midi) / 2):
        return None, average
    low, middle, high = np.percentile(clear, (25, 50, 75))
    return (float(middle) if high - low <= 1.5 else None), average


def note_name(midi: float) -> str:
    """For example 45.2 becomes ``A2``."""
    number = int(round(midi))
    return f"{NOTE_NAMES[number % 12]}{number // 12 - 1}"


def find_key(pitches: list[float], weights: list[float]) -> tuple[int, str] | None:
    """The major or minor key that fits best, as ``(first note, scale)``.

    The time spent on each of the 12 notes is compared with the
    Krumhansl-Kessler profile of every key, by correlation. Returns
    None with fewer than three different notes, because many keys then
    fit equally well.
    """
    share = np.zeros(12)
    for pitch, weight in zip(pitches, weights):
        share[int(round(pitch)) % 12] += weight
    if np.count_nonzero(share) < 3:
        return None
    fits = {
        (root, name): np.corrcoef(share, np.roll(profile, root))[0, 1]
        for name, profile in _PROFILES.items()
        for root in range(12)
    }
    return max(fits, key=fits.get)


def move_in_key(pitch: float, degrees: int, root: int, scale: str) -> float:
    """Semitones that take ``pitch`` to a note of the scale.

    The nearest note of the scale is found first, and then ``degrees``
    notes are counted up or down along the scale. With 0 degrees, the
    pitch only moves to the nearest note of the scale.
    """
    notes = np.array(
        [root + 12 * octave + step for octave in range(-1, 12) for step in SCALES[scale]]
    )
    nearest = int(np.argmin(np.abs(notes - pitch)))
    target = notes[int(np.clip(nearest + degrees, 0, len(notes) - 1))]
    return float(target - pitch)
