"""Cut a recording into pieces: the first of the slicer's three choices.

Terms used here:

- **Material** is a recording that is ready to be cut: the chosen part
  of the file, its tempo if it has one, and where its first beat lies.
- A **piece** is one stretch of the material between two cut points.
- A **piece set** is all pieces of one material. The code that orders
  pieces only sees piece sets, so a rhythm can later come from one set
  and the sounds from another.

Sound that is too low to be heard is removed first (below about 20 hertz,
and a constant offset). Nothing else is filtered, shortened or added here. A
piece contains exactly what the recording then contains between its cut points. Only its edges are
faded, because a sound that starts or stops suddenly makes a click. The
fade in uses the 2 milliseconds *before* the piece, so the attack of a
hit is not touched. The fade out uses the last 2 milliseconds of the
piece, so nothing of the next hit is heard. Neighbouring pieces overlap
there and their volumes add up to one, so pieces that are played in
their original order give back the recording.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field, replace

import librosa
import numpy as np
from scipy.signal import butter, sosfilt

from ession.audio import Audio
from ession.looplab.analysis import (
    MIN_SAMPLE_RATE,
    MIN_SOURCE_SECONDS,
    estimate_tempo,
    resample,
    rumble_note,
    without_rumble,
)
from ession.looplab.analysis import HOP as TEMPO_HOP
from ession.looplab.tempo import (
    BEAT_HOP,
    MIN_HITS,
    TIMINGS,
    TempoJudgement,
    judge,
    smoothed,
    track_beats,
)
from ession.looplab.pitch_track import PitchTrack, note_name, steady_pitch, track_pitch

CUTS = {
    "hits": "At hits (each hit keeps its whole tail)",
    "loudness": "At loudness changes",
    "energy": "Into pieces of equal energy",
    "notes": "At notes",
    "beats": "On the beat grid",
    "equal": "Into equal pieces",
    "grains": "Into grains",
}

EDGE_SECONDS = 0.002
"""Length of the fade at both ends of a piece."""

SILENT_DB = -60.0
"""A piece this much quieter than the loudest one counts as silent."""

MAX_PIECES = 1000


@dataclass
class CutSettings:
    """How to cut. Each field belongs to the methods named with it."""

    method: str = "hits"
    sensitivity: float = 0.5
    """hits, notes: 0 finds only strong hits, 1 also finds faint ones."""
    shortest: float = 60.0
    """hits, loudness, notes: shortest piece in milliseconds."""
    loudness_step: float = 6.0
    """loudness: change of level, in decibels, that makes a cut."""
    division: int = 2
    """Distance of the lines of the beat grid in sixteenth notes: 16 is a
    bar, 4 a beat, 2 half a beat and 1 a quarter of a beat."""
    offset: float = 0.0
    """Moves the beat grid of the recording, in milliseconds."""
    snap: float = 0.0
    """beats: how far a cut moves from its grid line to a nearby hit."""
    snap_reach: float = 40.0
    """beats: only hits this near to a line count, in milliseconds."""
    enforce: float = 0.0
    """hits, loudness, energy, notes, equal: how far each cut moves to the
    nearest line of the beat grid. 1 puts all cuts exactly on the grid."""
    count: int = 16
    """energy, equal: number of pieces."""
    grain_ms: float = 120.0
    """grains: length of a grain in milliseconds."""
    grain_count: int = 64
    """grains: number of grains."""
    grain_scatter: float = 0.5
    """grains: 0 takes grains at even distances, 1 at random places."""
    grain_softness: float = 0.3
    """grains: share of the grain that is faded (0 none, 1 all of it)."""
    whole: bool = False
    """Also offer the whole sound, uncut, as one extra piece."""

    def validate(self) -> None:
        if self.method not in CUTS:
            raise ValueError(f"Unknown way to cut {self.method!r}; use one of {tuple(CUTS)}")
        for name in ("sensitivity", "grain_scatter", "grain_softness", "snap", "enforce"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"cut.{name} must be between 0 and 1")
        for name, low, high in (
            ("shortest", 5, 5000), ("loudness_step", 1, 60), ("division", 1, 64),
            ("count", 1, 256), ("grain_ms", 5, 2000), ("grain_count", 1, 512),
            ("offset", -5000, 5000), ("snap_reach", 1, 500),
        ):
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"cut.{name} must be between {low} and {high}")


@dataclass
class Material:
    """A recording that is ready to be cut. ``audio`` is always stereo."""

    audio: Audio
    name: str
    tempo: float | None
    """The source tempo. None means that the recording has no tempo. Then
    nothing assumes a beat: it is not cut on a grid or changed in speed.
    For loose timing it is the average of the tracked beats."""
    tempo_origin: str
    """Where the tempo comes from, or why there is none."""
    first_beat: int = 0
    is_loop: bool = False
    """True if the material lasts a whole number of beats."""
    abrupt: bool = False
    """True if the sound starts so suddenly that it needs a fade in."""
    joins: bool = False
    """True if it is a loop whose end leads smoothly into its start."""
    notes: list[str] = field(default_factory=list)
    timing: str = "none"
    """``steady``, ``loose`` or ``none`` (see :mod:`ession.looplab.tempo`)."""
    beats: np.ndarray | None = None
    """loose: the tracked beats in samples, from before the start of the
    recording until after its end."""
    judgement: TempoJudgement | None = None
    """The estimated tempo and whether it can be trusted. None if there
    are too few hits for an estimate."""
    _pitch: PitchTrack | None = None
    _bands: np.ndarray | None = None

    @property
    def sample_rate(self) -> int:
        return self.audio.sample_rate

    @property
    def mono(self) -> np.ndarray:
        return self.audio.data.mean(axis=1)

    def beat_of(self, samples):
        """Places in the recording, counted in beats from the first beat."""
        if self.beats is None:
            return (np.asarray(samples) - self.first_beat) * self.tempo / (60.0 * self.sample_rate)
        numbers = np.arange(len(self.beats), dtype=float)
        zero = np.interp(self.first_beat, self.beats, numbers)
        return np.interp(samples, self.beats, numbers) - zero

    def grid_lines(self, sixteenths: float, offset: int = 0) -> np.ndarray:
        """The lines of the beat grid in samples, ``sixteenths`` apart. One
        lies on the first beat. ``offset`` moves all lines (in samples)."""
        n = len(self.audio)
        if self.beats is None:
            width = 15.0 * self.sample_rate / self.tempo * sixteenths
            return np.arange((self.first_beat + offset) % width, n, width)
        numbers = np.arange(len(self.beats), dtype=float)
        zero = np.interp(self.first_beat, self.beats, numbers)
        every = sixteenths / 4.0
        wanted = zero + every * np.arange(np.ceil(-zero / every), (numbers[-1] - zero) / every)
        lines = np.interp(wanted, numbers, self.beats) + offset
        return lines[(lines >= 0) & (lines < n)]

    @property
    def pitch(self) -> PitchTrack:
        """The pitch over time. It is measured once, when first needed."""
        if self._pitch is None:
            self._pitch = track_pitch(self.mono, self.sample_rate)
        return self._pitch

    @property
    def band_levels(self) -> np.ndarray:
        """Level in decibels in four frequency bands, every millisecond,
        measured over 20 milliseconds. One row per band."""
        if self._bands is None:
            sr, rows = self.sample_rate, []
            for low, high in ((20, 150), (150, 800), (800, 4000), (4000, 0.45 * sr)):
                sos = butter(2, (low, high), "bandpass", fs=sr, output="sos")
                level = _level(sosfilt(sos, self.mono), int(0.02 * sr))
                index = np.arange(0, len(level), sr / 1000).astype(int)
                rows.append(20 * np.log10(level[index] + 1e-9))
            self._bands = np.stack(rows)
        return self._bands


@dataclass
class Piece:
    """One piece: samples ``start`` to ``end`` of the material."""

    number: int
    start: int
    end: int
    level_db: float
    features: np.ndarray
    silent: bool = False
    extra: bool = False
    """True for the whole, uncut sound, which is not part of the rhythm."""
    pitch: float | None = None
    clarity: float | None = None

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class PieceSet:
    """All pieces of one material, in the order of the recording."""

    material: Material
    settings: CutSettings
    pieces: list[Piece]
    notes: list[str] = field(default_factory=list)
    seed: int = 0

    def __len__(self) -> int:
        return len(self.pieces)

    @property
    def offset(self) -> int:
        """How far the beat grid is moved, in samples."""
        return int(round(self.settings.offset / 1000 * self.material.sample_rate))

    @property
    def fade(self) -> int:
        """Samples of fade at each end of a piece."""
        edge = int(EDGE_SECONDS * self.material.sample_rate)
        if self.settings.method == "grains":
            size = self.settings.grain_ms / 1000 * self.material.sample_rate
            return max(edge, int(size * self.settings.grain_softness / 2))
        return edge

    def raw(self, number: int) -> np.ndarray:
        """The piece, and before it the few samples that its fade in uses."""
        piece = self.pieces[number]
        data = self.material.audio.data
        edge = int(EDGE_SECONDS * self.material.sample_rate)
        first = piece.start - edge
        if first >= 0:
            return data[first : piece.end].copy()
        if self.material.joins:
            return np.concatenate([data[first:], data[: piece.end]])
        out = np.concatenate([np.zeros((-first, 2)), data[: piece.end]])
        if self.material.abrupt:
            size = min(edge, len(out) + first)
            out[-first : size - first] *= (np.arange(size) / size)[:, None]
        return out

    def sound(self, number: int) -> np.ndarray:
        """The piece as it is played. It starts one short fade
        (:data:`EDGE_SECONDS`) before ``piece.start``."""
        return faded(self.raw(number), self.fade)

    def distances(self, number: int) -> np.ndarray:
        """How different every piece sounds from this one (0 is equal)."""
        table = np.stack([p.features for p in self.pieces])
        return np.sqrt(np.sum((table - table[number]) ** 2, axis=1))

    def measure_pitches(self) -> None:
        """Give every piece its pitch, or None where no pitch is clear."""
        sr = self.material.sample_rate
        for p in self.pieces:
            if p.clarity is None:
                p.pitch, p.clarity = steady_pitch(
                    *self.material.pitch.within(p.start / sr, p.end / sr)
                )

    def summary(self) -> dict:
        sr = self.material.sample_rate
        return {
            "source": self.material.name,
            "pieces": [
                {
                    "number": p.number + 1,
                    "start_seconds": round(p.start / sr, 4),
                    "end_seconds": round(p.end / sr, 4),
                    "level_db": round(p.level_db, 1),
                    "pitch": None if p.pitch is None else note_name(p.pitch),
                }
                for p in self.pieces
            ],
            "notes": self.notes,
        }


def faded(x: np.ndarray, fade: int) -> np.ndarray:
    """``x`` with straight fades of ``fade`` samples at both ends."""
    fade = min(fade, len(x) // 2)
    if fade < 1:
        return x
    x = x.copy()
    # The two ramps add up to one where neighbouring pieces overlap.
    ramp = (np.arange(fade) / fade)[:, None]
    x[:fade] *= ramp
    x[-fade:] *= 1.0 - ramp
    return x


# ── Preparing a recording ───────────────────────────────────────


def tempo_in_name(name: str) -> float | None:
    """The tempo in a file name such as ``100-bpm-drum-loop.wav``."""
    found = re.search(r"(?<![\d.])(\d{2,3}(?:\.\d+)?)[\s_-]*bpm", name, re.IGNORECASE)
    tempo = float(found[1]) if found else 0.0
    return tempo if 40 <= tempo <= 300 else None


def prepare(
    audio: Audio, name: str = "", tempo: float | None = None,
    start: float = 0.0, end: float | None = None, timing: str = "auto", tightness: float = 0.5,
) -> Material:
    """Take part of a recording (in seconds) and find its tempo and first beat.

    ``timing`` is one of these words:

    - ``"steady"``: one exact tempo. It is ``tempo`` if that is given, else
      the one in the file name, else the measured one.
    - ``"loose"``: every beat is tracked on its own and may drift.
      ``tightness`` (0 to 1) says how evenly their speed changes. The tempo, found
      in the same way, is only the starting point.
    - ``"none"``: there is no tempo, however many hits there are.
    - ``"auto"``: steady if ``tempo`` is given or the file name has a tempo.
      Else what :func:`ession.looplab.tempo.judge` suggests.

    Raises ``ValueError`` for a source that nothing can be made from.
    """
    if not np.all(np.isfinite(audio.data)):
        raise ValueError("The source is damaged: some samples are not numbers.")
    if timing not in TIMINGS:
        raise ValueError(f"The timing must be one of {tuple(TIMINGS)}, not {timing!r}")
    if not 0 <= tightness <= 1:
        raise ValueError("The tightness of the beats must be between 0 and 1")
    if tempo is not None and not 40 <= tempo <= 300:
        raise ValueError(f"The source tempo must be between 40 and 300 BPM, got {tempo:g}")
    end = min(end or audio.duration, audio.duration)
    if start < 0 or start >= end:
        raise ValueError("The part to use must start at 0 or later, and before its end.")
    rate = audio.sample_rate
    recorded, audio = audio, without_rumble(audio)
    part = Audio(audio.data[int(start * rate) : int(round(end * rate))], rate)
    part.metadata = dict(audio.metadata)
    if part.duration < MIN_SOURCE_SECONDS:
        raise ValueError(f"At least {MIN_SOURCE_SECONDS} seconds of sound are needed.")
    if np.max(np.abs(part.data)) < 1e-5:
        raise ValueError("The source is silent, so nothing can be made from it.")
    notes = rumble_note(recorded, audio)
    if rate < MIN_SAMPLE_RATE:
        notes.append(
            f"The source has only {rate} samples per second, so it was converted to "
            "44100. This does not add the missing high sounds."
        )
        part = resample(part, 44100)
    part = part.to_stereo()
    material = Material(part, name, None, "no tempo", notes=notes)
    ordinary = np.percentile(np.abs(np.diff(part.data, axis=0)).max(axis=1), 99)
    material.abrupt = bool(np.abs(part.data[0]).max() > ordinary)
    hits = find_hits(material, 0.5, 60.0)
    if len(hits) >= MIN_HITS:
        envelope = librosa.onset.onset_strength(
            y=material.mono, sr=part.sample_rate, hop_length=TEMPO_HOP
        )
        rough = estimate_tempo(envelope, part.sample_rate, part.duration)
        material.judgement = judge(hits / part.sample_rate, rough)
    _choose_tempo(material, timing, tempo)
    if material.timing == "loose":
        _follow_beats(material, hits, tightness)
    elif material.tempo:
        period = 60.0 / material.tempo * part.sample_rate
        beats = len(part) / period
        material.is_loop = round(beats) >= 4 and abs(beats - round(beats)) < 0.02
        # A jump from the last to the first sample would click, so the end
        # only runs into the start if that jump is an ordinary one.
        jump = np.abs(part.data[0] - part.data[-1]).max()
        material.joins = material.is_loop and bool(jump <= ordinary)
        # A recording that lasts whole beats almost always starts on a
        # beat, and so does a part that a person chose. Otherwise the
        # first beat is on the first hit.
        if not material.is_loop and start == 0 and len(hits):
            material.first_beat = int(hits[0])
    return material


def _choose_tempo(material: Material, timing: str, typed: float | None) -> None:
    """Set the timing and the source tempo, and say where the tempo comes
    from (see :func:`prepare`)."""
    found, stated = material.judgement, tempo_in_name(material.name)
    if timing == "none":
        material.tempo_origin = "no tempo, chosen by hand"
        return
    if timing == "auto":
        timing = "steady" if typed or stated else found.timing if found else "none"
        if timing == "none":
            why = (
                "its hits do not fall on a regular grid" if found
                else f"it has fewer than {MIN_HITS} hits"
            )
            material.tempo_origin = f"no tempo, because {why}"
            return
    if typed:
        material.tempo, material.tempo_origin = float(typed), "set by hand"
    elif stated:
        material.tempo, material.tempo_origin = stated, "from the file name"
    elif found:
        origin = "measured" if found.timing != "none" else "measured, but uncertain"
        material.tempo, material.tempo_origin = found.tempo, origin
    else:
        raise ValueError(
            f"{material.name or 'The recording'} has fewer than {MIN_HITS} hits, so its tempo "
            "cannot be measured. Type a tempo or choose no tempo."
        )
    material.timing = timing


def describe_timing(material: Material) -> str:
    """The timing and the source tempo in a few words."""
    m = material
    return f"{m.timing}, {m.tempo:.2f} BPM ({m.tempo_origin})" if m.tempo else m.tempo_origin


def _follow_beats(material: Material, hits: np.ndarray, tightness: float) -> None:
    """Track the beats of a loose recording. The tempo becomes their average."""
    rate, n = material.sample_rate, len(material.audio)
    strength = librosa.onset.onset_strength(y=material.mono, sr=rate, hop_length=BEAT_HOP)
    beats = track_beats(strength, rate / BEAT_HOP, material.tempo, tightness) * float(BEAT_HOP)
    if len(beats) < 2:
        raise ValueError(
            "The recording is too short to track its beats. Choose steady or no tempo."
        )
    # A hit very near to a beat gives its exact place.
    for i, beat in enumerate(beats):
        if len(hits):
            near = hits[np.argmin(np.abs(hits - beat))]
            if abs(near - beat) < 0.035 * rate:
                beats[i] = near
    beats = smoothed(beats, tightness)
    material.tempo = float(60.0 * rate * (len(beats) - 1) / (beats[-1] - beats[0]))
    material.tempo_origin = f"the average of {len(beats)} tracked beats"
    start = int(np.argmin(np.abs(beats - (hits[0] if len(hits) else 0))))
    material.first_beat = int(beats[start])
    # The first and last distances go on, to cover the whole recording.
    first, last = np.diff(beats)[0], np.diff(beats)[-1]
    early = np.arange(int(np.ceil(beats[0] / first)) + 1, 0, -1)
    late = np.arange(1, int(np.ceil((n - beats[-1]) / last)) + 2)
    material.beats = np.concatenate([beats[0] - early * first, beats, beats[-1] + late * last])


# ── Finding cut points ──────────────────────────────────────────


def _level(mono: np.ndarray, width: int) -> np.ndarray:
    """Root mean square level around every sample, over ``width`` samples."""
    total = np.concatenate([[0.0], np.cumsum(mono**2)])
    index = np.arange(len(mono))
    a = np.maximum(index - width // 2, 0)
    b = np.minimum(index + width - width // 2, len(mono))
    return np.sqrt(np.maximum(total[b] - total[a], 0.0) / (b - a))


def find_hits(material: Material, sensitivity: float, shortest_ms: float) -> np.ndarray:
    """Sample positions where hits start.

    The **onset strength** (how much the spectrum grows from one moment
    to the next) must be a local peak and stand out from its
    surroundings. The level must also rise in at least one of four
    frequency bands, by 4 decibels at sensitivity 1, 10 at 0.5 and 16 at
    0. Steady noise and drones are full of small peaks, and this second
    test rejects most of them. Each position is then moved back to where
    the sound begins to rise (see :func:`_rise_start`).
    """
    mono, sr = material.mono, material.sample_rate
    hop = 256
    # Silence before the start lets a hit at the very first sample count.
    lead = 8 * hop
    padded = np.concatenate([np.zeros(lead), mono])
    strength = librosa.onset.onset_strength(y=padded, sr=sr, hop_length=hop, n_fft=1024)
    top = np.percentile(strength, 99.5)
    if top <= 0:
        return np.array([], dtype=int)
    strength = strength / top
    near = max(1, int(0.03 * sr / hop))
    wide = max(1, int(0.1 * sr / hop))
    needed = 0.02 + 0.6 * (1.0 - sensitivity) ** 2
    peaks = librosa.util.peak_pick(
        strength, pre_max=near, post_max=near, pre_avg=wide, post_avg=wide,
        delta=needed, wait=max(1, int(shortest_ms / 1000 * sr / hop)),
    )
    width = max(2, int(0.002 * sr))
    level = _level(mono, width)
    # The difference between neighbouring samples is weak for low sounds, so
    # here a bright hit stands out from the tail of a low one.
    bright = _level(np.diff(mono, prepend=mono[:1]), width)
    loudest = level.max()
    back, ahead, margin = int(0.03 * sr), int(0.02 * sr), int(EDGE_SECONDS * sr)
    found = []
    for peak in peaks:
        middle = int(peak) * hop - lead
        a, b = max(0, middle - back), min(len(mono), middle + ahead)
        if b - a < 2:
            continue
        if level[a:b].max() < loudest * 10 ** (SILENT_DB / 20):
            continue
        # The tail of a low sound swings so slowly that its level has gaps,
        # which look like the start of a hit. Then the bright part decides.
        early = int(0.01 * sr) if middle >= back else 0
        clearer = _contrast(bright[a:b], early) > _contrast(level[a:b], early) + 0.1
        position = a + _rise_start((bright if clearer else level)[a:b])
        found.append(position if position > 2 * margin else 0)
    rise = 4.0 + 12.0 * (1.0 - sensitivity)
    found = [p for p in found if _rise(material, p) >= rise]
    return _spaced(found, len(mono), shortest_ms / 1000 * sr)


def _rise_start(level: np.ndarray) -> int:
    """Where a level begins to rise to its top: the last moment at which
    a tenth of the way from its lowest value was not yet passed."""
    before = level[: int(np.argmax(level)) + 1]
    below = np.flatnonzero(before <= before.min() + 0.1 * (before[-1] - before.min()))
    return int(below[-1]) if len(below) else 0


def _contrast(level: np.ndarray, early: int) -> float:
    """How far the top stands above the first ``early`` samples, which come
    before the hit: 1 is out of silence, 0 or less is no rise at all."""
    return 1.0 - float(level[:early].max() / (level.max() + 1e-12)) if early else 1.0


def _rise(material: Material, position: int) -> float:
    """The largest rise in level at a position, over the four bands.

    Bands that stay 35 decibels below their own loudest moment are ignored.
    """
    bands = material.band_levels
    at = int(round(position * 1000 / material.sample_rate))
    top = bands.max(axis=1)
    before = bands[:, at - 12] if at >= 12 else np.full(len(bands), -np.inf)
    after = bands[:, min(at + 10, bands.shape[1] - 1) : at + 40].max(axis=1)
    rise = after - np.maximum(before, top - 60.0)
    return float(np.where(after > top - 35.0, rise, -np.inf).max())


def _spaced(points, length: int, gap: float) -> np.ndarray:
    """Sorted points at least ``gap`` apart and that far from the end."""
    kept: list[int] = []
    for p in sorted(int(p) for p in points):
        if (not kept or p - kept[-1] >= gap) and length - p >= gap:
            kept.append(p)
    return np.array(kept, dtype=int)


def _loudness_points(material: Material, step_db: float, shortest_ms: float) -> list[int]:
    """Cut where the level has moved ``step_db`` away from the piece's own."""
    sr = material.sample_rate
    hop = int(0.005 * sr)
    level = 20 * np.log10(_level(material.mono, 4 * hop)[::hop] + 1e-9)
    level = np.maximum(level, level.max() + SILENT_DB)
    least = max(1, int(round(shortest_ms / 5)))
    points, first = [0], 0
    for i in range(1, len(level)):
        if i - first < least:
            continue
        # The level of the piece is that of its first part, so that a
        # slow fade is also cut each time it has moved far enough.
        if abs(level[i] - level[first : first + least].mean()) >= step_db:
            points.append(i * hop)
            first = i
    return points


def _note_points(material: Material, settings: CutSettings) -> list[int]:
    """Cut where the nearest note changes, and at hits (repeated notes)."""
    track = material.pitch
    sr = material.sample_rate
    clear = track.clarity >= 0.8
    label = np.full(len(track.midi), -1)
    if clear.any():
        # The recording may be tuned between the piano keys. Its common
        # offset is removed first, so that notes do not flicker.
        turn = np.exp(2j * np.pi * track.midi[clear]).mean()
        offset = np.angle(turn) / (2 * np.pi)
        label[clear] = np.round(track.midi[clear] - offset).astype(int)
    least = max(1, int(settings.shortest / 1000 / track.seconds_per_frame))
    changes = np.concatenate([[0], np.flatnonzero(np.diff(label)) + 1, [len(label)]])
    points, current = [], None
    for a, b in zip(changes, changes[1:]):
        if b - a >= least and label[a] != current:
            current = label[a]
            points.append(int(a * track.seconds_per_frame * sr))
    hits = find_hits(material, settings.sensitivity, settings.shortest)
    # A change of note is measured less exactly than a hit, so a hit nearby wins.
    window = 0.06 * sr
    return [*hits, *(p for p in points if not np.any(np.abs(hits - p) < window))]


def _pulled(points: np.ndarray, goals: np.ndarray, strength: float, reach: float = np.inf) -> np.ndarray:
    """Move each point towards the nearest goal, if one is within reach."""
    if len(goals) == 0 or len(points) == 0:
        return points
    nearest = goals[np.argmin(np.abs(points[:, None] - goals[None]), axis=1)]
    gap = np.where(np.abs(nearest - points) <= reach, nearest - points, 0)
    return np.unique(np.round(points + strength * gap).astype(int))


def _boundaries(
    material: Material, settings: CutSettings, rng: np.random.Generator
) -> tuple[list[tuple[int, int]], list[str]]:
    """Start and end of every piece, and remarks for the person."""
    s, sr, n = settings, material.sample_rate, len(material.audio)
    notes: list[str] = []
    if s.method == "grains":
        size = min(n, max(8, int(s.grain_ms / 1000 * sr)))
        even = np.linspace(0, n - size, s.grain_count)
        anywhere = np.sort(rng.uniform(0, n - size, s.grain_count))
        starts = np.sort((1 - s.grain_scatter) * even + s.grain_scatter * anywhere)
        return [(int(a), int(a) + size) for a in starts], notes
    if s.method == "beats" and material.tempo is None:
        notes.append(
            "This recording has no tempo, so it cannot be cut on a beat grid. It was cut at "
            "its hits instead. Choose another way to cut, or give it a tempo."
        )
        s = replace(s, method="hits")
    offset = int(round(s.offset / 1000 * sr))
    if s.method == "beats":
        width = 15.0 * sr / material.tempo * s.division
        if width < 0.005 * sr:
            raise ValueError("The beat grid is too fine for this tempo.")
        lines = material.grid_lines(s.division, offset)
        first = lines[0] if len(lines) else 0.0
        points = np.round(lines[lines < n - 0.5 * width]).astype(int)
        if s.snap and len(points):
            hits = find_hits(material, s.sensitivity, 60.0)
            reach = min(s.snap_reach / 1000 * sr, 0.45 * width)
            points = _pulled(points, hits, s.snap, reach)
        # A sound shorter than half a piece has no grid point of its own.
        if first > 0.25 * width or len(points) == 0:
            points = np.concatenate([[0], points]).astype(int)
        # Every piece is as long as the grid, except an incomplete last one.
        ends = np.minimum(np.append(points[1:], points[-1] + int(round(width))), n)
        return list(zip(points.tolist(), ends.tolist())), notes
    if s.method == "equal":
        points = np.round(np.linspace(0, n, s.count + 1)).astype(int)[:-1]
    elif s.method == "energy":
        total = np.cumsum(material.mono**2)
        shares = np.arange(s.count) / s.count * total[-1]
        points = np.searchsorted(total, shares)
        # The first piece starts where the sound starts.
        loud = np.abs(material.mono) > np.abs(material.mono).max() * 10 ** (SILENT_DB / 20)
        points[0] = max(0, int(np.argmax(loud)) - int(EDGE_SECONDS * sr))
        points = _spaced(points, n, 0.005 * sr)
    elif s.method == "loudness":
        points = np.array(_loudness_points(material, s.loudness_step, s.shortest))
    elif s.method == "notes":
        points = _spaced(_note_points(material, s), n, s.shortest / 1000 * sr)
    else:
        points = find_hits(material, s.sensitivity, s.shortest)
    points = np.unique(points).astype(int)
    if s.enforce and material.tempo is None:
        notes.append("This recording has no tempo, so its cuts were not moved to a beat grid.")
    elif s.enforce:
        lines = np.round(material.grid_lines(s.division, offset)).astype(int)
        # A cut at the very start stays, because there is nothing before it.
        points = np.unique(np.append(points[points == 0], _pulled(points[points > 0], lines, s.enforce)))
        points = _spaced(points, n, 0.005 * sr)
    if len(points) == 0 or points[0] > 0.02 * sr:
        points = np.concatenate([[0], points])  # what comes before the first cut
    elif s.method != "energy":
        points[0] = 0
    if len(points) == 1 and s.method in ("hits", "loudness", "notes"):
        notes.append(
            "Only one piece was found, so there is nothing to reorder. Raise the "
            "sensitivity, lower the loudness step, or cut in another way."
        )
    return list(zip(points.tolist(), [*points[1:].tolist(), n])), notes


# ── Describing pieces ───────────────────────────────────────────


def _features(x: np.ndarray, sr: int, level_db: float, bank: np.ndarray) -> np.ndarray:
    """Numbers that describe how a piece sounds.

    24 of them give the level in bands of the spectrum, relative to the
    strongest band. The others give loudness, length and how much of the
    energy comes in the first third. A difference of 1 in the distance is
    about 10 decibels in every band.
    """
    mono = x.mean(axis=1)[: int(1.5 * sr)]
    n_fft = 2048
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    power = (np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=1024)) ** 2).sum(axis=1)
    bands = bank @ power
    bands = 10 * np.log10(bands / (bands.max() + 1e-20) + 1e-5)
    energy = np.cumsum(x.mean(axis=1) ** 2)
    early = energy[len(energy) // 3] / (energy[-1] + 1e-20)
    return np.concatenate([
        bands / 10 / np.sqrt(len(bands)),
        [level_db / 20, 0.3 * np.log2(len(x) / sr), early],
    ])


def _described(material: Material, spans: list[tuple[int, int]]) -> list[Piece]:
    """The pieces between the given samples, with their level and features."""
    sr = material.sample_rate
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # empty bands at low rates
        bank = librosa.filters.mel(sr=sr, n_fft=2048, n_mels=24, fmin=30.0)
    pieces = []
    for number, (a, b) in enumerate(spans):
        x = material.audio.data[a:b]
        level = 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-9)
        pieces.append(Piece(number, a, b, float(level), _features(x, sr, level, bank)))
    return pieces


def cut(material: Material, settings: CutSettings | None = None, seed: int = 0) -> PieceSet:
    """Cut the material into pieces. ``seed`` only affects scattered grains."""
    settings = settings or CutSettings()
    settings.validate()
    spans, notes = _boundaries(material, settings, np.random.default_rng([seed, 77]))
    spans = [(a, b) for a, b in spans if b - a >= 8]
    if len(spans) > MAX_PIECES:
        notes.append(
            f"This cut gives {len(spans)} pieces. Only the first {MAX_PIECES} are used, "
            "so choose a part of the recording or longer pieces."
        )
        spans = spans[:MAX_PIECES]
    if settings.whole and spans != [(0, len(material.audio))]:
        spans.append((0, len(material.audio)))
    pieces = _described(material, spans)
    if settings.whole and len(pieces) > 1:
        last = pieces[-1]
        last.extra = (last.start, last.end) == (0, len(material.audio))
    loudest = max(p.level_db for p in pieces)
    for p in pieces:
        p.silent = p.level_db < loudest + SILENT_DB
    out = PieceSet(material, settings, pieces, notes, seed)
    if settings.method == "notes":
        out.measure_pitches()
        out.notes.extend(pitch_remarks(out))
    return out


def at_rate(pieces: PieceSet, rate: int) -> PieceSet:
    """The same pieces at another sample rate, with the same numbers.

    The recording is converted, the cut points move along, and the pieces
    are measured again. Two recordings can only be mixed or compared at
    one common rate.
    """
    old = pieces.material
    if old.sample_rate == rate:
        return pieces
    ratio = rate / old.sample_rate
    audio, pad = old.audio, 0
    if old.joins:
        # The converter needs what comes before the start and after the end.
        # In a loop that is its other end, so the join stays clean.
        whole = np.gcd(rate, old.sample_rate)
        pad = old.sample_rate // whole * int(np.ceil(0.05 * whole))
        data = np.pad(audio.data, ((pad, pad), (0, 0)), mode="wrap")
        audio = Audio(data, old.sample_rate, audio.bit_depth)
        audio.metadata = old.audio.metadata
    audio = resample(audio, rate)
    if pad:
        start = round(pad * ratio)
        audio.data = audio.data[start : start + round(len(old.audio) * ratio)]
    material = replace(
        old, audio=audio, first_beat=int(round(old.first_beat * ratio)),
        beats=None if old.beats is None else old.beats * ratio, _pitch=None, _bands=None,
    )
    n = len(audio)
    spans = [(round(p.start * ratio), min(n, round(p.end * ratio))) for p in pieces.pieces]
    made = _described(material, spans)
    for new, p in zip(made, pieces.pieces):
        new.silent, new.extra = p.silent, p.extra
        new.pitch, new.clarity = p.pitch, p.clarity
    return replace(pieces, material=material, pieces=made)


def pitch_remarks(pieces: PieceSet) -> list[str]:
    """Say where the pitch detection failed."""
    unclear = [p.number + 1 for p in pieces.pieces if p.pitch is None and not p.silent]
    total = sum(not p.silent for p in pieces.pieces)
    if not unclear:
        return []
    shown = ", ".join(map(str, unclear[:20])) + (", ..." if len(unclear) > 20 else "")
    return [
        f"No clear pitch was found in {len(unclear)} of {total} pieces ({shown}). They may "
        "be noise, drums, chords or sliding notes. They are used as they are and are "
        "never moved within the key."
    ]
