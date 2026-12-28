"""Listen to a source recording: find its hits, sort them, guess its tempo.

Terms used here:

- A **hit** (or *onset*) is a moment where the sound suddenly gets
  louder, such as a drum being struck. The piece of sound that starts
  there is also called a hit, or a *one-shot*.
- A hit's **band** is a rough label for where most of its energy sits
  in pitch: ``"low"`` (kick drums, bass), ``"mid"`` (snares, claps,
  most other sounds) or ``"high"`` (hi-hats, cymbals, hiss).
- **Tempo** is the speed of the beat in beats per minute (BPM).

Some sources, such as drones or long textures, have no clear hits. The
analysis says so (``has_clear_hits`` is False) instead of pretending,
and the loop builder then cuts short percussive pieces out of the
loudest moments of the texture instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import librosa
import numpy as np
from scipy import fft

from ession.audio import Audio

HOP = 512
"""Samples between successive analysis frames."""

LOW_CUTOFF = 150.0
"""Energy below this frequency (Hz) counts as low."""

HIGH_CUTOFF = 4000.0
"""Energy above this frequency (Hz) counts as high."""

MIN_CONTRAST_DB = 8.0
"""How much louder (in decibels) the 40 ms after an onset must be than
the 40 ms before it for the onset to count as a clear hit. Decibels
compare loudness on a log scale; +6 dB is about twice the amplitude."""

MIN_CLEAR_HITS = 4
"""A source needs at least this many clear hits to count as rhythmic."""

NOISE_FLATNESS = 0.3
"""Spectral flatness above which the source itself is reported as noise."""

MIN_SOURCE_SECONDS = 0.05
"""Shortest source that can be used."""

MIN_SAMPLE_RATE = 22050
"""Sources with a lower sample rate are converted to 44,100 samples per
second, because hi-hats need frequencies that a lower rate cannot hold."""

MAX_HIT_SECONDS = 0.6
"""Longest one-shot cut from the source."""


@dataclass
class Hit:
    """One hit cut out of the source.

    Attributes
    ----------
    start:
        Where the hit starts in the source, in samples.
    audio:
        The hit itself, a ``(samples, channels)`` array.
    band:
        ``"low"``, ``"mid"`` or ``"high"`` (see the module notes).
    low_share, high_share:
        Fraction of the hit's energy below :data:`LOW_CUTOFF` and above
        :data:`HIGH_CUTOFF`.
    contrast_db:
        How much louder the hit is than the moment just before it.
    peak:
        The largest absolute sample value in the hit.
    """

    start: int
    audio: np.ndarray
    band: str
    low_share: float
    high_share: float
    contrast_db: float
    peak: float

    @property
    def strength(self) -> float:
        """A ranking score: loud hits that stand out score higher."""
        return self.peak * self.contrast_db


@dataclass
class SourceAnalysis:
    """What the analysis found in a source recording.

    Attributes
    ----------
    audio:
        The source, always stereo (mono sources are copied to both
        channels).
    hits:
        Clear hits, in time order. Empty when ``has_clear_hits`` is False.
    has_clear_hits:
        False for drones and textures without enough clear hits.
    tempo:
        Estimated tempo in BPM, or None when the source has no clear
        hits (a tempo cannot be heard in a drone). The estimate can be
        wrong, typically by a factor of two, so it can be overridden.
    beat_starts:
        Sample positions of the estimated beats (empty without a tempo):
        a regular grid at the estimated tempo, lined up with the
        strongest low hit.
    root_hz:
        The strongest frequency between 40 and 120 Hz in the whole
        source. Used to tune the synthesized kick to the source.
    """

    audio: Audio
    hits: list[Hit]
    has_clear_hits: bool
    tempo: float | None
    beat_starts: np.ndarray
    root_hz: float
    notes: list[str] = field(default_factory=list)

    @property
    def sample_rate(self) -> int:
        return self.audio.sample_rate

    def by_band(self, band: str) -> list[Hit]:
        """Hits in one band, strongest first."""
        hits = [h for h in self.hits if h.band == band]
        return sorted(hits, key=lambda h: -h.strength)

    def summary(self) -> dict:
        """The analysis as plain numbers and text, for reports."""
        return {
            "duration_seconds": round(self.audio.duration, 3),
            "sample_rate": self.sample_rate,
            "has_clear_hits": self.has_clear_hits,
            "hits": {b: len(self.by_band(b)) for b in ("low", "mid", "high")},
            "tempo_estimate": None if self.tempo is None else round(self.tempo, 2),
            "root_hz": round(self.root_hz, 2),
            "notes": list(self.notes),
        }


def _band_shares(x: np.ndarray, sr: int) -> tuple[float, float]:
    """Fractions of the energy of ``x`` below LOW_CUTOFF and above HIGH_CUTOFF."""
    n = max(len(x), 2048)
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)), n)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / sr)
    total = power.sum() + 1e-20
    return (
        float(power[freqs < LOW_CUTOFF].sum() / total),
        float(power[freqs > HIGH_CUTOFF].sum() / total),
    )


def classify(low_share: float, high_share: float) -> str:
    """Sort a hit into a band from its energy shares.

    A hit with at least 35% of its energy below 150 Hz is low; one with
    at least 35% above 4000 Hz is high; anything else is mid. These
    limits are rough by design: a kick with a loud click, for example,
    may land in mid.
    """
    if low_share >= 0.35 and low_share >= high_share:
        return "low"
    if high_share >= 0.35:
        return "high"
    return "mid"


def _root_frequency(mono: np.ndarray, sr: int) -> float:
    """The strongest frequency between 40 and 120 Hz, averaged over the source."""
    _, _, spec = _stft_power(mono, sr)
    freqs = np.fft.rfftfreq(8192, 1 / sr)
    band = (freqs >= 40) & (freqs <= 120)
    if not band.any() or spec[band].max() <= 0:
        return 55.0
    return float(freqs[band][np.argmax(spec[band])])


def _stft_power(mono: np.ndarray, sr: int):
    """Average power spectrum over (at most) 200 frames of the source."""
    n_fft = 8192
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    starts = np.linspace(0, len(mono) - n_fft, num=min(200, len(mono) // n_fft + 1))
    window = np.hanning(n_fft)
    spec = np.zeros(n_fft // 2 + 1)
    for s in starts.astype(int):
        spec += np.abs(np.fft.rfft(mono[s : s + n_fft] * window)) ** 2
    return n_fft, starts, spec


def grid_score(envelope: np.ndarray, sr: int, bpm: float) -> float:
    """How well the onset strength lines up with an eighth-note grid.

    The grid is shifted to its best starting point (its *phase*), and
    the score is the mean onset strength on the grid divided by the
    mean onset strength overall. A score near 1 means no alignment.
    """
    frames_per_eighth = 60.0 / bpm / 2 * sr / HOP
    if frames_per_eighth < 1 or len(envelope) < 2 * frames_per_eighth:
        return 0.0
    # Allow one frame of slack either side of each grid point.
    padded = np.maximum.reduce(
        [np.roll(envelope, -1), envelope, np.roll(envelope, 1)]
    )
    best = 0.0
    for phase in np.arange(0, frames_per_eighth, 1.0):
        idx = np.round(np.arange(phase, len(envelope) - 1, frames_per_eighth))
        best = max(best, float(padded[idx.astype(int)].mean()))
    return best / (float(envelope.mean()) + 1e-12)


def estimate_tempo(envelope: np.ndarray, sr: int, duration: float) -> float:
    """Estimate the tempo of a source with clear hits.

    librosa's estimate is often off by a factor of 2, 3/2 or 4/3, so
    those relatives of it are also tried. A short source (under 30
    seconds) is often a loop of a whole number of bars, so tempos that
    fit 4, 8, 16 or 32 beats exactly into its length are tried too.
    Each candidate between 60 and 200 BPM is scored with
    :func:`grid_score`; loop-length candidates get a 10% bonus because
    they also explain the length. The best one wins. Tempos related by
    a factor of two (80 and 160) cannot be told apart reliably; the
    loop builder folds the tempo into each style's range anyway.
    """
    rough = float(
        np.atleast_1d(
            librosa.feature.tempo(onset_envelope=envelope, sr=sr, hop_length=HOP)
        )[0]
    )
    candidates: dict[float, float] = {}
    for ratio in (1, 2, 0.5, 2 / 3, 3 / 2, 3 / 4, 4 / 3):
        candidates[rough * ratio] = 1.0
    if duration < 30:
        for beats in (4, 8, 12, 16, 24, 32, 48, 64):
            candidates[60.0 * beats / duration] = 1.1
    scored = [
        (grid_score(envelope, sr, bpm) * bonus, bpm)
        for bpm, bonus in candidates.items()
        if 60 <= bpm <= 200
    ]
    if not scored:
        return rough
    return max(scored)[1]


def spectral_flatness(x: np.ndarray, sr: int) -> float:
    """Mean spectral flatness of a sound: near 0 for a tone, about 0.56
    for white noise. Loud moments count more than quiet ones, because
    silent gaps would otherwise count as perfectly flat."""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    if not np.any(mono):
        return 0.0
    spec = np.abs(librosa.stft(mono.astype(np.float32)))
    flatness = librosa.feature.spectral_flatness(S=spec)[0]
    return float(np.average(flatness, weights=(spec**2).sum(axis=0)))


def resample(audio: Audio, sample_rate: int) -> Audio:
    """A copy of ``audio`` at another sample rate, tags included."""
    data = librosa.resample(
        audio.data.T, orig_sr=audio.sample_rate, target_sr=sample_rate
    ).T
    out = Audio(data, sample_rate, audio.bit_depth)
    out.metadata = dict(audio.metadata)
    return out


RUMBLE_HZ = 20.0
"""Sound below this frequency (in hertz) is too low to be heard."""


def rumble_filter(hz: np.ndarray, below: float = RUMBLE_HZ) -> np.ndarray:
    """What :func:`without_rumble` does to each frequency, as complex numbers.

    This is a high-pass filter of the second order (Butterworth): 3 decibels
    less at ``below``, 12 less for each octave under it, and 0.3 less an octave
    above it. A steeper filter, or one that also works backwards in time,
    ripples around a strong hit. That cannot be heard, but it hides weaker hits
    from the analysis.
    """
    place = 1j * hz / below
    return place**2 / (place**2 + np.sqrt(2) * place + 1)


def without_rumble(audio: Audio, below: float = RUMBLE_HZ) -> Audio:
    """Remove a constant offset and everything too low to be heard.

    Some recordings have most of their energy there. It makes every
    measurement of loudness or tone colour misleading, so it is removed
    before a sound is used. The timing stays the same, and a loop stays a loop:
    if the end of the recording runs into its start without a jump, the filter
    also runs from the end into the start. Otherwise silence comes first, so
    that a bass that is cut off at the end is not heard at the start.
    """
    count = size = len(audio)
    data = audio.data - audio.data.mean(axis=0)
    steps = np.abs(np.diff(data, axis=0)).max(axis=1)
    jump = np.abs(data[0] - data[-1]).max()
    if len(steps) and jump > 2 * np.percentile(steps, 99):
        # The filter has faded by 150 decibels after 4 periods of ``below``.
        size = fft.next_fast_len(count + int(4 * audio.sample_rate / below), real=True)
    keep = rumble_filter(fft.rfftfreq(size, 1 / audio.sample_rate), below)
    data = fft.irfft(fft.rfft(data, size, axis=0) * keep[:, None], size, axis=0)[:count]
    out = Audio(data, audio.sample_rate, audio.bit_depth)
    out.metadata = dict(audio.metadata)
    return out


def rumble_note(before: Audio, after: Audio) -> list[str]:
    """A remark if at least a tenth of the energy was too low to be heard."""
    energy = float(np.sum(before.data**2))
    share = 1 - float(np.sum(after.data**2)) / energy if energy else 0.0
    if share < 0.1:
        return []
    return [
        f"{share:.0%} of the energy of this recording was too low to be heard (below about "
        f"{RUMBLE_HZ:g} hertz). It was removed."
    ]


def beat_grid(hits: list[Hit], tempo: float, sr: int, length: int) -> np.ndarray:
    """Sample positions of a regular grid of beats over ``length`` samples.

    The grid is lined up with the strongest low hit (a kick usually falls
    on a beat), or with the strongest hit if none is low. Without any
    hits it starts at the beginning of the source.
    """
    period = 60.0 / tempo * sr
    first = 0.0
    if hits:
        lows = [h for h in hits if h.band == "low"] or hits
        anchor = max(lows, key=lambda h: h.strength).start
        first = anchor - period * np.floor(anchor / period)
    return np.round(np.arange(first, length, period)).astype(int)


def with_tempo(analysis: SourceAnalysis, tempo: float) -> SourceAnalysis:
    """A copy of ``analysis`` with the source's tempo corrected by hand."""
    if not 40 <= tempo <= 300:
        raise ValueError(f"The source tempo must be between 40 and 300 BPM, got {tempo:g}")
    return replace(
        analysis,
        tempo=float(tempo),
        beat_starts=beat_grid(
            analysis.hits, tempo, analysis.sample_rate, len(analysis.audio)
        ),
        notes=[*analysis.notes, f"The source tempo was set by hand to {tempo:g} BPM."],
    )


def analyze(audio: Audio) -> SourceAnalysis:
    """Find hits, sort them into bands, and estimate the tempo.

    Raises ``ValueError`` for a source that nothing can be made from: one
    that is shorter than :data:`MIN_SOURCE_SECONDS`, silent, or damaged
    (containing values that are not numbers).
    """
    if audio.duration < MIN_SOURCE_SECONDS:
        raise ValueError(
            f"The source lasts {audio.duration:.3f} seconds; at least "
            f"{MIN_SOURCE_SECONDS} seconds are needed."
        )
    if not np.all(np.isfinite(audio.data)):
        raise ValueError("The source is damaged: some samples are not numbers.")
    recorded, audio = audio, without_rumble(audio)
    if np.max(np.abs(audio.data)) < 1e-5:
        raise ValueError("The source is silent, so no loops can be made from it.")
    notes = rumble_note(recorded, audio)
    if audio.sample_rate < MIN_SAMPLE_RATE:
        notes.append(
            f"The source has only {audio.sample_rate} samples per second, so it "
            "was converted to 44100. This does not add the missing high sounds."
        )
        audio = resample(audio, 44100)
    sr = audio.sample_rate
    stereo = audio.to_stereo()
    mono = stereo.data.mean(axis=1)

    if spectral_flatness(stereo.data, sr) > NOISE_FLATNESS:
        notes.append(
            "The source itself is mostly noise without a clear pitch or shape, "
            "so the loops will be noisy at any setting."
        )

    envelope = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=HOP)
    onsets = librosa.onset.onset_detect(
        onset_envelope=envelope, sr=sr, hop_length=HOP,
        backtrack=True, units="samples",
    )
    onsets = np.unique(onsets)

    hits: list[Hit] = []
    win = int(0.04 * sr)
    max_len = int(MAX_HIT_SECONDS * sr)
    for i, start in enumerate(onsets):
        start = int(start)
        before = mono[max(0, start - win) : start]
        after = mono[start : start + win]
        if len(after) < win // 2:
            continue
        rms_before = np.sqrt(np.mean(before**2)) if len(before) else 0.0
        rms_after = np.sqrt(np.mean(after**2))
        contrast = 20 * np.log10((rms_after + 1e-9) / (rms_before + 1e-9))
        if contrast < MIN_CONTRAST_DB or rms_after < 1e-4:
            continue
        end = int(onsets[i + 1]) if i + 1 < len(onsets) else len(mono)
        end = min(end, start + max_len)
        piece = stereo.data[start:end].copy()
        low, high = _band_shares(mono[start : start + int(0.1 * sr)], sr)
        hits.append(
            Hit(
                start=start,
                audio=piece,
                band=classify(low, high),
                low_share=low,
                high_share=high,
                contrast_db=float(contrast),
                peak=float(np.max(np.abs(piece))),
            )
        )

    has_clear_hits = len(hits) >= MIN_CLEAR_HITS
    tempo: float | None = None
    beat_starts = np.array([], dtype=int)
    if has_clear_hits:
        tempo = estimate_tempo(envelope, sr, audio.duration)
        beat_starts = beat_grid(hits, tempo, sr, len(mono))
    else:
        notes.append(
            f"Found only {len(hits)} clear hits, so the source is treated "
            "as a texture: percussion is cut from its loudest moments and "
            "no tempo is guessed."
        )
        hits = []

    return SourceAnalysis(
        audio=stereo,
        hits=hits,
        has_clear_hits=has_clear_hits,
        tempo=tempo,
        beat_starts=beat_starts,
        root_hz=_root_frequency(mono, sr),
        notes=notes,
    )
