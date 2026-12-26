"""Grain cloud engine (granular synthesis).

Granular synthesis builds a new sound out of many very short pieces of
an existing recording. Each piece is called a *grain* and usually lasts
between 1 and 100 milliseconds. A *grain cloud* is a large number of
grains scattered over time, so that they blend into a texture rather
than being heard one by one.

This module provides :class:`GrainCloud`, which cuts grains from a
source :class:`~ession.audio.Audio` and places them into a new stereo
recording. Every grain property can be either one fixed value or a
``(low, high)`` range. When a range is given, each grain draws its own
value at random, with every value in the range equally likely.

Example
-------
>>> from ession import Audio, GrainCloud
>>> source = Audio.read("audio/example_1.wav")
>>> cloud = GrainCloud(
...     source,
...     grain_length=(20, 80),   # milliseconds
...     pitch=(-5, 5),           # semitones
...     position=(0.2, 0.6),     # fraction of the way through the source
...     density=60,              # grains per second
...     pan=(-0.8, 0.8),         # -1 is hard left, +1 is hard right
...     seed=1,
... )
>>> texture = cloud.render(duration=10.0)
>>> texture.write("audio/cloud.wav")
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal.windows import tukey

from ession.audio import Audio

# A setting is either one fixed number or a (low, high) range.
Setting = float | tuple[float, float]


@dataclass(frozen=True)
class Grain:
    """The settings of one grain, chosen before any sound is made.

    Attributes
    ----------
    onset:
        Time in the output, in seconds, at which the grain starts.
    length:
        Length of the grain in the output, in milliseconds.
    pitch:
        Pitch change in semitones. A semitone is the smallest step on
        a piano keyboard; 12 semitones make one octave, which doubles
        the frequency. Positive values raise the pitch.
    position:
        Where in the source the grain is read from, as a fraction
        from 0.0 (the start) to 1.0 (the end).
    pan:
        Left-right placement, from -1.0 (left only) through 0.0
        (centre) to +1.0 (right only).
    amplitude:
        Loudness multiplier for this grain.
    """

    onset: float
    length: float
    pitch: float
    position: float
    pan: float
    amplitude: float


class GrainCloud:
    """Scatter short grains of a source recording into a new texture.

    The output is always stereo, because grains are placed between the
    left and right channels. A stereo source is first mixed down to
    mono (the average of its two channels), so the left-right
    placement of the original recording is not kept.

    Parameters
    ----------
    source:
        The recording to cut grains from. It must be longer than the
        source slice of the longest, highest-pitched grain; otherwise
        :meth:`render` raises a ``ValueError`` before making any sound.
    grain_length:
        Grain length in milliseconds, one value or a ``(low, high)``
        range. Must be between 1 and 1000 ms; 1 to 100 ms is the usual
        range for granular synthesis.
    pitch:
        Pitch change in semitones, one value or a range. Pitch is
        changed by playing the grain's slice of the source faster or
        slower, the way a tape or record speeds up. This keeps the
        grain's length in the output the same, but it reads a longer
        source slice for higher pitches and a shorter one for lower
        pitches.
    position:
        Where grains are read from in the source, as a fraction from
        0.0 (start) to 1.0 (end), one value or a range. The position is
        the start of the slice; if the slice would run past the end of
        the source, it is moved earlier so that it fits.
    density:
        Average number of grains per second of output. Must be greater
        than 0.
    pan:
        Left-right placement from -1.0 (left) to +1.0 (right), one
        value or a range. Placement uses "constant power" panning, in
        which the left and right levels follow a cosine and sine curve
        so that a grain sounds equally loud wherever it is placed.
    amplitude:
        Loudness multiplier for each grain, one value or a range.
    fade:
        How much of each grain is spent fading in and out, from 0.0
        to 1.0. The fade (also called a window or envelope) brings
        each grain smoothly up from silence and back down to silence,
        which avoids the clicks that an abrupt start or stop makes.
        At 1.0 the whole grain is a smooth bell-shaped curve (a Hann
        window); at 0.5 the first and last quarter of the grain fade
        and the middle half is at full level. At 0.0 there is no fade
        and grains will click.
    timing:
        How grain start times are chosen. ``"random"`` (the default)
        places grains at random times, like raindrops, with gaps that
        follow an exponential distribution (a Poisson process). The
        number of grains then varies a little from run to run around
        ``density * duration``. ``"regular"`` places grains at evenly
        spaced times, exactly ``1 / density`` seconds apart.
    seed:
        Random seed. The same seed with the same settings and source
        always gives exactly the same output. ``None`` gives a
        different result each time.
    """

    def __init__(
        self,
        source: Audio,
        grain_length: Setting = 50.0,
        pitch: Setting = 0.0,
        position: Setting = (0.0, 1.0),
        density: float = 50.0,
        pan: Setting = (-1.0, 1.0),
        amplitude: Setting = 1.0,
        fade: float = 1.0,
        timing: str = "random",
        seed: int | None = None,
    ) -> None:
        self.grain_length = _check_setting(
            "grain_length", grain_length, 1.0, 1000.0
        )
        self.pitch = _check_setting("pitch", pitch, -48.0, 48.0)
        self.position = _check_setting("position", position, 0.0, 1.0)
        self.pan = _check_setting("pan", pan, -1.0, 1.0)
        self.amplitude = _check_setting("amplitude", amplitude, 0.0, None)
        if not (np.isfinite(density) and density > 0):
            raise ValueError(
                f"density must be a finite number greater than 0, got {density}"
            )
        if not 0.0 <= fade <= 1.0:
            raise ValueError(f"fade must be between 0 and 1, got {fade}")
        if timing not in ("random", "regular"):
            raise ValueError(
                f"timing must be 'random' or 'regular', got {timing!r}"
            )
        self.density = float(density)
        self.fade = float(fade)
        self.timing = timing
        self.seed = seed

        # Mix a stereo source down to one channel.
        self.source = source
        self.sample_rate = source.sample_rate
        self._mono = source.data.mean(axis=1)
        if len(self._mono) < 2:
            raise ValueError("source must contain at least 2 samples")

    # ── Planning ─────────────────────────────────────────────────

    def schedule(self, duration: float) -> list[Grain]:
        """Choose the settings of every grain for *duration* seconds.

        No sound is made here; :meth:`render` uses this list. Calling
        it is useful to inspect or adjust a cloud before rendering.
        Grains are returned in order of their start time, and every
        grain starts before *duration*. A grain that starts near the
        end may extend past *duration*; :meth:`render` cuts it off.

        Raises ``ValueError`` if the source is too short for the longest
        grain at the highest pitch that the settings allow, so the
        result never depends on which grains the seed happens to draw.
        """
        if not (np.isfinite(duration) and duration > 0):
            raise ValueError(
                f"duration must be a finite number greater than 0, got {duration}"
            )
        longest = self.grain_length[1]
        highest = self.pitch[1]
        if not self._fits(longest, highest):
            raise ValueError(
                f"source is too short ({len(self._mono) / self.sample_rate * 1000:.1f} ms) "
                f"for the longest grain the settings allow: {longest:.1f} ms "
                f"at {highest:+.1f} semitones"
            )
        rng = np.random.default_rng(self.seed)
        onsets = self._onsets(duration, rng)
        n = len(onsets)
        lengths = _draw(self.grain_length, n, rng)
        pitches = _draw(self.pitch, n, rng)
        positions = _draw(self.position, n, rng)
        pans = _draw(self.pan, n, rng)
        amps = _draw(self.amplitude, n, rng)
        return [
            Grain(
                onset=float(onsets[i]),
                length=float(lengths[i]),
                pitch=float(pitches[i]),
                position=float(positions[i]),
                pan=float(pans[i]),
                amplitude=float(amps[i]),
            )
            for i in range(n)
        ]

    def _onsets(self, duration: float, rng: np.random.Generator) -> np.ndarray:
        if self.timing == "regular":
            # Multiply grain numbers by the spacing rather than using
            # np.arange, whose rounding can add a grain at *duration*.
            spacing = 1.0 / self.density
            times = np.arange(int(np.ceil(duration * self.density)) + 1) * spacing
            return times[times < duration]
        # Random timing: draw exponential gaps until we pass the end.
        # Draw more gaps than we expect to need, then add more if short.
        expected = int(self.density * duration)
        gaps = rng.exponential(1.0 / self.density, expected + 16)
        times = np.cumsum(gaps) - gaps[0]  # first grain starts at 0
        while times[-1] < duration:
            more = rng.exponential(1.0 / self.density, expected + 16)
            times = np.concatenate([times, times[-1] + np.cumsum(more)])
        return times[times < duration]

    # ── Rendering ────────────────────────────────────────────────

    def render(
        self,
        duration: float,
        normalize: float | None = 0.9,
    ) -> Audio:
        """Make *duration* seconds of grain cloud as stereo audio.

        Parameters
        ----------
        duration:
            Length of the output in seconds.
        normalize:
            If a number, scale the output so that its loudest sample
            reaches this level (1.0 is the maximum a sound file can
            hold). Overlapping grains add together and can exceed 1.0,
            which would distort when written to a file, so scaling is
            on by default. ``None`` leaves the level unchanged.

        Raises ``ValueError`` before making any sound if the source is
        too short for the settings; see :meth:`schedule`.
        """
        return self.render_grains(
            self.schedule(duration), duration, normalize=normalize
        )

    def render_grains(
        self,
        grains: list[Grain],
        duration: float,
        normalize: float | None = 0.9,
    ) -> Audio:
        """Render a given list of grains (for example, an edited
        schedule) into *duration* seconds of stereo audio."""
        sr = self.sample_rate
        n_out = int(round(duration * sr))
        out = np.zeros((n_out, 2), dtype=np.float64)
        for g in grains:
            start = int(round(g.onset * sr))
            if start >= n_out:
                continue
            samples = self.grain_samples(g)
            end = min(start + len(samples), n_out)
            samples = samples[: end - start]
            # Constant-power panning: map pan -1..+1 to an angle 0..90°.
            angle = (g.pan + 1.0) * np.pi / 4.0
            out[start:end, 0] += samples * np.cos(angle)
            out[start:end, 1] += samples * np.sin(angle)
        audio = Audio(out, sr, self.source.bit_depth)
        if normalize is not None:
            audio.normalize(normalize)
        return audio

    def grain_samples(self, grain: Grain) -> np.ndarray:
        """Return the mono samples of one grain, faded in and out.

        The grain's level is scaled by ``grain.amplitude``; left-right
        placement is applied later, in :meth:`render_grains`.
        """
        sr = self.sample_rate
        src = self._mono
        n, ratio, span = self._slice(grain.length, grain.pitch)
        if span > len(src) - 1:
            raise ValueError(
                f"source is too short ({len(src) / sr * 1000:.1f} ms) for a "
                f"{grain.length:.1f} ms grain at {grain.pitch:+.1f} semitones"
            )
        start = grain.position * (len(src) - 1)
        start = min(start, len(src) - 1 - span)  # keep the slice inside
        # Read the slice at fractional positions with linear
        # interpolation (a straight line between neighbouring samples).
        # Only the samples next to each read position are touched, so
        # the cost depends on the grain's length, not the source's.
        read_at = np.minimum(start + np.arange(n) * ratio, len(src) - 1)
        i0 = np.minimum(read_at.astype(np.int64), len(src) - 2)
        frac = read_at - i0
        samples = src[i0] * (1.0 - frac) + src[i0 + 1] * frac
        window = tukey(n, alpha=self.fade) if self.fade > 0 else np.ones(n)
        return samples * window * grain.amplitude

    def _slice(self, length_ms: float, pitch: float) -> tuple[int, float, float]:
        """Return (output samples, read speed, source samples covered)."""
        n = max(2, int(round(length_ms / 1000.0 * self.sample_rate)))
        # Playing a slice faster raises the pitch. A ratio of 2.0 (one
        # octave up) reads twice as many source samples into n outputs.
        ratio = 2.0 ** (pitch / 12.0)
        return n, ratio, (n - 1) * ratio

    def _fits(self, length_ms: float, pitch: float) -> bool:
        """True if a grain of this length and pitch fits in the source."""
        return self._slice(length_ms, pitch)[2] <= len(self._mono) - 1

    def __repr__(self) -> str:
        return (
            f"GrainCloud(grain_length={self.grain_length}, "
            f"pitch={self.pitch}, position={self.position}, "
            f"density={self.density}, pan={self.pan}, "
            f"amplitude={self.amplitude}, fade={self.fade}, "
            f"timing={self.timing!r}, seed={self.seed})"
        )


# ── Helpers ──────────────────────────────────────────────────────


def _check_setting(
    name: str,
    value: Setting,
    low: float | None,
    high: float | None,
) -> tuple[float, float]:
    """Turn a setting into a (low, high) pair and check its bounds."""
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"{name} range must be (low, high), got {value}")
        lo, hi = float(value[0]), float(value[1])
    else:
        lo = hi = float(value)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError(f"{name} must be a finite number, got {value}")
    if lo > hi:
        raise ValueError(f"{name} range has low > high: {value}")
    if low is not None and lo < low:
        raise ValueError(f"{name} must be at least {low}, got {value}")
    if high is not None and hi > high:
        raise ValueError(f"{name} must be at most {high}, got {value}")
    return (lo, hi)


def _draw(
    setting: tuple[float, float],
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw *n* values uniformly from a (low, high) setting.

    Random numbers are drawn even when low == high, so that changing
    one setting from a fixed value to a range does not change the
    random values drawn for the settings that come after it.
    """
    lo, hi = setting
    return lo + (hi - lo) * rng.random(n)
