"""Build loop variations from an analysed source.

Each variation has three **layers** (also called *stems*), all the
same length and starting at the same moment, so they line up when
placed at time zero in Audacity:

- ``low``: the low end (kick, plus a sub-kick in breakbeat or the
  rumble in techno),
- ``perc``: the other drums,
- ``texture``: a stretch of the source, transformed.

The ``mix`` is the sum of the three layers. The layers are written at
the levels they have in the mix, so stacking them in Audacity at full
volume gives the mix again.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pedalboard as pb

from ession.audio import Audio
from ession.generators.euclidean import bjorklund
from ession.looplab.analysis import SourceAnalysis, spectral_flatness
from ession.looplab.effects import Destruction, db_to_gain, place, process_loop, rms
from ession.looplab.patterns import STEPS, PatternPlan, plan_pattern, template_names
from ession.looplab.sounds import (
    Kit,
    build_kit,
    choose_segment,
    kick_root,
    make_circular,
    stretch,
    synth_kick,
)

STYLES = ("breakbeat", "techno")
LAYERS = ("low", "perc", "texture")

STYLE_TEMPO = {
    "breakbeat": (120.0, 180.0, 140.0),
    "techno": (130.0, 160.0, 145.0),
}
"""For each style: lowest and highest tempo, and the tempo used when the
source has none."""

LAYER_RMS_DB = {
    "breakbeat": {"low": -15.0, "perc": -16.0, "texture": -20.0},
    "techno": {"low": -13.0, "perc": -19.0, "texture": -22.0},
}
"""Average loudness of each layer before the final level is set, in
decibels relative to the loudest possible sample (dBFS)."""

PEAK = 10 ** (-1 / 20)
"""The loudest sample allowed in any file: -1 dBFS, about 0.891."""

FLATNESS_WARNING = 0.25
"""Mean spectral flatness of the percussion and texture together above
which a variation is reported as noise. The low layer is left out,
because its clear tone would hide noise in the other two.

*Spectral flatness* compares a sound's spectrum to a flat one: it is
near 0 for a clear tone and about 0.56 for white noise (measured with
librosa's default settings). Loops from drums, drones and machines
measured up to 0.22, and loops from white noise 0.49 (techno) and 0.28
(breakbeat) at destruction 0. The more destruction, the lower noise
measures (under 0.1 at 1), so this check then misses it; the analysis
therefore also reports a source that is itself noise."""

RUMBLES = ("swell", "rolling", "offbeat", "gallop")
"""Shapes of the techno rumble. ``swell`` rises between kicks,
``rolling`` pulses on the three sixteenth notes after each kick,
``offbeat`` sounds only halfway between kicks, and ``gallop`` pulses on
the last two sixteenth notes before the next kick. The variations take turns,
so that their low layers differ although every techno kick is steady."""

RUMBLE_STEPS = {"rolling": (1, 2, 3), "offbeat": (2,), "gallop": (2, 3)}

PAN = {"hat": 0.25, "open": -0.2, "perc": -0.35}
"""Left-right placement of some roles, from -1 (left) to +1 (right)."""


@dataclass
class LoopSettings:
    """Settings for :func:`make_loops`.

    Attributes
    ----------
    styles:
        Which styles to make: ``"breakbeat"``, ``"techno"`` or both.
    variations:
        How many variations of each style.
    bars:
        Loop length in bars of four beats. Defaults to 4 without drift
        and 8 with drift. With drift it must be 8 or 16, the spans over
        which drift unfolds.
    tempo:
        Tempo in BPM for every style. None uses the source's estimated
        tempo, doubled or halved into each style's range (see
        :data:`STYLE_TEMPO`), or the style's default tempo when the
        source has no clear hits.
    density:
        0 to 1: how many optional hits play.
    destruction:
        0 to 1: how much distortion, bit and sample-rate reduction and
        resonant feedback is applied.
    drift:
        0 to 1: how much the loop changes from bar to bar. With 0 every
        bar of the drums is the same.
    seed:
        Any whole number. The same seed, settings and source always give
        the same loops.
    """

    styles: tuple[str, ...] = STYLES
    variations: int = 4
    bars: int | None = None
    tempo: float | None = None
    density: float = 0.5
    destruction: float = 0.3
    drift: float = 0.0
    seed: int = 0

    def resolved_bars(self) -> int:
        if self.bars is None:
            return 8 if self.drift > 0 else 4
        return self.bars

    def validate(self) -> None:
        for name in ("density", "destruction", "drift"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        for style in self.styles:
            if style not in STYLES:
                raise ValueError(f"Unknown style {style!r}; use {STYLES}")
        if self.variations < 1:
            raise ValueError("variations must be at least 1")
        bars = self.resolved_bars()
        if bars < 1:
            raise ValueError("bars must be at least 1")
        if self.drift > 0 and bars not in (8, 16):
            raise ValueError("With drift, bars must be 8 or 16")
        if self.tempo is not None and not 40 <= self.tempo <= 300:
            raise ValueError("tempo must be between 40 and 300 BPM")


@dataclass
class LoopVariation:
    """One finished variation: its layers, its mix and how it was made."""

    style: str
    index: int
    tempo: float
    bars: int
    sample_rate: int
    layers: dict[str, np.ndarray]
    mix: np.ndarray
    description: str
    origin: dict[str, str]
    flatness: float
    warnings: list[str] = field(default_factory=list)

    def audio(self, name: str, bit_depth: int = 24) -> Audio:
        """``"mix"`` or one layer name, as an :class:`~ession.audio.Audio`."""
        data = self.mix if name == "mix" else self.layers[name]
        return Audio(data, self.sample_rate, bit_depth)


def style_tempo(source_tempo: float | None, style: str, override: float | None) -> float:
    """The tempo a style's loops use (see :class:`LoopSettings`).

    The source tempo is doubled or halved until it falls inside the
    style's range; when no doubling or halving lands inside, the nearest
    end of the range is used. Results are rounded to 0.1 BPM.
    """
    if override is not None:
        return float(override)
    low, high, default = STYLE_TEMPO[style]
    if source_tempo is None:
        return default
    folds = [source_tempo * 2.0**k for k in range(-4, 5)]
    inside = [t for t in folds if low <= t <= high]
    if inside:
        tempo = min(inside, key=lambda t: abs(t - default))
    else:
        nearest = min(folds, key=lambda t: min(abs(t - low), abs(t - high)))
        tempo = min(max(nearest, low), high)
    return round(tempo, 1)


def step_samples(tempo: float, sample_rate: int) -> int:
    """Samples in one step (a sixteenth note), rounded to a whole sample.

    Every length and position in a loop is a whole number of steps, so
    rounding happens once, here, and never adds up: every hit lands
    exactly on a sample, every bar has the same length, and loops of
    any number of bars at the same tempo stay in step when repeated.
    The price is that the real tempo (:func:`exact_tempo`) differs from
    the requested one by at most half a sample per step, under 0.05% at
    44,100 samples per second.
    """
    return int(round(15.0 * sample_rate / tempo))


def exact_tempo(tempo: float, sample_rate: int) -> float:
    """The tempo the loop really has after :func:`step_samples` rounds."""
    return 15.0 * sample_rate / step_samples(tempo, sample_rate)


def loop_length(bars: int, tempo: float, sample_rate: int) -> int:
    """Samples in ``bars`` bars of four beats: a whole number of steps."""
    return bars * STEPS * step_samples(tempo, sample_rate)


def _pan(sound: np.ndarray, pan: float) -> np.ndarray:
    """Equal-power panning of a stereo sound."""
    angle = (pan + 1) * np.pi / 4
    return sound * np.array([np.cos(angle), np.sin(angle)]) * np.sqrt(2)


def _duck(kick_positions: list[int], length: int, beat: float, sr: int) -> np.ndarray:
    """A volume curve that dips at every kick and recovers over 3/4 beat.

    The dip starts 5 ms before the kick: going from full to zero volume
    in a single sample would click.

    This imitates *sidechain compression*, where the kick pushes other
    sounds down so that it stands out. The curve wraps around the loop.
    """
    if not kick_positions:
        return np.ones(length)
    kicks = np.array(sorted(set(p % length for p in kick_positions)))
    idx = np.arange(length)
    last = np.searchsorted(kicks, idx, side="right") - 1
    since = np.where(last >= 0, idx - kicks[last], idx + length - kicks[-1])
    upcoming = np.searchsorted(kicks, idx, side="left")
    until = np.append(kicks, kicks[0] + length)[upcoming] - idx
    recover = np.clip(since / (0.75 * beat), 0.0, 1.0) ** 2
    return recover * np.clip(until / (0.005 * sr), 0.0, 1.0)


class _Grid:
    """Sample positions of steps and bars in one loop."""

    def __init__(self, bars: int, tempo: float, sr: int) -> None:
        self.bars = bars
        self.sr = sr
        self.step = step_samples(tempo, sr)
        self.length = bars * STEPS * self.step
        self.beat = self.step * 4
        self.bar_starts = [b * STEPS * self.step for b in range(bars)]

    def position(self, step: int, offset: float = 0.0) -> int:
        """Sample position of a step. Only the offset (swing, quick
        repeats) is rounded, within its own step, so errors never add up."""
        return step * self.step + int(round(offset * self.step))


def _render_hits(plan: PatternPlan, kit: Kit, grid: _Grid, roles: tuple[str, ...]) -> np.ndarray:
    track = np.zeros((grid.length, 2))
    for ev in plan.events:
        if ev.role not in roles:
            continue
        sound = kit.alternates.get(ev.role) if ev.alt else None
        if sound is None:
            sound = kit.sounds[ev.role]
        if ev.role in PAN:
            sound = _pan(sound, PAN[ev.role])
        place(track, sound, grid.position(ev.step, ev.offset), ev.velocity)
    return track


def _rumble_gate(kind: str, grid: _Grid) -> np.ndarray:
    """The volume curve of one of the :data:`RUMBLES`, over the whole loop."""
    if kind == "swell":
        return np.ones(grid.length)
    t = np.arange(grid.step) / grid.step
    # Rises and falls over the first and last tenth of a step.
    pulse = np.clip(np.minimum(t, 1 - t) * 10, 0.0, 1.0) * (1 - 0.5 * t)
    beat = np.zeros(grid.beat)
    for step in RUMBLE_STEPS[kind]:
        beat[step * grid.step : (step + 1) * grid.step] = pulse
    return np.tile(beat, grid.length // grid.beat)


def _low_layer(
    style: str, plan: PatternPlan, kit: Kit, analysis: SourceAnalysis,
    grid: _Grid, amounts: np.ndarray, kick_pos: list[int], rumble_kind: str,
) -> np.ndarray:
    sr = grid.sr
    kicks = _render_hits(plan, kit, grid, ("kick",))
    if style == "breakbeat":
        # A clean synthesized sub-kick under each kick gives weight.
        sub = synth_kick(sr, analysis.root_hz, seconds=0.35, punch=2.0)
        for ev in plan.events:
            if ev.role == "kick":
                place(kicks, sub, grid.position(ev.step, ev.offset), 0.5 * ev.velocity)
        low = kicks
    else:
        # The rumble: the kick's reverb, distorted and darkened, then
        # ducked so that it fills the space between kicks.
        d = float(amounts.mean())
        rumble = process_loop(
            kicks, sr,
            pb.Pedalboard([
                pb.Reverb(room_size=0.9, damping=0.3, wet_level=1.0, dry_level=0.0, width=0.3),
                pb.LowpassFilter(cutoff_frequency_hz=400.0),
                pb.Distortion(drive_db=20.0 + 14.0 * d),
                pb.LowpassFilter(cutoff_frequency_hz=180.0),
                pb.HighpassFilter(cutoff_frequency_hz=28.0),
            ]),
        )
        rumble *= (_duck(kick_pos, grid.length, grid.beat, sr) * _rumble_gate(rumble_kind, grid))[:, None]
        # The rumble peaks at half the kick's peak, so the kick stays on top.
        if np.max(np.abs(rumble)) > 0:
            rumble *= 0.5 * np.max(np.abs(kicks)) / np.max(np.abs(rumble))
        low = kicks + rumble
    destroy = Destruction(amounts, sr, kick_root_hz(analysis) * 4, scale=0.35, crush=False)
    return destroy(low, grid.bar_starts)


def kick_root_hz(analysis: SourceAnalysis) -> float:
    return kick_root(analysis.root_hz)


def _texture_layer(
    style: str, analysis: SourceAnalysis, grid: _Grid, source_tempo: float | None,
    amounts: np.ndarray, drift: np.ndarray, kick_pos: list[int], rng: np.random.Generator,
    pick: int,
) -> tuple[np.ndarray, str]:
    sr = grid.sr
    # Seconds per bar in the source. With a source tempo, that tempo is
    # first doubled or halved to lie nearest the loop tempo, so that
    # the source is stretched as little as possible.
    loop_tempo = grid.bars * 4 * 60.0 * sr / grid.length
    if source_tempo:
        folded = source_tempo * 2.0 ** round(np.log2(loop_tempo / source_tempo))
        src_bar = 4 * 60.0 / folded
    else:
        src_bar = 4 * 60.0 / loop_tempo
    n = grid.bars
    while n > 1 and n * src_bar > analysis.audio.duration:
        n //= 2
    fade = 0.03
    start, length, repeat = choose_segment(analysis, n * src_bar * (1 + fade), pick)
    piece = analysis.audio.data[start : start + length]
    unit = int(round(grid.length * n / grid.bars))
    piece = stretch(piece, int(unit * (1 + fade)))
    piece = make_circular(piece, unit, sr)
    # A short source has few different places. When they run out, the
    # same piece starts at another bar, then half a bar or a beat later.
    beats = 4 * (repeat % n) + (0, 2, 1, 3)[repeat // n % 4]
    piece = np.roll(piece, -beats * grid.beat, axis=0)
    texture = np.tile(piece, (grid.bars // n + 1, 1))[: grid.length]
    note = f"texture from {start / sr:.2f} s of the source ({n} bar{'s' if n > 1 else ''}"
    note += ", repeated" if n < grid.bars else ""
    note += f", starting {beats} beats in)" if beats else ")"

    if style == "techno":
        pulses = int(rng.choice((5, 7, 9, 11)))
        rotation = int(rng.integers(STEPS))
        gate_steps = np.roll(bjorklund(pulses, STEPS), rotation)
        gate = np.zeros(grid.length)
        t = np.arange(int(grid.step * 2)) / sr
        shape = np.exp(-t / (grid.step / sr * 0.9))
        shape[: int(0.002 * sr)] *= np.linspace(0, 1, int(0.002 * sr))
        for step in range(grid.bars * STEPS):
            if gate_steps[step % STEPS]:
                place(gate[:, None], shape[:, None], grid.position(step))
        texture = texture * np.clip(gate, 0, 1)[:, None]
        texture = process_loop(
            texture, sr,
            pb.Pedalboard([
                pb.HighpassFilter(cutoff_frequency_hz=150.0),
                pb.Delay(delay_seconds=3 * grid.step / sr, feedback=0.35, mix=0.3),
            ]),
        )
        texture *= (0.3 + 0.7 * _duck(kick_pos, grid.length, grid.beat, sr))[:, None]
        note += f", gated on {pulses} of 16 steps"
        scale = 1.0
    else:
        lowpass = pb.LowpassFilter(cutoff_frequency_hz=1500.0)
        board = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=80.0),
            lowpass,
            pb.Reverb(room_size=0.7, wet_level=0.35, dry_level=0.8),
        ])

        def open_filter(bar: int) -> None:
            lowpass.cutoff_frequency_hz = float(1500.0 * 4.0 ** drift[bar])

        texture = process_loop(texture, sr, board, grid.bar_starts, open_filter)
        note += ", filtered with reverb"
        scale = 0.6
    destroy = Destruction(amounts, sr, kick_root_hz(analysis) * 8, scale=scale)
    return destroy(texture, grid.bar_starts), note


def render_variation(
    analysis: SourceAnalysis, settings: LoopSettings, style: str, index: int
) -> LoopVariation:
    """Make variation number ``index`` (counted from 1) of one style."""
    sr = analysis.sample_rate
    bars = settings.resolved_bars()
    tempo = style_tempo(analysis.tempo, style, settings.tempo)
    grid = _Grid(bars, tempo, sr)
    seq = np.random.SeedSequence([settings.seed, STYLES.index(style), index])
    pattern_rng, kit_rng, texture_rng = (np.random.default_rng(s) for s in seq.spawn(3))

    # The variations of a style go through the templates in an order
    # shuffled once per style, so that they differ from each other.
    order = np.random.default_rng([settings.seed, STYLES.index(style)]).permutation(
        len(template_names(style))
    )
    template = template_names(style)[order[(index - 1) % len(order)]]
    plan = plan_pattern(
        style, bars, settings.density, settings.drift, pattern_rng, template=template
    )
    kit = build_kit(analysis, style, settings.destruction, kit_rng)
    # Drift also raises the destruction towards the middle of the loop.
    amounts = settings.destruction + plan.drift_curve * (1 - settings.destruction) * 0.6
    kick_pos = [grid.position(e.step, e.offset) for e in plan.events if e.role == "kick"]

    # Each further round starts one rumble later, so that a drum template
    # that comes back meets a different rumble.
    turn = (index - 1) + (index - 1) // len(RUMBLES)
    rumble_kind = RUMBLES[turn % len(RUMBLES)]
    low = _low_layer(style, plan, kit, analysis, grid, amounts, kick_pos, rumble_kind)
    perc = _render_hits(plan, kit, grid, ("snare", "ghost", "hat", "open", "perc"))
    perc = Destruction(amounts, sr, kick_root_hz(analysis) * 4)(perc, grid.bar_starts)
    texture, texture_note = _texture_layer(
        style, analysis, grid, analysis.tempo, amounts, plan.drift_curve, kick_pos, texture_rng,
        pick=index - 1,
    )

    layers = {"low": low, "perc": perc, "texture": texture}
    for name, data in layers.items():
        level = rms(data)
        target = LAYER_RMS_DB[style][name]
        if name == "texture" and not analysis.has_clear_hits:
            target += 3.0  # a drone or texture source is the main character
        if level > 0:
            layers[name] = data * db_to_gain(target) / level
    mix = layers["low"] + layers["perc"] + layers["texture"]
    peak = max(float(np.max(np.abs(a))) for a in [mix, *layers.values()])
    if peak > 0:
        gain = PEAK / peak
        mix = mix * gain
        layers = {k: v * gain for k, v in layers.items()}

    flatness = spectral_flatness(layers["perc"] + layers["texture"], sr)
    rumble_note = f"; {rumble_kind} rumble" if style == "techno" else ""
    notes = []
    if flatness > FLATNESS_WARNING:
        notes.append(
            f"The percussion and texture are mostly shapeless noise (spectral flatness "
            f"{flatness:.2f}, above {FLATNESS_WARNING}). Try less destruction."
        )
    return LoopVariation(
        style=style,
        index=index,
        tempo=tempo,
        bars=bars,
        sample_rate=sr,
        layers=layers,
        mix=mix,
        description=f"{plan.describe()}{rumble_note}; {texture_note}",
        origin=dict(kit.origin),
        flatness=flatness,
        warnings=notes,
    )


def make_loops(analysis: SourceAnalysis, settings: LoopSettings) -> list[LoopVariation]:
    """Make every variation of every requested style."""
    settings.validate()
    out = []
    with warnings.catch_warnings():
        # librosa warns about very short inputs in spectral_flatness;
        # those cases are handled.
        warnings.simplefilter("ignore", UserWarning)
        for style in settings.styles:
            for i in range(1, settings.variations + 1):
                out.append(render_variation(analysis, settings, style, i))
    return out
