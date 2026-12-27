"""Drum patterns for the loop lab.

A bar is divided into 16 equal **steps** (sixteenth notes; 4 steps make
one beat). A pattern says on which steps each **role** plays. The
roles are:

- ``kick``: the bass drum.
- ``snare``: the main backbeat hit (snare or clap).
- ``ghost``: quiet snare hits between the main ones.
- ``hat``: short high hits (closed hi-hat).
- ``open``: longer high hits (open hi-hat), used on the offbeat.
- ``perc``: extra percussion on a Euclidean rhythm.

Patterns are written as text, one character per step:

- ``x`` always plays,
- ``o`` plays only if the density setting is high enough,
- ``g`` is a quiet ghost hit, also controlled by density,
- ``.`` is silent.

Randomness is used only to choose between musical options: which
template, how much swing, which optional hits come in first as density
rises, and (with drift) which variation is applied to a bar. It never
decides the sound itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ession.generators.euclidean import bjorklund

STEPS = 16
"""Steps in one bar."""

BREAKBEAT_TEMPLATES: dict[str, dict[str, str]] = {
    # Loosely after the most sampled funk and soul breaks.
    "amen": {"kick": "x.x.......xx....", "snare": "....x..g.g..x..g"},
    "two-step": {"kick": "x.........x.....", "snare": "..g.x..g...gx.g."},
    "think": {"kick": "x.....x...x.....", "snare": "....x..g....x..g"},
    "funky": {"kick": "x.o...x...x..o..", "snare": "....x..g.g..x.g."},
    "rolling": {"kick": "x.........x.o...", "snare": "....x..g.g.gx..g"},
    "halftime": {"kick": "x.....o...x.....", "snare": "........x.....g."},
}
BREAKBEAT_HATS = "xoxoxoxoxoxoxoxo"

TECHNO_TEMPLATES: dict[str, dict[str, str]] = {
    "driving": {"kick": "x...x...x...x...", "snare": "....x.......x..."},
    "rolling": {"kick": "x...x...x...x...", "snare": "................"},
    "stomp": {"kick": "x...x...x...x.o.", "snare": "....o.......x..."},
    "pressure": {"kick": "x...x...x...x...", "snare": "....o.......o..o"},
}
TECHNO_OPEN = "..x...x...x...x."
TECHNO_HATS = "oooooooooooooooo"

SWING_CHOICES = (0.0, 0.1, 0.2)
"""Breakbeat swing: how far (in fractions of a step) every second
sixteenth note is delayed."""

EUCLID_CHOICES = (3, 5, 7)
"""Number of perc hits per bar, spread evenly by the Bjorklund algorithm."""

MUTATIONS = ("fill", "drop_kick", "ratchet", "alt_sound", "busier")
"""Changes that drift can apply to a single bar."""


@dataclass(frozen=True)
class Event:
    """One hit in a loop.

    Attributes
    ----------
    step:
        Step number from the start of the loop (bar * 16 + step in bar).
    role:
        Which sound plays (see the module notes).
    velocity:
        Loudness from 0 to 1.
    offset:
        Shift in fractions of a step, for swing and quick repeats.
    alt:
        True to use the role's alternate sound instead of its main one.
    """

    step: int
    role: str
    velocity: float
    offset: float = 0.0
    alt: bool = False


@dataclass
class PatternPlan:
    """Everything that was chosen for one variation's pattern."""

    template: str
    swing: float
    euclid_pulses: int
    euclid_rotation: int
    events: list[Event]
    mutations: dict[int, list[str]]
    drift_curve: np.ndarray
    """Drift amount for each bar, from 0 to 1 (see :func:`drift_curve`)."""

    def describe(self) -> str:
        parts = [f"template {self.template}"]
        if self.swing:
            parts.append(f"swing {self.swing:.0%}")
        parts.append(f"perc {self.euclid_pulses} of 16")
        changed = {b: m for b, m in self.mutations.items() if m}
        if changed:
            parts.append(
                "bar changes: "
                + ", ".join(f"{b + 1}: {'+'.join(m)}" for b, m in changed.items())
            )
        return "; ".join(parts)


def drift_curve(bars: int, drift: float) -> np.ndarray:
    """How strongly each bar drifts away from the basic loop.

    The curve is ``drift * sin(pi * bar / bars) ** 2``: zero in the first
    bar, largest in the middle and small again in the last bar, so the
    end of the loop leads smoothly back into its start. With drift 0
    every bar is the same.
    """
    b = np.arange(bars)
    return drift * np.sin(np.pi * b / bars) ** 2


def template_names(style: str) -> list[str]:
    """The template names for a style, in alphabetical order."""
    if style == "breakbeat":
        return sorted(BREAKBEAT_TEMPLATES)
    if style == "techno":
        return sorted(TECHNO_TEMPLATES)
    raise ValueError(f"Unknown style {style!r}; use 'breakbeat' or 'techno'")


def _line(
    text: str, role: str, density: float, priorities: np.ndarray
) -> list[tuple[int, str, float]]:
    """Read one line of a template into (step, role, velocity) tuples."""
    out = []
    for step, char in enumerate(text):
        if char == "x":
            out.append((step, role, 1.0 if step % 4 == 0 else 0.85))
        elif char in "og" and priorities[step] < density:
            if char == "g":
                out.append((step, "ghost", 0.35))
            else:
                out.append((step, role, 0.7))
    return out


def _accent_hats(events: list[tuple[int, str, float]]) -> list[tuple[int, str, float]]:
    """Hats are louder on the beat than between beats."""
    out = []
    for step, role, vel in events:
        if role == "hat":
            vel = 0.8 if step % 4 == 0 else (0.6 if step % 2 == 0 else 0.45)
        out.append((step, role, vel))
    return out


def plan_pattern(
    style: str,
    bars: int,
    density: float,
    drift: float,
    rng: np.random.Generator,
    template: str | None = None,
) -> PatternPlan:
    """Choose a pattern for one variation and write out all its events.

    ``density`` (0 to 1) sets how many optional hits play. ``drift``
    (0 to 1) sets how much single bars may change; see
    :func:`drift_curve`. ``template`` names the template to use; if it
    is None, one is chosen at random.
    """
    names = template_names(style)
    if template is None:
        template = names[rng.integers(len(names))]
    elif template not in names:
        raise ValueError(f"Unknown template {template!r} for {style}; use {names}")
    if style == "breakbeat":
        lines = dict(BREAKBEAT_TEMPLATES[template])
        lines["hat"] = BREAKBEAT_HATS
        swing = float(rng.choice(SWING_CHOICES))
    else:
        lines = dict(TECHNO_TEMPLATES[template])
        lines["open"] = TECHNO_OPEN
        lines["hat"] = TECHNO_HATS
        swing = 0.0

    pulses = int(rng.choice(EUCLID_CHOICES))
    rotation = int(rng.integers(STEPS))
    euclid = np.roll(bjorklund(pulses, STEPS), rotation)
    lines["perc"] = "".join("o" if on else "." for on in euclid)

    # One priority per role and step: an optional hit plays when its
    # priority is below the density, so raising the density only adds
    # hits and never swaps them for others.
    priorities = {role: rng.random(STEPS) for role in sorted(lines)}
    base: list[tuple[int, str, float]] = []
    for role in sorted(lines):
        base += _line(lines[role], role, density, priorities[role])
    base = _accent_hats(base)
    # Perc sits under the other parts.
    base = [(s, r, v * 0.7 if r == "perc" else v) for s, r, v in base]

    curve = drift_curve(bars, drift)
    events: list[Event] = []
    mutations: dict[int, list[str]] = {}
    for bar in range(bars):
        chosen: list[str] = []
        amount = curve[bar]
        if rng.random() < amount:
            chosen.append(str(rng.choice(MUTATIONS)))
            if rng.random() < amount**2:
                second = str(rng.choice(MUTATIONS))
                if second not in chosen:
                    chosen.append(second)
        mutations[bar] = chosen
        bar_events = _mutate(
            base, chosen, style, density, amount, priorities, lines, rng
        )
        for step, role, vel, offset, alt in bar_events:
            if swing and step % 2 == 1:
                offset += swing
            events.append(Event(bar * STEPS + step, role, vel, offset, alt))

    return PatternPlan(
        template=template,
        swing=swing,
        euclid_pulses=pulses,
        euclid_rotation=rotation,
        events=events,
        mutations=mutations,
        drift_curve=curve,
    )


def _mutate(
    base: list[tuple[int, str, float]],
    chosen: list[str],
    style: str,
    density: float,
    amount: float,
    priorities: dict[str, np.ndarray],
    lines: dict[str, str],
    rng: np.random.Generator,
) -> list[tuple[int, str, float, float, bool]]:
    """Apply the bar changes chosen by drift to one bar's events."""
    events = [(s, r, v, 0.0, False) for s, r, v in base]
    for name in chosen:
        if name == "fill":
            # A snare run over the last beat, getting louder.
            events = [e for e in events if not (e[0] >= 12 and e[1] in ("snare", "ghost"))]
            role = "snare"
            for i, step in enumerate(range(12, 16)):
                events.append((step, role, 0.45 + 0.15 * i, 0.0, False))
        elif name == "drop_kick":
            # Breakdown bar: kicks rest, except the first one in techno.
            events = [
                e for e in events
                if e[1] != "kick" or (style == "techno" and e[0] == 0)
            ]
        elif name == "ratchet":
            # One hat or snare hit becomes a quick triple.
            candidates = [e for e in events if e[1] in ("hat", "snare")]
            if candidates:
                s, r, v, o, a = candidates[rng.integers(len(candidates))]
                for k in (1, 2):
                    events.append((s, r, v * (0.8 - 0.15 * k), o + k / 3, a))
        elif name == "alt_sound":
            events = [
                (s, r, v, o, r in ("snare", "perc", "ghost")) for s, r, v, o, _ in events
            ]
        elif name == "busier":
            extra = min(1.0, density + 0.4 * amount + 0.2)
            busier = []
            for role, text in lines.items():
                busier += _line(text, role, extra, priorities[role])
            busier = _accent_hats(busier)
            have = {(s, r) for s, r, *_ in events}
            events += [
                (s, r, v * 0.7 if r == "perc" else v, 0.0, False)
                for s, r, v in busier if (s, r) not in have and r != "kick"
            ]
    return sorted(events, key=lambda e: (e[0], e[1], e[3]))
