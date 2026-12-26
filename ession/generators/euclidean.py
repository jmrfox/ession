"""Euclidean rhythms.

A Euclidean rhythm spreads a number of beats ("pulses") as
evenly as possible over a number of equal time slots
("steps"). For example, 3 pulses over 8 steps gives the
pattern ``x..x..x.``, where ``x`` is a beat and ``.`` is a
silent step. Many traditional rhythms around the world have
this shape.

The patterns are computed with the Bjorklund algorithm,
which was first written to space out timing pulses in
particle accelerators. Godfried Toussaint showed in 2005
that it also produces these musical rhythms.
"""

from __future__ import annotations

from ession.audio import Audio
from ession.note import Note
from ession.oscillator import Oscillator


def bjorklund(pulses: int, steps: int) -> list[bool]:
    """Spread ``pulses`` beats as evenly as possible over ``steps``.

    Returns a list of ``steps`` booleans, where ``True`` marks
    a beat. The first step is always a beat when ``pulses`` is
    at least 1.

    How it works: start with ``pulses`` groups that each hold
    one beat and ``steps - pulses`` groups that each hold one
    silent step. Repeatedly append one group from the second
    set to each group of the first set, until at most one
    group is left over. Then read all groups in order.

    Raises
    ------
    ValueError
        If ``steps`` is less than 1, or ``pulses`` is
        negative or larger than ``steps``.
    """
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    if not 0 <= pulses <= steps:
        raise ValueError(
            f"pulses must be between 0 and steps ({steps}), "
            f"got {pulses}"
        )
    if pulses == 0:
        return [False] * steps
    if pulses == steps:
        return [True] * steps

    front: list[list[bool]] = [[True] for _ in range(pulses)]
    back: list[list[bool]] = [
        [False] for _ in range(steps - pulses)
    ]
    # Always pair at least once, and only then test whether
    # the remainder is down to one group. Testing first would
    # skip pairing when there is a single silent step, giving
    # "xxx." for 3 over 4 instead of the published "x.xx".
    while True:
        n = min(len(front), len(back))
        paired = [front[i] + back[i] for i in range(n)]
        # Whatever was not paired becomes the new remainder.
        leftover = front[n:] if len(front) > n else back[n:]
        front, back = paired, leftover
        if len(back) <= 1:
            break
    return [step for group in front + back for step in group]


class EuclideanRhythm:
    """A repeating beat pattern made by the Bjorklund algorithm.

    Parameters
    ----------
    pulses:
        Number of beats in one cycle of the pattern.
    steps:
        Number of equal time slots in one cycle.
    rotation:
        Shift the pattern this many steps to the left, so it
        starts at a different point. Negative values shift to
        the right. Rotating does not change the spacing of the
        beats, only where the cycle begins.
    """

    def __init__(
        self,
        pulses: int,
        steps: int,
        rotation: int = 0,
    ) -> None:
        self.pulses = pulses
        self.steps = steps
        self.rotation = rotation
        base = bjorklund(pulses, steps)
        r = rotation % steps
        self.pattern: list[bool] = base[r:] + base[:r]

    def generate_notes(
        self,
        cycles: int = 1,
        pitch: float | str | list[float | str | None] = "C4",
        step_duration: float = 0.25,
        amplitude: float = 1.0,
    ) -> list[Note]:
        """Turn the pattern into a list of Notes.

        Each step becomes one Note of length
        ``step_duration``: a beat becomes a sounding note and
        a silent step becomes a rest.

        Parameters
        ----------
        cycles:
            Number of times to repeat the pattern.
        pitch:
            A single pitch (Hz or note name) used for every
            beat, or a list of pitches. With a list, the beats
            take the pitches in order and start again at the
            beginning of the list when it runs out. This lets
            you lay a melody over the rhythm.
        step_duration:
            Length of one step, in beats. When a beat is a
            quarter note, 0.25 is a sixteenth note.
        amplitude:
            Volume of each sounding note, from 0.0 to 1.0.
        """
        if isinstance(pitch, list):
            if not pitch:
                raise ValueError("pitch list must not be empty")
            pitches = pitch
        else:
            pitches = [pitch]

        notes: list[Note] = []
        hit_index = 0
        for _ in range(cycles):
            for is_beat in self.pattern:
                if is_beat:
                    p = pitches[hit_index % len(pitches)]
                    hit_index += 1
                    notes.append(
                        Note(
                            pitch=p,
                            duration=step_duration,
                            amplitude=amplitude,
                        )
                    )
                else:
                    notes.append(
                        Note(pitch=None, duration=step_duration)
                    )
        return notes

    def generate_audio(
        self,
        cycles: int = 1,
        pitch: float | str | list[float | str | None] = "C4",
        step_duration: float = 0.25,
        amplitude: float = 1.0,
        tempo: float = 120.0,
        oscillator: Oscillator | None = None,
        sample_rate: int = Audio.DEFAULT_SAMPLE_RATE,
    ) -> Audio:
        """Render the pattern directly to Audio.

        The arguments are the same as for
        :meth:`generate_notes`, plus ``tempo`` (beats per
        minute), ``oscillator`` and ``sample_rate``.
        """
        from ession.sequence import Sequence

        notes = self.generate_notes(
            cycles, pitch, step_duration, amplitude
        )
        seq = Sequence(
            notes=notes,
            tempo=tempo,
            oscillator=oscillator or Oscillator(),
        )
        return seq.render(sample_rate=sample_rate)

    def __str__(self) -> str:
        return "".join("x" if b else "." for b in self.pattern)

    def __repr__(self) -> str:
        return (
            f"EuclideanRhythm({self.pulses}, {self.steps}, "
            f"rotation={self.rotation}: {self})"
        )
