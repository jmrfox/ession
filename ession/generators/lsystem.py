"""L-systems (Lindenmayer systems).

An L-system starts from a short piece of text, the "axiom",
and rewrites it again and again with a set of rules. Each
rule says "replace this character with that text". All
characters are replaced at the same time in each round, so
the text grows quickly and repeats its own shape at
different scales, like a fractal. Aristid Lindenmayer
introduced them in 1968 to describe how plants grow.

To make music, the finished text is read from left to right
as a list of instructions, such as "play a note", "move the
pitch up one step" or "make notes shorter". The characters
and what they do are listed in :class:`LSystem`.
"""

from __future__ import annotations

import math
from collections import Counter

from ession.audio import Audio
from ession.note import Note
from ession.oscillator import Oscillator
from ession.pitch import midi_to_freq, note_to_midi

#: Semitone offsets of the major scale, from the root note.
MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
#: Semitone offsets of the major pentatonic scale.
PENTATONIC_SCALE = [0, 2, 4, 7, 9]


class LSystem:
    """Rewrite text with rules, then read it as a melody.

    Parameters
    ----------
    axiom:
        The starting text, for example ``"F"``.
    rules:
        A dictionary from one character to the text that
        replaces it, for example ``{"F": "F+F-F"}``.
        Characters without a rule are copied unchanged.

    How the text is read as music
    -----------------------------
    :meth:`generate_notes` reads the text one character at a
    time and keeps a current pitch and a current duration:

    - A note character (by default ``F`` and ``G``) plays one
      note at the current pitch and duration.
    - ``.`` plays a rest (silence) of the current duration.
    - ``+`` moves the pitch up one step of the scale, and
      ``-`` moves it down one step.
    - ``*`` multiplies the duration by ``duration_factor``
      (longer notes), and ``/`` divides it (shorter notes).
    - ``[`` saves the current pitch and duration, and ``]``
      returns to the last saved pitch and duration. This lets
      a phrase wander away and then come back.
    - Every other character is ignored when reading. Such
      characters are still useful in the rules, as
      placeholders that grow into other text.
    """

    def __init__(self, axiom: str, rules: dict[str, str]) -> None:
        for key in rules:
            if len(key) != 1:
                raise ValueError(
                    f"Each rule must replace one character, "
                    f"got {key!r}"
                )
        self.axiom = axiom
        self.rules = dict(rules)

    def expand(
        self,
        iterations: int,
        max_length: int = 1_000_000,
    ) -> str:
        """Apply the rules ``iterations`` times and return the text.

        Parameters
        ----------
        iterations:
            Number of rewriting rounds. Zero returns the axiom.
        max_length:
            Stop with an error if the text grows longer than
            this many characters. The text often grows
            exponentially (for example it triples every round
            with ``{"F": "F+F-F"}``), so a few extra rounds can
            use a lot of memory.

        Raises
        ------
        ValueError
            If the text grows longer than ``max_length``.
        """
        text = self.axiom
        for i in range(iterations):
            # Work out the new length before building the new
            # text, so an oversized text is never made.
            counts = Counter(text)
            new_length = sum(
                len(self.rules.get(c, c)) * k for c, k in counts.items()
            )
            if new_length > max_length:
                raise ValueError(
                    f"Text would reach {new_length} characters "
                    f"after {i + 1} rounds, more than max_length "
                    f"({max_length}). Use fewer iterations."
                )
            text = "".join(self.rules.get(c, c) for c in text)
        return text

    def generate_notes(
        self,
        iterations: int,
        start_pitch: str | int = "C4",
        scale: list[int] | None = None,
        duration: float = 0.5,
        duration_factor: float = 2.0,
        amplitude: float = 1.0,
        note_symbols: str = "FG",
        max_notes: int | None = None,
        pitch_range: tuple[int, int] | None = (21, 108),
        duration_range: tuple[float, float] | None = (1 / 32, 16.0),
    ) -> list[Note]:
        """Expand the text and read it as a list of Notes.

        Parameters
        ----------
        iterations:
            Number of rewriting rounds (see :meth:`expand`).
        start_pitch:
            Starting pitch, as a note name such as ``"C4"`` or
            a MIDI note number (60 is middle C). This is also
            the root of the scale.
        scale:
            Semitone offsets of the scale within one octave,
            for example :data:`MAJOR_SCALE`. ``+`` and ``-``
            move one place along this scale, and continue into
            the next octave up or down at its ends. ``None``
            means all 12 semitones (each step is one semitone).
        duration:
            Starting note length, in beats.
        duration_factor:
            How much ``*`` lengthens and ``/`` shortens notes.
        amplitude:
            Volume of each note, from 0.0 to 1.0.
        note_symbols:
            The characters that play a note.
        max_notes:
            Stop after this many notes and rests. ``None``
            means no limit. This limits how much of the
            finished text is played, not how far the text
            grows: the whole text is built first, so too many
            ``iterations`` still raise an error.
        pitch_range:
            Lowest and highest allowed pitch, as MIDI note
            numbers. The default, 21 to 108, is the range of a
            piano. Many rules keep moving the pitch the same
            way (``{"F": "F+F"}`` climbs hundreds of steps
            after a few rounds), so a note that would fall
            outside this range is moved by whole octaves until
            it is inside. This keeps its note name (a C stays a
            C). The range must span at least 12 semitones.
            ``None`` means no limit.
        duration_range:
            Shortest and longest allowed note length, in
            beats. Lengths outside it are set to the nearest
            end of the range, so many ``/`` or ``*`` in a row
            cannot make notes that are too short to hear or
            hours long. ``None`` means no limit.

        Raises
        ------
        ValueError
            If the text contains a ``]`` with no matching
            ``[`` before it, a range is invalid, or the text
            grows too long (see :meth:`expand`).
        """
        if scale is None:
            scale = list(range(12))
        if not scale:
            raise ValueError("scale must not be empty")
        if isinstance(start_pitch, str):
            root_midi = note_to_midi(start_pitch)
        else:
            root_midi = int(start_pitch)
        if pitch_range is not None:
            low, high = pitch_range
            if high - low < 12:
                raise ValueError(
                    f"pitch_range must span at least 12 "
                    f"semitones, got {pitch_range}"
                )
        if not duration_factor > 0:
            raise ValueError(
                f"duration_factor must be positive, got {duration_factor}"
            )
        if duration_range is not None:
            shortest, longest = duration_range
            if not 0 < shortest <= longest:
                raise ValueError(
                    f"duration_range must be two positive "
                    f"numbers, smallest first, got {duration_range}"
                )

        def note_length(level: int) -> float:
            # Work from a count of "*" minus "/" rather than
            # multiplying again and again, so long runs of
            # either cannot overflow or round to zero.
            exponent = level * math.log2(duration_factor)
            exponent = max(-1000.0, min(1000.0, exponent))
            length = duration * 2.0**exponent
            if duration_range is not None:
                length = max(shortest, min(longest, length))
            return length

        text = self.expand(iterations)
        degree = 0
        level = 0  # number of "*" minus number of "/"
        saved: list[tuple[int, int]] = []
        notes: list[Note] = []

        for c in text:
            if max_notes is not None and len(notes) >= max_notes:
                break
            if c in note_symbols:
                midi = root_midi + _degree_to_semitones(degree, scale)
                if pitch_range is not None:
                    midi = _fold_into_range(midi, low, high)
                notes.append(
                    Note(
                        pitch=midi_to_freq(midi),
                        duration=note_length(level),
                        amplitude=amplitude,
                    )
                )
            elif c == ".":
                notes.append(
                    Note(pitch=None, duration=note_length(level))
                )
            elif c == "+":
                degree += 1
            elif c == "-":
                degree -= 1
            elif c == "*":
                level += 1
            elif c == "/":
                level -= 1
            elif c == "[":
                saved.append((degree, level))
            elif c == "]":
                if not saved:
                    raise ValueError(
                        "Found ']' without a matching '[' before it"
                    )
                degree, level = saved.pop()
        return notes

    def generate_audio(
        self,
        iterations: int,
        start_pitch: str | int = "C4",
        scale: list[int] | None = None,
        duration: float = 0.5,
        duration_factor: float = 2.0,
        amplitude: float = 1.0,
        note_symbols: str = "FG",
        max_notes: int | None = None,
        pitch_range: tuple[int, int] | None = (21, 108),
        duration_range: tuple[float, float] | None = (1 / 32, 16.0),
        tempo: float = 120.0,
        oscillator: Oscillator | None = None,
        sample_rate: int = Audio.DEFAULT_SAMPLE_RATE,
    ) -> Audio:
        """Render the L-system melody directly to Audio.

        The arguments are the same as for
        :meth:`generate_notes`, plus ``tempo`` (beats per
        minute), ``oscillator`` and ``sample_rate``.
        """
        from ession.sequence import Sequence

        notes = self.generate_notes(
            iterations,
            start_pitch=start_pitch,
            scale=scale,
            duration=duration,
            duration_factor=duration_factor,
            amplitude=amplitude,
            note_symbols=note_symbols,
            max_notes=max_notes,
            pitch_range=pitch_range,
            duration_range=duration_range,
        )
        seq = Sequence(
            notes=notes,
            tempo=tempo,
            oscillator=oscillator or Oscillator(),
        )
        return seq.render(sample_rate=sample_rate)

    def __repr__(self) -> str:
        return f"LSystem(axiom={self.axiom!r}, rules={self.rules!r})"


def _degree_to_semitones(degree: int, scale: list[int]) -> int:
    """Convert a position on the scale to semitones above the root.

    Positions past the end of the scale continue into the next
    octave: with a 7-note scale, position 7 is the root one
    octave (12 semitones) higher, and position -1 is the last
    note of the scale one octave lower.
    """
    octave, index = divmod(degree, len(scale))
    return 12 * octave + scale[index]


def _fold_into_range(midi: int, low: int, high: int) -> int:
    """Move ``midi`` by whole octaves until it is in ``low..high``."""
    if midi > high:
        midi -= 12 * math.ceil((midi - high) / 12)
    elif midi < low:
        midi += 12 * math.ceil((low - midi) / 12)
    return midi
