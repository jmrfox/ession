from __future__ import annotations

from ession.audio import Audio
from ession.note import Note
from ession.oscillator import Oscillator


class Sequence:
    """An ordered list of notes rendered at a given tempo.

    Parameters
    ----------
    notes:
        List of :class:`Note` objects.
    tempo:
        Beats per minute. Used to convert beat durations
        to seconds.
    oscillator:
        Waveform generator for rendering notes.
    use_seconds:
        If ``True``, note durations are treated as
        absolute seconds instead of beats.
    """

    def __init__(
        self,
        notes: list[Note],
        tempo: float = 120.0,
        oscillator: Oscillator | None = None,
        use_seconds: bool = False,
    ) -> None:
        self.notes = list(notes)
        self.tempo = tempo
        self.oscillator = oscillator or Oscillator()
        self.use_seconds = use_seconds

    def _beat_to_seconds(self, beats: float) -> float:
        return beats * 60.0 / self.tempo

    def _note_duration_s(self, note: Note) -> float:
        if self.use_seconds:
            return note.duration
        return self._beat_to_seconds(note.duration)

    def render(
        self,
        repeat: int = 1,
        sample_rate: int = Audio.DEFAULT_SAMPLE_RATE,
    ) -> Audio:
        """Render the sequence to an Audio object.

        Parameters
        ----------
        repeat:
            Number of times to repeat the sequence.
        sample_rate:
            Samples per second.

        Every note starts at the sample nearest to its exact
        time, counted from the start of the whole result. Notes
        can therefore differ in length by one sample, but the
        rounding never adds up, however long the sequence is or
        however often it repeats.
        """
        if not self.notes:
            return Audio.silence(
                0.0, sample_rate=sample_rate
            )
        # Exact start of every note, and the end of the last one,
        # in beats (or seconds).
        starts = [0.0]
        for note in self.notes:
            starts.append(starts[-1] + note.duration)

        def to_sample(position: float) -> int:
            if not self.use_seconds:
                position = self._beat_to_seconds(position)
            return round(position * sample_rate)

        # A note that comes back with the same length is reused.
        rendered: dict[tuple[int, int], Audio] = {}
        clips: list[Audio] = []
        for turn in range(max(repeat, 1)):
            offset = turn * starts[-1]
            for i, note in enumerate(self.notes):
                n = to_sample(offset + starts[i + 1]) - to_sample(
                    offset + starts[i]
                )
                if (i, n) not in rendered:
                    # The oscillator rounds down, so half a sample is
                    # added to get exactly n samples.
                    rendered[i, n] = self.oscillator.generate(
                        frequency=note.frequency,
                        duration=(n + 0.5) / sample_rate,
                        amplitude=note.amplitude,
                        sample_rate=sample_rate,
                    )
                clips.append(rendered[i, n])
        return Audio.concatenate(*clips)

    @property
    def duration_beats(self) -> float:
        """Total duration in beats."""
        return sum(n.duration for n in self.notes)

    @property
    def duration_seconds(self) -> float:
        """Total duration in seconds."""
        return sum(
            self._note_duration_s(n) for n in self.notes
        )

    def __repr__(self) -> str:
        n = len(self.notes)
        return (
            f"Sequence({n} notes, "
            f"{self.tempo} BPM, "
            f"{self.duration_seconds:.2f}s)"
        )
