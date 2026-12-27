from __future__ import annotations

import numpy as np

from ession.audio import Audio


class CellularAutomaton:
    """1D elementary cellular automaton for audio generation.

    Parameters
    ----------
    rule:
        Wolfram rule number (0-255).
    width:
        Number of cells. Avoid powers of two (such as 256) with
        rules 60, 90 and 102: with those widths the pattern erases
        itself after at most ``width`` generations, whatever the
        starting row is, and every later row is empty.
    seed:
        Random seed for :meth:`random_initial` and for the phases
        in :meth:`to_spectral`. It does not change the default
        starting row, which has one live cell in the middle.
    """

    def __init__(
        self,
        rule: int = 30,
        width: int = 257,
        seed: int | None = None,
    ) -> None:
        if not 0 <= rule <= 255:
            raise ValueError(
                f"Rule must be 0-255, got {rule}"
            )
        if width < 1:
            raise ValueError(f"width must be at least 1, got {width}")
        self.rule = rule
        self.width = width
        self.rng = np.random.default_rng(seed)
        self._ruleset = np.array(
            [(rule >> i) & 1 for i in range(8)],
            dtype=np.uint8,
        )

    def _step(self, row: np.ndarray) -> np.ndarray:
        """Compute the next generation."""
        left = np.roll(row, 1)
        right = np.roll(row, -1)
        idx = (left << 2) | (row << 1) | right
        return self._ruleset[idx]

    def run(
        self,
        generations: int,
        initial: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run the CA and return the full grid.

        Returns shape ``(generations, width)`` of 0/1 values.
        ``initial`` is the starting row: ``width`` values, each 0
        or 1. Without it, only the middle cell starts alive.
        """
        if generations < 1:
            raise ValueError(
                f"generations must be at least 1, got {generations}"
            )
        if initial is not None:
            row = np.asarray(initial)
            if row.shape != (self.width,):
                raise ValueError(
                    f"initial must be a list of {self.width} values "
                    f"(the width), got shape {row.shape}"
                )
            if not np.isin(row, (0, 1)).all():
                raise ValueError("initial must contain only 0 and 1")
            row = row.astype(np.uint8)
        else:
            row = np.zeros(self.width, dtype=np.uint8)
            row[self.width // 2] = 1
        grid = np.zeros(
            (generations, self.width), dtype=np.uint8
        )
        grid[0] = row
        for g in range(1, generations):
            row = self._step(row)
            grid[g] = row
        return grid

    def random_initial(self, density: float = 0.5) -> np.ndarray:
        """Generate a random initial row."""
        return (
            self.rng.random(self.width) < density
        ).astype(np.uint8)

    # ── Audio generation ─────────────────────────────────────

    def to_waveform(
        self,
        generations: int,
        initial: np.ndarray | None = None,
        sample_rate: int = Audio.DEFAULT_SAMPLE_RATE,
    ) -> Audio:
        """Map CA grid directly to audio samples.

        Each row is flattened into the waveform
        sequentially. Cell values (0/1) are mapped
        to (-1, +1).
        """
        grid = self.run(generations, initial)
        samples = grid.flatten().astype(np.float64)
        samples = samples * 2.0 - 1.0
        return Audio.from_array(samples, sample_rate)

    def to_spectral(
        self,
        generations: int,
        initial: np.ndarray | None = None,
        sample_rate: int = Audio.DEFAULT_SAMPLE_RATE,
        hop_length: int | None = None,
    ) -> Audio:
        """Treat the CA grid as a spectrogram and invert.

        Rows = time frames, columns = frequency bins.
        Uses ISTFT (the inverse short-time Fourier transform)
        to convert back to audio.

        ``hop_length`` is the number of samples from one row to
        the next. Each row becomes a piece of sound ``width``
        samples long, so the pieces must overlap: the hop length
        can be at most half the width. The default is a quarter
        of the width. For slower rows, use a larger width.
        """
        from scipy.signal import istft

        if self.width < 2:
            raise ValueError("to_spectral needs a width of at least 2")
        if hop_length is None:
            hop_length = max(1, self.width // 4)
        if not 1 <= hop_length <= self.width // 2:
            raise ValueError(
                f"hop_length must be between 1 and half the width "
                f"({self.width // 2}), got {hop_length}. A larger hop "
                "leaves silent gaps between the rows; use a larger "
                "width for slower rows."
            )
        grid = self.run(generations, initial)
        magnitude = grid.astype(np.float64)
        phase = self.rng.uniform(
            -np.pi, np.pi, size=magnitude.shape
        )
        S = magnitude * np.exp(1j * phase)
        _, samples = istft(
            S.T, fs=sample_rate, nperseg=self.width,
            noverlap=self.width - hop_length,
        )
        # A single row with an even width gives no samples at all.
        peak = np.max(np.abs(samples)) if samples.size else 0.0
        if peak > 0:
            samples = samples / peak
        return Audio.from_array(samples, sample_rate)

    def to_note_triggers(
        self,
        generations: int,
        cell_index: int | None = None,
        initial: np.ndarray | None = None,
    ) -> list[bool]:
        """Extract a trigger pattern from one cell.

        Returns a list of booleans: True when the
        cell is alive, False when dead. Useful as a
        rhythmic pattern. The default is the middle cell,
        which is the one that starts alive when ``initial``
        is not given.
        """
        if cell_index is None:
            cell_index = self.width // 2
        grid = self.run(generations, initial)
        return [bool(v) for v in grid[:, cell_index]]

    def __repr__(self) -> str:
        return (
            f"CellularAutomaton(rule={self.rule}, "
            f"width={self.width})"
        )
