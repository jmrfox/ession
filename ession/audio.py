from __future__ import annotations

from pathlib import Path
from typing import Self

import numpy as np
import soundfile as sf

from ession.decoding import TAGS, readable


class Audio:
    """Base class for audio data."""

    DEFAULT_SAMPLE_RATE = 44100

    FORMATS = ("wav", "flac", "mp3")
    """File formats that :meth:`write` handles. :meth:`read` handles more:
    see :data:`ession.decoding.READABLE`.

    WAV and FLAC store every sample exactly (FLAC compresses without
    losing anything). MP3 throws away detail the ear is unlikely to
    notice, and MP3 files usually carry a short silence at the start
    and end, so an MP3 of a loop does not loop cleanly.
    """

    TAGS = TAGS
    """Tag names that :meth:`read` keeps and :meth:`write` writes."""

    def __init__(
        self,
        data: np.ndarray,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        bit_depth: int = 16,
    ) -> None:
        if data.ndim == 1:
            data = data[:, np.newaxis]
        if data.ndim != 2 or data.shape[1] not in (1, 2):
            raise ValueError(f"Expected mono or stereo, got {data.shape}")
        self.data = data.astype(np.float64)
        self.sample_rate = sample_rate
        self.bit_depth = bit_depth
        self.metadata: dict[str, str] = {}
        """Text tags such as ``title``, ``artist`` and ``comment``.
        :meth:`read` fills them from the file and :meth:`write` writes
        them; see :attr:`TAGS` for the names that are kept."""

    # ── Factory methods ──────────────────────────────────────────

    @classmethod
    def from_array(
        cls,
        data: np.ndarray,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        bit_depth: int = 16,
    ) -> Self:
        return cls(data, sample_rate, bit_depth)

    @classmethod
    def read(cls, path: str | Path) -> Self:
        """Read an audio file into an Audio object.

        WAV, FLAC, MP3, M4A, OGG, AIFF and some other files can be read
        (see :data:`ession.decoding.READABLE`).
        Text tags (title, artist, comment and others in :attr:`TAGS`)
        are kept in :attr:`metadata`.
        The bit depth (how precisely each sample is stored) is taken
        from the file, so writing the result back keeps that precision.
        Files with more precision than 24 bits (32-bit whole numbers or
        64-bit decimals) are marked 32, which writes them back as 32-bit
        float. All other files (16 bits or fewer, or compressed formats)
        are marked 16.
        """
        with readable(path) as sound, sf.SoundFile(str(sound)) as f:
            data = f.read(dtype="float64")
            sr = f.samplerate
            subtype = f.subtype if sound == Path(path) else "compressed"
            tags = f.copy_metadata()
        bit_depth = {
            "PCM_24": 24, "PCM_32": 32, "FLOAT": 32, "DOUBLE": 32
        }.get(subtype, 16)
        audio = cls(data, sr, bit_depth)
        audio.metadata = {k: v for k, v in tags.items() if k in cls.TAGS and v}
        return audio

    @classmethod
    def silence(
        cls,
        duration: float,
        channels: int = 1,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        bit_depth: int = 16,
    ) -> Self:
        n_samples = int(duration * sample_rate)
        data = np.zeros((n_samples, channels), dtype=np.float64)
        return cls(data, sample_rate, bit_depth)

    # ── Properties ───────────────────────────────────────────────

    @property
    def duration(self) -> float:
        return len(self) / self.sample_rate

    @property
    def channels(self) -> int:
        return self.data.shape[1]

    @property
    def is_mono(self) -> bool:
        return self.channels == 1

    @property
    def is_stereo(self) -> bool:
        return self.channels == 2

    # ── I/O ──────────────────────────────────────────────────────

    def write(self, path: str | Path, format: str | None = None) -> Path:
        """Write the sound to a WAV, FLAC or MP3 file.

        The format is taken from ``format`` if given, otherwise from
        the file name's extension (``.wav``, ``.flac`` or ``.mp3``).
        Missing folders are created.

        WAV keeps the bit depth (16, 24 or 32). FLAC can store at most
        24 bits, so 32-bit sound is written to FLAC as 24-bit. MP3
        ignores the bit depth; it loses some detail and adds a short
        silence at the edges, so MP3 loops do not repeat seamlessly.

        The tags in :attr:`metadata` are written into the file in all
        three formats.
        """
        path = Path(path)
        fmt = (format or path.suffix.lstrip(".")).lower()
        if fmt not in self.FORMATS:
            raise ValueError(
                f"Unknown audio format {fmt!r}; use one of {self.FORMATS}"
            )
        subtype_map = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}
        subtype = subtype_map.get(self.bit_depth)
        if subtype is None:
            raise ValueError(f"Bad bit_depth {self.bit_depth}; use 16/24/32")
        if fmt == "flac" and subtype == "FLOAT":
            subtype = "PCM_24"
        if fmt == "mp3":
            subtype = "MPEG_LAYER_III"
        path.parent.mkdir(parents=True, exist_ok=True)
        with sf.SoundFile(
            str(path), "w", self.sample_rate, self.channels,
            format=fmt.upper(), subtype=subtype,
        ) as f:
            for key, value in self.metadata.items():
                if key in self.TAGS and value:
                    setattr(f, key, value)
            f.write(self.data)
        return path

    # ── Channels ─────────────────────────────────────────────────

    def to_mono(self) -> Audio:
        """Return a mono copy, tags included. Stereo is mixed down by averaging."""
        data = self.data.mean(axis=1) if self.is_stereo else self.data[:, 0]
        out = Audio(data.copy(), self.sample_rate, self.bit_depth)
        out.metadata = dict(self.metadata)
        return out

    def to_stereo(self) -> Audio:
        """Return a stereo copy, tags included. Mono is copied to both channels."""
        if self.is_stereo:
            data = self.data.copy()
        else:
            data = np.repeat(self.data, 2, axis=1)
        out = Audio(data, self.sample_rate, self.bit_depth)
        out.metadata = dict(self.metadata)
        return out

    # ── Manipulation ─────────────────────────────────────────────

    def normalize(self, peak: float = 1.0) -> Self:
        """Scale the clip so that its loudest sample is ``peak``.

        Changes the clip itself and returns it. A clip that is
        silent or has no samples is left unchanged.
        """
        if len(self) == 0:
            return self
        max_val = np.max(np.abs(self.data))
        if max_val == 0:
            return self
        self.data = self.data * (peak / max_val)
        return self

    def trim(self, start: float = 0.0, end: float | None = None) -> Audio:
        start_sample = int(start * self.sample_rate)
        if end is not None:
            end_sample = int(end * self.sample_rate)
        else:
            end_sample = len(self)
        return Audio(
            self.data[start_sample:end_sample].copy(),
            self.sample_rate,
            self.bit_depth,
        )

    @staticmethod
    def concatenate(*clips: Audio) -> Audio:
        if not clips:
            raise ValueError("Need at least one Audio to concatenate")
        sr = clips[0].sample_rate
        bd = clips[0].bit_depth
        ch = clips[0].channels
        for c in clips[1:]:
            if c.sample_rate != sr:
                raise ValueError("Sample rates must match")
            if c.channels != ch:
                raise ValueError("Channel counts must match")
        data = np.concatenate(
            [c.data for c in clips],
            axis=0,
        )
        return Audio(data, sr, bd)

    @staticmethod
    def mix(*clips: Audio, levels: list[float] | None = None) -> Audio:
        if not clips:
            raise ValueError("Need at least one Audio to mix")
        sr = clips[0].sample_rate
        bd = clips[0].bit_depth
        ch = clips[0].channels
        for c in clips[1:]:
            if c.sample_rate != sr:
                raise ValueError("Sample rates must match")
            if c.channels != ch:
                raise ValueError("Channel counts must match")
        if levels is None:
            levels = [1.0] * len(clips)
        if len(levels) != len(clips):
            raise ValueError(
                f"Got {len(levels)} levels for {len(clips)} clips; "
                "give one level per clip"
            )
        max_len = max(len(c) for c in clips)
        mixed = np.zeros((max_len, ch), dtype=np.float64)
        for clip, level in zip(clips, levels):
            mixed[: len(clip)] += clip.data * level
        return Audio(mixed, sr, bd)

    # ── Visualization ────────────────────────────────────────────

    def plot(
        self,
        title: str = "Waveform",
        ax: object | None = None,
    ) -> object:
        import matplotlib.pyplot as plt

        t = np.arange(len(self)) / self.sample_rate
        show = ax is None
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 3))
        else:
            fig = ax.get_figure()
        for ch in range(self.channels):
            if self.is_mono:
                label = "mono"
            else:
                label = "left" if ch == 0 else "right"
            ax.plot(t, self.data[:, ch], linewidth=0.5, label=label)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.set_title(title)
        ax.set_xlim(0, self.duration)
        ax.set_ylim(-1.05, 1.05)
        if self.is_stereo:
            ax.legend(loc="upper right")
        if show:
            plt.tight_layout()
            plt.show()
        return fig

    # ── Dunder methods ───────────────────────────────────────────

    def __len__(self) -> int:
        return self.data.shape[0]

    def __repr__(self) -> str:
        ch_str = "mono" if self.is_mono else "stereo"
        return (
            f"Audio({self.duration:.3f}s, {self.sample_rate}Hz, "
            f"{ch_str}, {self.bit_depth}-bit)"
        )
