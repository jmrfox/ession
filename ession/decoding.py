"""Open any sound file that ession can read.

The library soundfile reads WAV, FLAC, MP3, OGG, AIFF and some others. It
cannot read ``.m4a``, a common format of phones and Apple programs. The
package PyAV can, because it brings its own copy of the FFmpeg decoders. (A
decoder turns a compressed file back into samples.) :func:`readable` changes
such a file into a temporary WAV file, so all other code only needs soundfile.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import av
import soundfile as sf

SOUND_FILES = {".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff", ".aifc", ".w64", ".caf", ".au"}
DECODED = {".m4a", ".aac", ".mp4", ".wma", ".opus", ".alac", ".ac3", ".amr", ".webm"}
"""Files that PyAV reads if soundfile cannot."""
READABLE = SOUND_FILES | DECODED
"""The name endings of all sound files that can be read. For the formats
that can be written, see :attr:`ession.audio.Audio.FORMATS`."""

TAGS = ("title", "artist", "comment", "album", "date", "genre", "copyright")
"""The text tags that are kept."""


class Shape(NamedTuple):
    samplerate: int
    channels: int
    empty: bool


def _needs_decoding(path: Path) -> bool:
    if path.suffix.lower() not in DECODED or not path.is_file():
        return False
    try:
        sf.info(str(path))
    except sf.LibsndfileError:
        return True
    return False


@contextmanager
def _decoded(path: Path) -> Iterator[tuple[av.AudioFrame, Iterator[av.AudioFrame], dict[str, str]]]:
    """The first block of samples, all blocks (with the first), and the text tags.

    An encoder adds a short silence at the start. The decoder removes it if
    the file states its length.
    """
    try:
        with av.open(path, options={"protocol_whitelist": "file"}) as file:
            if not file.streams.audio:
                raise ValueError(f"{path.name} holds no sound")
            stream = file.streams.audio[0]
            frames = file.decode(stream)
            first = next(frames, None)
            if first is None:
                raise ValueError(f"{path.name} holds no sound")

            def blocks() -> Iterator[av.AudioFrame]:
                yield first
                yield from frames

            yield first, blocks(), {k.lower(): v for k, v in (stream.metadata | file.metadata).items()}
    except av.FFmpegError as err:
        raise ValueError(
            f"{path.name} could not be read as sound. It may be damaged, or be "
            "another kind of file with a sound file's name"
        ) from err


def shape(path: str | Path) -> Shape:
    """The sample rate and the number of channels, without reading the whole file."""
    path = Path(path)
    if _needs_decoding(path):
        with _decoded(path) as (first, _, _):
            return Shape(first.sample_rate, first.layout.nb_channels, False)
    info = sf.info(str(path))
    return Shape(info.samplerate, info.channels, info.frames == 0)


@contextmanager
def readable(path: str | Path) -> Iterator[Path]:
    """A file with this sound that soundfile can read.

    This is the file itself if possible. Otherwise it is a WAV file with the
    same samples and text tags, which is deleted at the end of the ``with`` block.
    """
    path = Path(path)
    if not _needs_decoding(path):
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="ession_decoded_", ignore_cleanup_errors=True) as folder:
        wav = Path(folder) / "decoded.wav"
        with _decoded(path) as (first, blocks, tags):
            channels = first.layout.nb_channels
            # RF64 is WAV without its limit of 4 gigabytes.
            with sf.SoundFile(str(wav), "w", first.sample_rate, channels, format="RF64", subtype="FLOAT") as out:
                for name in TAGS:
                    if tags.get(name):
                        setattr(out, name, tags[name])
                same = av.AudioResampler(format="flt")  # only changes how the numbers are stored
                for block in blocks:
                    for part in same.resample(block):
                        out.write(part.to_ndarray().reshape(-1, channels))
        yield wav
