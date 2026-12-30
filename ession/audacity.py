"""Write an Audacity project file from a list of tracks.

Audacity is a free program for editing and mixing sound. This module does
not start or control it. It writes a project file with the extension
``.aup3``, which a person can then open. Audacity 3.7 opens the file
directly. Audacity 4 first makes a converted copy with the extension
``.aup4`` and leaves the original as it is.

An ``.aup3`` file is an SQLite database (one file that holds tables of
data). Three things in it matter here:

- The table ``sampleblocks`` holds the sound, cut into blocks of at most
  262,144 samples. Next to each block are summaries (the lowest, highest
  and typical level of short stretches), from which Audacity draws the
  waveform without reading every sample.
- The table ``project`` holds one description of the project: tempo,
  tracks, volumes and which blocks belong to which track. It has the
  structure of an XML document (nested elements with named values), but is
  stored in a compact binary form.
- The same table holds the dictionary: a numbered list of the names used in
  the description, so that each name is stored only once.
"""

from __future__ import annotations

import math
import os
import sqlite3
import struct
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from ession.audio import Audio
from ession.decoding import readable, shape

EXTENSION = ".aup3"

APPLICATION_ID = int.from_bytes(b"AUDY", "big")
"""The number in the database header that marks an Audacity project."""

FORMAT_VERSION = 0x03070000
"""Audacity 3.7. Older versions refuse the file, and a lower number would
make Audacity 3.7 ask whether to update the project."""

BLOCK = 262_144
"""Samples in a full block: one mebibyte of 32-bit numbers."""

FLOAT = 0x0004000F
"""Audacity's code for samples stored as 32-bit decimal numbers."""

TAG_NAMES = {
    "title": "TITLE", "artist": "ARTIST", "comment": "COMMENTS", "album": "ALBUM",
    "date": "YEAR", "genre": "GENRE", "copyright": "Copyright",
}
"""Audacity's names for the text tags that :class:`Audio` keeps."""

_TABLES = """
CREATE TABLE project (id INTEGER PRIMARY KEY, dict BLOB, doc BLOB);
CREATE TABLE autosave (id INTEGER PRIMARY KEY, dict BLOB, doc BLOB);
CREATE TABLE sampleblocks (
  blockid INTEGER PRIMARY KEY AUTOINCREMENT, sampleformat INTEGER,
  summin REAL, summax REAL, sumrms REAL,
  summary256 BLOB, summary64k BLOB, samples BLOB);
"""


@dataclass
class Track:
    """One track of a project.

    ``audio`` is mono or stereo sound, or the path of a sound file. A file is
    read in parts, so a long one does not have to fit into memory. ``volume``
    multiplies the samples: 1 leaves the level as it is. ``pan`` is the
    left-right position, from -1 (left) to 1 (right). ``start`` is in seconds
    and is rounded to a whole sample. A track with ``muted`` set is in the
    project but is not heard until the mute button is released.
    """

    name: str
    audio: Audio | str | Path
    volume: float = 1.0
    pan: float = 0.0
    start: float = 0.0
    muted: bool = False

    def validate(self) -> None:
        if not (math.isfinite(self.volume) and self.volume >= 0):
            raise ValueError(f"Track {self.name!r}: the volume must be 0 or more, not {self.volume}")
        if not -1 <= self.pan <= 1:
            raise ValueError(f"Track {self.name!r}: the position must be from -1 to 1, not {self.pan}")
        if not (math.isfinite(self.start) and self.start >= 0):
            raise ValueError(f"Track {self.name!r}: the start must be 0 seconds or later, not {self.start}")


class _Document:
    """Builds the binary description and its dictionary of names."""

    def __init__(self) -> None:
        self.names: dict[str, int] = {}
        # Type 0 states the size of a character in bytes. 1 means UTF-8.
        self.dictionary = bytearray(b"\x00\x01")
        self.body = bytearray()

    def _name(self, kind: int, name: str) -> None:
        if name not in self.names:
            self.names[name] = len(self.names)
            raw = name.encode()
            self.dictionary += struct.pack("<BHH", 15, self.names[name], len(raw)) + raw
        self.body += struct.pack("<BH", kind, self.names[name])

    def start(self, tag: str, **values) -> None:
        self._name(1, tag)
        for name, value in values.items():
            self.value(name, value)

    def end(self, tag: str) -> None:
        self._name(2, tag)

    def value(self, name: str, value: str | bool | int | float) -> None:
        if isinstance(value, str):
            raw = value.encode("utf-8", "replace")
            self._name(3, name)
            self.body += struct.pack("<i", len(raw)) + raw
        elif isinstance(value, bool):  # before int, because a bool is an int
            self._name(5, name)
            self.body += struct.pack("<?", value)
        elif isinstance(value, int):
            self._name(7, name)
            self.body += struct.pack("<q", value)
        else:
            self._name(10, name)
            # The last number is how many digits a text version would show.
            self.body += struct.pack("<di", value, -1)


def summarize(samples: np.ndarray) -> tuple[float, float, float, bytes, bytes]:
    """The lowest, highest and typical level of a block, and its two summaries.

    The typical level is the RMS (the square root of the mean of the squared
    samples). The first summary has one row of these three numbers for every
    256 samples, the second one row for every 65,536 samples.
    """
    rows = -(-len(samples) // 65536)
    short = -(-len(samples) // 256)
    starts = np.arange(short) * 256
    counts = np.minimum(len(samples) - starts, 256)
    squares = np.add.reduceat(samples.astype(np.float64) ** 2, starts)
    # Audacity expects a multiple of 256 rows. Unused rows have the lowest
    # and highest possible numbers swapped, so that they change no result.
    largest = np.finfo(np.float32).max
    fine = np.empty((rows * 256, 3), dtype="<f4")
    fine[:] = (largest, -largest, 0)
    fine[:short, 0] = np.minimum.reduceat(samples, starts)
    fine[:short, 1] = np.maximum.reduceat(samples, starts)
    fine[:short, 2] = np.sqrt(squares / counts)
    coarse = np.empty((rows, 3), dtype="<f4")
    starts = np.arange(rows) * 65536
    coarse[:, 0] = fine[:, 0].reshape(rows, 256).min(axis=1)
    coarse[:, 1] = fine[:, 1].reshape(rows, 256).max(axis=1)
    coarse[:, 2] = np.sqrt(
        np.add.reduceat(squares, np.arange(rows) * 256) / np.minimum(len(samples) - starts, 65536)
    )
    rms = math.sqrt(squares.sum() / len(samples))
    return float(samples.min()), float(samples.max()), rms, fine.tobytes(), coarse.tobytes()


def _shape(audio: Audio | str | Path) -> tuple[int, int]:
    """The sample rate and the number of channels."""
    if isinstance(audio, Audio):
        return audio.sample_rate, audio.channels
    return shape(audio)[:2]


def _parts(audio: Audio | str | Path) -> Iterator[np.ndarray]:
    """The sound in blocks, one row for each sample and one column for each channel."""
    if isinstance(audio, Audio):
        for i in range(0, len(audio), BLOCK):
            yield audio.data[i:i + BLOCK].astype("<f4")
    else:
        with readable(audio) as sound, sf.SoundFile(str(sound)) as file:
            while len(part := file.read(BLOCK, dtype="float32", always_2d=True)):
                yield part.astype("<f4")


def _write_sound(db: sqlite3.Connection, track: Track, channels: int) -> list[list[tuple[int, int]]]:
    """Store the samples. Returns, for each channel, the number and length of its blocks."""
    blocks: list[list[tuple[int, int]]] = [[] for _ in range(channels)]
    for part in _parts(track.audio):
        if not np.isfinite(part).all():
            raise ValueError(f"Track {track.name!r} has samples that are not finite numbers")
        for channel in range(channels):
            samples = np.ascontiguousarray(part[:, channel])
            row = db.execute(
                "INSERT INTO sampleblocks (sampleformat, summin, summax, sumrms, summary256,"
                " summary64k, samples) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (FLOAT, *summarize(samples), samples.tobytes()),
            )
            blocks[channel].append((row.lastrowid, len(samples)))
    return blocks


def _describe_track(
    doc: _Document, track: Track, rate: int, tempo: float, blocks: list[list[tuple[int, int]]]
) -> None:
    """A stereo track is two ``wavetrack`` elements, and ``linked`` joins them."""
    stereo = len(blocks) == 2
    for channel, own in enumerate(blocks):
        doc.start(
            "wavetrack", name=track.name, isSelected=False, channel=channel if stereo else 2,
            linked=3 if stereo and channel == 0 else 0, mute=track.muted, solo=False,
            rate=float(rate), gain=float(track.volume), pan=float(track.pan), sampleformat=FLOAT,
        )
        if own:
            # rawAudioTempo is the tempo at which the clip plays at its own speed.
            doc.start(
                "waveclip", offset=round(track.start * rate) / rate, trimLeft=0.0, trimRight=0.0,
                centShift=0, pitchAndSpeedPreset=0, rawAudioTempo=tempo, clipStretchRatio=1.0,
                name=track.name,
            )
            doc.start(
                "sequence", maxsamples=BLOCK, sampleformat=FLOAT, effectivesampleformat=FLOAT,
                numsamples=sum(length for _, length in own),
            )
            at = 0
            for number, length in own:
                doc.start("waveblock", start=at, length=length, blockid=number)
                doc.end("waveblock")
                at += length
            doc.end("sequence")
            doc.start("envelope", numpoints=0)
            doc.end("envelope")
            doc.end("waveclip")
        doc.end("wavetrack")


def _fill(
    db: sqlite3.Connection, tracks: Sequence[Track], tempo: float, sample_rate: int,
    tags: Mapping[str, str],
) -> None:
    db.execute("PRAGMA page_size = 65536")
    db.execute("PRAGMA journal_mode = OFF")  # a file that fails is deleted anyway
    db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
    db.execute(f"PRAGMA user_version = {FORMAT_VERSION}")
    db.executescript(_TABLES)
    doc = _Document()
    doc.start(
        "project", xmlns="http://audacity.sourceforge.net/xml/", version="1.3.0",
        audacityversion="3.7.0", rate=float(sample_rate), time_signature_tempo=tempo,
        time_signature_upper=4, time_signature_lower=4,
    )
    doc.start("tags")
    for name, text in tags.items():
        if text:
            doc.start("tag", name=TAG_NAMES.get(name, name), value=text)
            doc.end("tag")
    doc.end("tags")
    for track in tracks:
        rate, channels = _shape(track.audio)
        if channels not in (1, 2):
            raise ValueError(f"Track {track.name!r} has {channels} channels; use mono or stereo")
        blocks = _write_sound(db, track, channels)
        _describe_track(doc, track, rate, tempo, blocks)
    doc.end("project")
    db.execute(
        "INSERT INTO project (id, dict, doc) VALUES (1, ?, ?)", (doc.dictionary, doc.body)
    )
    db.commit()


def write_project(
    path: str | Path, tracks: Sequence[Track], tempo: float = 120.0,
    sample_rate: int = Audio.DEFAULT_SAMPLE_RATE, tags: Mapping[str, str] | None = None,
    overwrite: bool = False,
) -> Path:
    """Write tracks to one Audacity project file and return its path.

    ``tempo`` is in quarter-note beats per minute. ``sample_rate`` is the
    rate of the project, at which Audacity plays and exports. A track whose
    sound has another rate keeps its own rate, and Audacity converts it while
    playing. ``tags`` are the texts of the project's metadata, with the names
    in :attr:`Audio.TAGS`.

    Samples are stored as 32-bit decimal numbers, which hold 16-bit and
    24-bit sound exactly. An existing file is replaced only with
    ``overwrite=True``, and only after the new one is complete.
    """
    path = Path(path)
    if path.suffix.lower() != EXTENSION:
        raise ValueError(f"The name of the project must end in {EXTENSION}, not {path.name!r}")
    if not tracks:
        raise ValueError("A project needs at least one track")
    if not (math.isfinite(tempo) and tempo > 0):
        raise ValueError(f"The tempo must be more than 0, not {tempo}")
    if sample_rate <= 0:
        raise ValueError(f"The sample rate must be more than 0, not {sample_rate}")
    for track in tracks:
        track.validate()
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. Choose another name, or allow replacing it.")
    changes = path.with_name(path.name + "-wal")
    if changes.exists() and changes.stat().st_size:
        raise FileExistsError(
            f"{path} seems to be open in Audacity, or was not closed properly: there is a file "
            f"{path.name}-wal with changes that belong to it. Close the project first."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(suffix=".part", prefix="ession-", dir=path.parent)
    os.close(handle)
    part = Path(name)
    try:
        with closing(sqlite3.connect(part)) as db:
            try:
                _fill(db, tracks, float(tempo), int(sample_rate), tags or {})
            except sqlite3.Error as err:  # for example a full disk
                raise OSError(f"{path} could not be written: {err}") from err
        if overwrite:
            try:
                part.replace(path)
            except OSError as err:
                raise OSError(
                    f"{path} could not be replaced, and is unchanged. It may be open in Audacity or "
                    f"another program. Close it there first. ({err.strerror})"
                ) from err
        else:
            # A hard link fails if the name was taken in the meantime.
            try:
                os.link(part, path)
            except FileExistsError:
                raise
            except OSError:  # some disks have no hard links
                if path.exists():
                    raise FileExistsError(f"{path} already exists.") from None
                part.rename(path)
    finally:
        part.unlink(missing_ok=True)
    return path


# ── Reading back ────────────────────────────────────────────────


def _opened(path: str | Path) -> sqlite3.Connection:
    """The file for reading only. Nothing is created beside it."""
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro&immutable=1", uri=True)


def stored_tracks(path: str | Path) -> dict[str, list[list[int]]]:
    """For each track of a project, by its name, the numbers of its blocks in each channel.

    This only reads projects that are as :func:`write_project` wrote them. If
    Audacity saved the file afterwards, or it is damaged, a ValueError says so.
    """
    try:
        with closing(_opened(path)) as db:
            names, body = db.execute("SELECT dict, doc FROM project WHERE id = 1").fetchone()
        return _read_tracks(names, body)
    except (sqlite3.Error, struct.error, KeyError, IndexError, TypeError, UnicodeDecodeError) as err:
        raise ValueError(f"{path} is not a project as ession wrote it") from err


def _read_tracks(dictionary: bytes, body: bytes) -> dict[str, list[list[int]]]:
    if dictionary[:2] != b"\x00\x01":
        raise KeyError("Audacity on Windows stores the names in another form")
    names, at = {}, 2
    while at < len(dictionary):
        _, number, size = struct.unpack_from("<BHH", dictionary, at)
        names[number] = dictionary[at + 5 : at + 5 + size].decode()
        at += 5 + size
    forms = {5: "<?", 7: "<q", 10: "<di"}
    tracks: dict[str, list[list[int]]] = {}
    joined, tag, at = False, "", 0
    values: dict[str, object] = {}

    def begin() -> None:
        """Use an element, once all its values are known."""
        nonlocal joined
        if tag == "wavetrack":
            if joined:
                tracks[values["name"]].append([])
            else:
                tracks[values["name"]] = [[]]
            joined = values["linked"] != 0
        elif tag == "waveblock":
            next(reversed(tracks.values()))[-1].append(values["blockid"])

    while at < len(body):
        kind, number = struct.unpack_from("<BH", body, at)
        at += 3
        if kind in (1, 2):
            begin()
            tag, values = names[number] if kind == 1 else "", {}
        elif kind == 3:
            (size,) = struct.unpack_from("<i", body, at)
            values[names[number]] = body[at + 4 : at + 4 + size].decode()
            at += 4 + size
        else:
            values[names[number]] = struct.unpack_from(forms[kind], body, at)[0]
            at += struct.calcsize(forms[kind])
    return tracks


def stored_sound(path: str | Path, blocks: list[list[int]]) -> np.ndarray:
    """The samples of one track of :func:`stored_tracks`, one column for each channel."""
    try:
        with closing(_opened(path)) as db:
            return np.stack([np.concatenate([
                np.frombuffer(db.execute("SELECT samples FROM sampleblocks WHERE blockid = ?", (n,)).fetchone()[0], "<f4")
                for n in channel]) for channel in blocks], axis=1)
    except (sqlite3.Error, TypeError, ValueError) as err:
        raise ValueError(f"A track of {path} cannot be read") from err
