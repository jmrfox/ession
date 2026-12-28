"""Change the pieces: the last of the slicer's three choices.

By default nothing is changed. Each effect has two numbers: the
**chance** that a played piece gets it (0 to 1), and an **amount**.
With every chance at 0 a piece passes through unchanged, sample by sample.

An effect that sounds longer than the piece, such as an echo, makes the
piece longer. The slicer wraps what runs past the end of the loop around
to its start, so the loop stays seamless.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import pedalboard as pb
from scipy.signal import resample_poly

from ession.looplab.cutting import faded
from ession.looplab.effects import hold_samples, place, rms
from ession.looplab.pitch_track import NOTE_NAMES, SCALES


class Effect(NamedTuple):
    label: str
    amount_label: str
    low: float
    high: float
    default: float
    help: str


EFFECTS = {
    "pitch": Effect("Change pitch", "up to (semitones)", 0, 24, 5,
                    "Moves the piece up or down by a random whole number of semitones."),
    "reverse": Effect("Reverse", "", 0, 1, 1, "Plays the piece backwards."),
    "stretch": Effect("Stretch", "up to (times longer)", 1, 8, 2,
                      "Makes the piece longer without changing its pitch."),
    "stutter": Effect("Quick repeats", "repeats", 2, 16, 3,
                      "Plays the start of the piece several times before the next piece starts."),
    "distortion": Effect("Distortion", "drive (decibels)", 0, 48, 18,
                         "Flattens the peaks, which adds overtones and sounds harsh."),
    "crush": Effect("Coarser sound", "amount", 0, 1, 0.5,
                    "Stores the sound with fewer levels and fewer samples per second."),
    "ring": Effect("Metallic ringing", "amount", 0, 1, 0.5,
                   "A very short echo that is fed back and rings at one pitch."),
    "filter": Effect("Filter", "amount", 0, 1, 0.5,
                     "Removes high or low frequencies, chosen at random."),
    "echo": Effect("Echo", "amount", 0, 1, 0.4,
                   "Repeats the piece two or three sixteenth notes later, fading out."),
    "reverb": Effect("Reverb", "amount", 0, 1, 0.4, "Adds the sound of a room."),
    "pan": Effect("Left and right", "distance", 0, 1, 0.6,
                  "Moves the piece to a random place between the speakers."),
    "level": Effect("Quieter", "up to (decibels)", 0, 36, 9,
                    "Lowers the loudness by a random amount."),
}
"""The effects, in the order in which they are applied."""

RESHAPING = {"distortion", "crush", "ring", "filter", "echo", "reverb"}
"""Effects that change the shape or the length of the sound."""

FITS = {
    "whole": "Play the whole piece, also over the next one",
    "cut": "Stop when the next piece starts",
    "stretch": "Stretch it to fit, keeping the pitch",
    "speed": "Play it faster or slower to fit (changes the pitch)",
    "fill": "Repeat it until the next piece starts",
}


MAX_SEMITONES = 72
"""The largest change of pitch that pedalboard can make."""


@dataclass
class TreatSettings:
    """What to do to the pieces. The defaults do nothing."""

    chance: dict[str, float] = field(default_factory=lambda: dict.fromkeys(EFFECTS, 0.0))
    amount: dict[str, float] = field(
        default_factory=lambda: {name: e.default for name, e in EFFECTS.items()}
    )
    same: bool = True
    """A piece that returns gets the same treatment every time."""
    transpose: float = 0.0
    """Semitones by which all pieces are moved."""
    pitch_method: str = "keep"
    """``keep`` keeps the length when the pitch changes. ``tape`` plays
    faster or slower, so that lower also means longer."""
    even_loudness: float = 0.0
    """0 keeps the loudness of each piece; 1 makes all equally loud."""
    fit: str = "whole"
    """What happens if a piece and its slot differ in length (:data:`FITS`)."""
    choke: float = 0.0
    """How much a piece is shortened when the next one of its track (or of
    its pattern) starts: 0 lets it ring, 1 stops it (:func:`choked`)."""
    harshness: float = 0.0
    """Of the whole track: -1 is softest, 0 changes nothing, 1 is harshest
    (:func:`ession.looplab.mixing.set_harshness`)."""
    move_chance: float = 0.0
    """Chance that a note moves within the key."""
    move_range: int = 2
    """Largest move, counted in notes of the scale."""
    key: str = "auto"
    """First note of the key, such as ``A`` or ``F#``, or ``auto``."""
    scale: str = "minor"
    """Scale to use if the key is set by hand."""

    def validate(self) -> None:
        for table in (self.chance, self.amount):
            unknown = set(table) - set(EFFECTS)
            if unknown:
                raise ValueError(f"Unknown effect {sorted(unknown)}; use {tuple(EFFECTS)}")
        for name, value in self.chance.items():
            if not 0 <= value <= 1:
                raise ValueError(f"The chance of {name} must be between 0 and 1")
        for name, value in self.amount.items():
            if not EFFECTS[name].low <= value <= EFFECTS[name].high:
                e = EFFECTS[name]
                raise ValueError(f"The amount of {name} must be between {e.low} and {e.high}")
        for name in ("even_loudness", "move_chance", "choke"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"treat.{name} must be between 0 and 1")
        if not -1 <= self.harshness <= 1:
            raise ValueError("treat.harshness must be between -1 and 1")
        if not -48 <= self.transpose <= 48:
            raise ValueError("treat.transpose must be between -48 and 48 semitones")
        if not 0 <= self.move_range <= 14:
            raise ValueError("treat.move_range must be between 0 and 14")
        for name, options in (
            ("fit", FITS), ("pitch_method", ("keep", "tape")),
            ("key", ("auto", *NOTE_NAMES)), ("scale", SCALES),
        ):
            if getattr(self, name) not in options:
                raise ValueError(f"treat.{name} must be one of {tuple(options)}")


def choked(sound: np.ndarray, start: int, choke: float, edge: int) -> np.ndarray:
    """Shorten a sound, because the next one starts at sample ``start``.

    What rings on after that fades out. At a choke of 0.5 it fades over its
    whole rest, at 0.75 over a third of it, and at 1 within ``edge`` samples.
    Below 0.5 the fade is so slow that the end is only quieter.
    """
    rest = len(sound) - start
    if choke <= 0 or rest <= 0:
        return sound
    fade = max(rest * (1 - choke) / choke, edge)
    out = sound[: start + min(rest, int(np.ceil(fade)))].copy()
    out[start:] *= (1 - np.arange(len(out) - start) / fade)[:, None]
    return out


def draw(settings: TreatSettings, seed: list[int]) -> dict[str, tuple[float, float]]:
    """Decide which effects one played piece gets.

    Returns ``{effect: (amount, u)}``, where ``u`` is a random number from
    0 to 1 that some effects need. Every effect has its own random
    numbers, so raising one chance never changes the other effects.
    """
    out = {}
    for i, name in enumerate(EFFECTS):
        rng = np.random.default_rng([*seed, i])
        play, u = rng.random(2)
        if play < settings.chance.get(name, 0.0):
            out[name] = (settings.amount.get(name, EFFECTS[name].default), float(u))
    return out


def resize(x: np.ndarray, target: int) -> np.ndarray:
    """Play ``x`` faster or slower, so that it lasts ``target`` samples.

    The pitch changes along with the speed, as on a tape machine.
    """
    target = max(8, int(target))
    if target == len(x):
        return x
    ratio = Fraction(target, len(x)).limit_denominator(400)
    if ratio == 0:
        ratio = Fraction(1, 400)
    y = resample_poly(x, ratio.numerator, ratio.denominator, axis=0)[:target]
    return np.pad(y, ((0, target - len(y)), (0, 0)))


def stretched(x: np.ndarray, sr: int, times: float, semitones: float = 0.0) -> np.ndarray:
    """Make ``x`` ``times`` as long and move its pitch, independently.

    This uses the Rubber Band library through pedalboard. Very short
    pieces are padded, because the method needs some sound to work with. It
    is slow, so results are kept: many sounds use the same piece.
    """
    if times == 1.0 and semitones == 0.0:
        return x
    x = x.astype(np.float32)
    return _store().get(lambda: _stretch(x, sr, times, semitones), "stretched", x, sr, times, semitones).copy()


@lru_cache(maxsize=1)
def _store():
    """The stretched sounds that are kept, up to 200 megabytes."""
    from ession.circular import Memo  # not at the top, because that module needs the loop lab

    return Memo(200_000_000)


def _stretch(x: np.ndarray, sr: int, times: float, semitones: float) -> np.ndarray:
    target = max(8, int(round(len(x) * times)))
    short = max(0, 4096 - len(x))
    y = pb.time_stretch(
        np.pad(x, ((0, short), (0, 0))).T, sr,
        stretch_factor=1.0 / times, pitch_shift_in_semitones=semitones,
        preserve_formants=False,
    ).T.astype(np.float64)[:target]
    return np.pad(y, ((0, target - len(y)), (0, 0)))


def _run(plugins: list, x: np.ndarray, sr: int) -> np.ndarray:
    return pb.Pedalboard(plugins)(x.T.astype(np.float32), sr).T.astype(np.float64)


def _with_tail(x: np.ndarray, sr: int, seconds: float) -> np.ndarray:
    return np.pad(x, ((0, int(seconds * sr)), (0, 0)))


def _without_silence(x: np.ndarray) -> np.ndarray:
    """Cut the end where it stays 70 dB below the peak."""
    loud = np.flatnonzero(np.abs(x).max(axis=1) > np.abs(x).max() * 10 ** (-70 / 20))
    return x[: loud[-1] + 1] if len(loud) else x


def _same_level(x: np.ndarray, before: np.ndarray) -> np.ndarray:
    level = rms(x)
    return x * (rms(before) / level) if level > 0 else x


def _fit(x: np.ndarray, sr: int, how: str, slot: int, edge: int) -> np.ndarray:
    """Make a piece and its slot agree (see :data:`FITS`).

    ``edge`` is the short overlap with the next piece.
    """
    room = slot + edge
    if how == "whole":
        return x
    if how == "stretch":
        x = stretched(x, sr, float(np.clip(room / len(x), 0.25, 4.0)))
    elif how == "speed":
        x = resize(x, int(np.clip(room, len(x) / 4, len(x) * 4)))
    elif how == "fill" and len(x) < room:
        out = np.zeros((room, 2))
        copy = faded(x, edge)
        stride = max(edge + 1, len(x) - edge)
        for start in range(0, room, stride):
            place(out[start:], copy[: room - start], 0)
        x = out
    return x[:room]


def treat(
    raw: np.ndarray, sr: int, settings: TreatSettings,
    chosen: dict[str, tuple[float, float]], slot: int, step: int,
    fade: int, edge: int, semitones: float = 0.0, ring_hz: float | None = None,
) -> tuple[np.ndarray, int]:
    """Return the piece as it is played, and how many samples of it come
    before its real start (the fade in).

    ``raw`` is the unfaded piece with ``edge`` more samples before it,
    ``chosen`` comes from :func:`draw`, ``slot`` is the time until the
    next event and ``step`` a sixteenth note, both in samples.
    ``semitones`` is the move within the key and ``ring_hz`` the pitch
    of the piece, if it has one.
    """
    x, natural = raw, len(raw)
    semitones = semitones + settings.transpose
    if "pitch" in chosen:
        reach, u = chosen["pitch"]
        options = [n for n in range(-int(reach), int(reach) + 1) if n]
        if options:
            semitones += options[int(u * len(options))]
    times = 1.0
    if "stretch" in chosen:
        reach, u = chosen["stretch"]
        times = 1.0 + u * (reach - 1.0)
    while abs(semitones) > MAX_SEMITONES:  # by octaves, so that the note stays the same
        semitones -= 12 * np.sign(semitones)
    if semitones and settings.pitch_method == "tape":
        x = resize(x, round(len(x) * 2.0 ** (-semitones / 12)))
        semitones = 0.0
    x = stretched(x, sr, times, semitones)
    if "reverse" in chosen:
        x = x[::-1]
    if settings.fit in ("stretch", "speed"):
        x = _fit(x, sr, settings.fit, slot, edge)
        lead = round(edge * len(x) / natural)
    else:
        lead = round(edge * len(x) / natural)
        x = _fit(x, sr, settings.fit, slot, edge)
    if "stutter" in chosen:
        repeats = int(round(chosen["stutter"][0]))
        part = max(8, slot // repeats)
        copy = faded(x[: part + edge], min(fade, part // 4))
        x = np.zeros((repeats * part + edge, 2))
        for k in range(repeats):
            x[k * part : k * part + len(copy)] += copy
    else:
        x = faded(x, fade)

    if "distortion" in chosen:
        x = _same_level(_run([pb.Distortion(drive_db=chosen["distortion"][0])], x, sr), x)
    if "crush" in chosen:
        amount = chosen["crush"][0]
        # Fewer levels are counted from the peak, so quiet pieces survive.
        peak = np.abs(x).max() or 1.0
        x = _run([pb.Bitcrush(bit_depth=16 - 12 * amount)], x / peak, sr) * peak
        x = hold_samples(x, sr, np.array([max(1500.0, sr * 2.0 ** (-4.5 * amount))]), [0])
    if "ring" in chosen:
        amount, u = chosen["ring"]
        hz = ring_hz or 60.0 * 10.0**u
        comb = pb.Delay(delay_seconds=1 / hz, feedback=0.9 * amount, mix=0.5 * amount)
        y = _without_silence(_run([comb], _with_tail(x, sr, 1.0), sr))
        # Compared without the tail, which would make the piece seem quiet.
        x = y * (rms(x) / (rms(y[: len(x)]) or 1.0))
    if "filter" in chosen:
        amount, u = chosen["filter"]
        if u < 0.5:
            plugin = pb.LowpassFilter(cutoff_frequency_hz=min(sr * 0.45, 16000 * 2 ** (-7 * amount)))
        else:
            plugin = pb.HighpassFilter(cutoff_frequency_hz=40 * 2 ** (7 * amount))
        plugins = [plugin, plugin.__class__(plugin.cutoff_frequency_hz)]
        x = _without_silence(_run(plugins, _with_tail(x, sr, 0.05), sr))
    if "echo" in chosen:
        amount, u = chosen["echo"]
        delay = (3 if u < 0.5 else 2) * step / sr
        plugin = pb.Delay(delay_seconds=delay, feedback=0.8 * amount, mix=0.5 * amount)
        x = _without_silence(_run([plugin], _with_tail(x, sr, 12 * delay), sr))
    if "reverb" in chosen:
        amount = chosen["reverb"][0]
        plugin = pb.Reverb(
            room_size=0.3 + 0.6 * amount, wet_level=0.7 * amount, dry_level=1 - 0.5 * amount
        )
        # The plugin doubles the level, which 0.5 undoes.
        x = 0.5 * _without_silence(_run([plugin], _with_tail(x, sr, 1.0 + 4.0 * amount), sr))
    if chosen.keys() & RESHAPING:
        x = faded(x, edge)  # these effects can undo the fades, which would click
    if "pan" in chosen:
        reach, u = chosen["pan"]
        angle = (1 + reach * (2 * u - 1)) * np.pi / 4
        x = x * np.array([np.cos(angle), np.sin(angle)]) * np.sqrt(2)
    if "level" in chosen:
        reach, u = chosen["level"]
        x = x * 10 ** (-reach * u / 20)
    return x, lead
