"""The fourth interaction of the loop lab: one track is imprinted on another.

The other interactions decide which piece plays when, and how loud it is. An
**imprint** changes the sound itself. The **leader** gives the movement: its
rhythm and its changing tone colour. The **follower** gives the sound that is
heard. The methods are those of :mod:`ession.imprint`.

It acts on the finished tracks, after ordering, rhythm and matching, because
only then is it known what the leader plays at each moment. Loudness control
comes later, because an imprint evens out the follower and would remove most
of it again.

The result becomes the new track of the follower. The leader's own track is
muted, or kept if wanted. The tracks therefore still add up to the mix.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ession.audio import Audio
from ession.circular import Memo, as_loop, filter_loop
from ession.imprint import (
    common_spectrum,
    convolve_hits,
    evened,
    fill_missing,
    rebuild,
    transfer_envelope,
    vocode,
)
from ession.looplab.analysis import rumble_filter
from ession.looplab.slicer import Preset
from ession.looplab.treatment import choked

METHODS = {
    "tone": "Tone colour",
    "bands": "Many bands",
    "hits": "Thrown in",
    "moments": "Rebuilt from moments",
    "shared": "Shared frequencies",
}
"""The methods, with the names that the page shows."""

METHOD_HELP = {
    "tone": "At every moment, the follower gets the tone colour of the leader, as if it spoke "
            "with the leader's voice.",
    "bands": "Both sounds are split into many frequency bands, and the loudness of each band of "
             "the leader controls a band of the follower.",
    "hits": "Every hit of the leader rings through a strong sound of the follower, as if it were "
            "played inside it.",
    "moments": "The leader is rebuilt by adding up short moments of the follower, so that only "
               "the follower is heard.",
    "shared": "Only the frequencies that both sounds contain at the same moment remain.",
}

SOUNDS = {
    "track": "The follower's track, as it was ordered",
    "passage": "A passage of the recording, repeated without a gap",
}

USES = {
    "tone": ("evened", "detail"),
    "bands": ("evened", "bands", "shift", "smoothing"),
    "hits": ("evened", "decay"),
    "moments": ("evened", "together"),
    "shared": ("evened", "balance"),
}
"""The controls that only some methods use. All other controls work with every method."""

STRIKES = 8
"""Sounds of the follower that the hits of the leader take in turn."""

APART = 0.25
"""Strikes from a passage start at least so many seconds apart, because they
ring on over the next hit and would otherwise contain the same sound."""

LONGEST_MATERIAL = 60.0
"""Seconds of a recording that are searched for fitting moments."""


@dataclass
class ImprintSettings:
    """The leader shapes the sound of the follower."""

    on: bool = False
    direction: str = "ab"
    method: str = "tone"
    """See :data:`METHODS`."""
    amount: float = 1.0
    """0 leaves the follower's track as it was, 1 gives only the imprint."""
    evened: float = 1.0
    """How far the follower's own balance of low and high frequencies is
    removed first. With the method ``moments`` it is the leader's balance."""
    fill: float = 0.0
    """How much of what the follower's sound lacks, such as bass or sharp
    attacks, is added from the leader."""
    keep: bool = False
    """The leader's own track is also heard."""
    sound: str = "track"
    """Which sound of the follower is used (:data:`SOUNDS`)."""
    find: bool = True
    """The passage is found automatically: a loud one with few pauses."""
    position: float = 0.0
    """Otherwise, where the passage starts: 0 is the start of the recording, 1 its end."""
    length: float = 0.0
    """Length of the passage in seconds. 0 is as long as the loop, and up to
    60 seconds with the method ``moments``."""
    bands: int = 40
    """How many frequency bands there are."""
    shift: int = 0
    """How many places higher the controlled band of the follower lies."""
    smoothing: float = 4.0
    """How slowly the bands follow the leader, in milliseconds."""
    decay: float = 0.9
    """Time in seconds in which a hit in the follower fades by 60 decibels."""
    detail: int = 50
    """How closely the tone colour follows the leader's spectrum."""
    balance: float = 0.5
    """How much the leader counts when shared frequencies are looked for."""
    together: int = 8
    """About how many moments of the follower sound at once."""

    LIMITS = {
        "amount": (0, 1), "evened": (0, 1), "fill": (0, 1), "position": (0, 1), "length": (0, 600),
        "bands": (4, 100), "shift": (-50, 50), "smoothing": (0, 1000), "decay": (0.05, 10),
        "detail": (4, 400), "balance": (0, 1), "together": (1, 100),
    }

    def validate(self) -> None:
        for name, (low, high) in self.LIMITS.items():
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"imprint.{name} must be between {low} and {high}")
        if 0 < self.length < 0.05:
            raise ValueError("imprint.length must be 0 (automatic) or at least 0.05 seconds")
        if abs(self.shift) >= self.bands:
            raise ValueError("imprint.shift must be smaller than the number of bands")

    def has_effect(self, name: str) -> bool:
        """Whether a control changes anything together with the other settings."""
        if any(name in used for used in USES.values()):
            return name in USES[self.method]
        if name == "find":
            return self.sound == "passage"
        if name == "position":
            return self.sound == "passage" and not self.find
        if name == "length":  # automatic strikes come from the whole recording
            return self.sound == "passage" and not (self.method == "hits" and self.find)
        return True


def _preset(label: str, help: str, **values) -> Preset:
    return Preset(label, help, rhythm__on=False, match__on=False, control__on=False,
                  imprint__on=True, **{f"imprint__{k}": v for k, v in values.items()})


IMPRINT_PRESETS = {
    "imprint-tone": _preset(
        "Imprint: B speaks with the tone colour of A",
        "A steady passage of B is heard, and its tone colour follows A at every moment. Try drums "
        "as A, and an alarm, a machine or a drone as B.",
        method="tone", sound="passage",
    ),
    "imprint-bands": _preset(
        "Imprint: A plays B through many bands",
        "The loudness of 40 frequency bands of A controls a short passage of B, each two bands "
        "higher. If it sounds thin, raise the control for what is missing.",
        method="bands", sound="passage", evened=0.8, shift=2, length=3.0,
    ),
    "imprint-hits": _preset(
        "Imprint: A is thrown into B",
        "Every hit of A rings through one of the eight loudest sounds of B. Try metal, springs or "
        "rooms as B.",
        method="hits", sound="passage", evened=0.8,
    ),
    "imprint-moments": _preset(
        "Imprint: A is rebuilt from moments of B",
        "Short moments of B are added up until they resemble A. It works best if B is long and "
        "contains many different sounds.",
        method="moments", sound="passage", evened=0.1,
    ),
    "imprint-shared": _preset(
        "Imprint: what A and B share",
        "Only the frequencies that both contain at the same moment remain. This blends two "
        "sounds that are both rich, such as a machine and an alarm.",
        method="shared", sound="passage", evened=0.0,
    ),
}
"""Starting points for the page and the command line."""


@dataclass
class Imprinted:
    """The tracks after the imprint, and what has to be said about them."""

    sound: list[np.ndarray]
    muted: set[int] = field(default_factory=set)
    """Leaders whose own track is not heard any more."""
    replaced: set[int] = field(default_factory=set)
    """Followers that play a passage and no longer the pieces of their track."""


def without_excluded(pieces, excluded: Sequence[int]) -> np.ndarray:
    """The recording without the pieces that must not be used."""
    data = pieces.material.audio.data
    keep = np.ones(len(data), dtype=bool)
    for number in excluded:
        piece = pieces.pieces[number]
        keep[piece.start : piece.end] = False
    if keep.all() or not keep.any():
        return data
    fade = max(1, round(0.005 * pieces.material.sample_rate))
    edges = np.flatnonzero(np.diff(np.r_[False, keep, False].astype(int)))
    parts = []
    for start, end in zip(edges[::2], edges[1::2]):
        part = data[start:end].copy()
        ramp = np.linspace(0, 1, min(fade, len(part)))[:, None]
        part[: len(ramp)] *= ramp
        part[-len(ramp):] *= ramp[::-1]
        parts.append(part)
    return np.concatenate(parts)


def densest(data: np.ndarray, rate: int, length: int) -> int:
    """Where the passage of ``length`` samples starts that is loud and has few pauses.

    Blocks of 50 milliseconds are compared in decibels. Anything 30 decibels
    below the loudest block counts as a pause, so that one very loud hit does
    not decide the choice.
    """
    block = max(1, round(0.05 * rate))
    count = len(data) // block
    width = -(-length // block)
    if count <= width:
        return 0
    power = (data[: count * block] ** 2).mean(axis=1).reshape(count, block).mean(axis=1)
    level = np.maximum(10 * np.log10(power / (power.max() + 1e-30) + 1e-30), -30)
    total = np.concatenate([[0.0], np.cumsum(level)])
    return int(np.argmax(total[width:] - total[:-width])) * block


def passage(data: np.ndarray, rate: int, s: ImprintSettings, length: int) -> np.ndarray:
    """The chosen passage of a recording, at most ``length`` samples."""
    if s.length:
        length = round(s.length * rate)
    length = min(length, len(data))
    start = densest(data, rate, length) if s.find else round(s.position * (len(data) - length))
    return data[start : start + length]


def _audible(data: np.ndarray, rate: int) -> np.ndarray:
    """A finished imprint without the part that is too low to be heard.

    Recordings are cleaned when they are loaded, but the methods can create new
    energy of this kind.
    """
    return filter_loop(data, rate, rumble_filter)


def _strikes(recording, events, s: ImprintSettings) -> list[Audio]:
    """The sounds of the follower that hits are thrown into, in time order.

    From a track, each is one piece. From a passage, each rings on as it was
    recorded, also over the next hit, until it has faded or an excluded piece
    begins.
    """
    pieces, rate = recording.pieces, recording.pieces.material.sample_rate
    audio = pieces.material.audio.data
    if s.sound == "track":
        numbers = list(dict.fromkeys(e.piece for e in events if e.source == recording.index))
    else:
        numbers = sorted(recording.allowed)
        if not s.find:
            first = s.position * len(audio)
            last = first + (s.length * rate or len(audio))
            inside = [i for i in numbers if first <= pieces.pieces[i].start < last]
            # Without a hit there, the piece that is heard at that moment.
            numbers = inside or [max(
                (i for i in numbers if pieces.pieces[i].start <= first), default=numbers[0])]
    numbers = sorted(numbers, key=lambda i: -recording.strength[i])
    if s.sound == "passage":
        apart: list[int] = []
        for i in numbers:
            start = pieces.pieces[i].start
            if all(abs(start - pieces.pieces[k].start) >= APART * rate for k in apart):
                apart.append(i)
        numbers = apart
    borders = [pieces.pieces[i].start for i in recording.settings.excluded]
    count = max(1, round(s.decay * rate))
    out = []
    for i in sorted(numbers[:STRIKES]):
        start = pieces.pieces[i].start
        end = pieces.pieces[i].end if s.sound == "track" else min(
            (b for b in borders if b > start), default=len(audio))
        sound = audio[start : min(start + count, end)].copy()
        if sound.any():
            fade = min(len(sound), round(0.01 * rate))
            sound[-fade:] *= np.linspace(1, 0, fade)[:, None]
            out.append(Audio(sound, rate, 32))
    return out


def _imprint(
    leader: np.ndarray, own: np.ndarray, recording, starts: list[int], events, s: ImprintSettings,
    memo: Memo,
) -> np.ndarray:
    """The imprint of one finished track on the sound of one recording."""
    rate, length = recording.pieces.material.sample_rate, len(leader)
    shape = Audio(leader, rate, 32)

    def heard(longest: int) -> np.ndarray:
        """The sound of the follower: its track or a passage."""
        if s.sound == "track":
            return own
        data = without_excluded(recording.pieces, recording.settings.excluded)
        part = passage(data, rate, s, longest)
        # Cleaning a recording leaves inaudible traces in its silent parts, about
        # 100 decibels below the rest. They must not be raised to the level of
        # the leader, so a passage 80 decibels below the recording counts as
        # silent. Excluded pieces count here, because their traces remain.
        whole = np.mean(recording.pieces.material.audio.data ** 2)
        return part if np.mean(part**2) > 1e-8 * whole else np.zeros_like(part)

    if s.method == "hits":
        strikes = _strikes(recording, events, s)
        if not strikes or not starts:
            return np.zeros_like(leader)
        # What rings on is shortened like the pieces of any other track.
        choke = recording.settings.treat.choke
        return convolve_hits(
            evened(shape, s.evened / 2), starts, strikes, s.decay, s.evened,
            (lambda x, end: choked(x, end, choke, round(0.005 * rate))) if choke else None,
        ).data
    if s.method == "moments":
        material = Audio(heard(round(LONGEST_MATERIAL * rate)), rate, 32)
        return rebuild(evened(shape, s.evened), material, together=s.together, memo=memo).data
    sound = heard(length)
    if s.sound == "passage":
        sound = as_loop(Audio(sound, rate, 32), length / rate, rate, fade=0.12).data
    carrier = Audio(sound, rate, 32)
    if s.method == "tone":
        return transfer_envelope(carrier, shape, s.detail, s.evened, memo=memo).data
    if s.method == "bands":
        return vocode(carrier, shape, s.bands, s.smoothing / 1000, s.evened, s.shift, memo=memo).data
    return common_spectrum(evened(carrier, s.evened), shape, s.balance, 1.2, memo=memo).data


def _starts(events, length: int, rate: int) -> list[int]:
    """The moments at which a track plays something. Close ones count once."""
    out: list[int] = []
    for start in sorted(round(e.start) % length for e in events):
        if not out or start - out[-1] > 0.02 * rate:
            out.append(start)
    return out


def imprint_tracks(
    sound: list[np.ndarray], leading: list[np.ndarray], events: list[list], links: list[tuple[int, int]], recordings: list,
    s: ImprintSettings, memo: Memo,
) -> Imprinted:
    """Imprint the leaders on the followers. ``links`` are pairs of their numbers.

    ``sound`` holds the tracks, and ``leading`` the same tracks with the
    harshness of those that lead. All are read as they were before the imprint,
    so ``ab,ba`` has no feedback. Several leaders of one follower are added up. The result gets
    the typical level of its leader, because it takes over the leader's part.
    """
    out = Imprinted(list(leading))
    followers = {f for _, f in links}
    rate = recordings[0].pieces.material.sample_rate
    names = ("method", "sound", "find", "position", "length", *USES[s.method])
    used = tuple(getattr(s, name) for name in names)
    for f in sorted(followers):
        leaders = [a for a, b in links if b == f]
        leader = sum(leading[a] for a in leaders)
        played = [e for a in leaders for e in events[a]]
        starts = _starts(played, len(leader), rate)
        strikes = ()
        if s.method == "hits":
            strikes = (recordings[f].settings.treat.choke,
                       *(e.piece for e in events[f] if e.source == f))
        own = sound[f] if s.sound == "track" else np.zeros(0)
        new = memo.get(
            # The methods can create new energy that is too low to be heard.
            lambda: _audible(_imprint(leader, sound[f], recordings[f], starts, events[f], s, memo), rate),
            "imprint", leader, own, f, recordings[f].settings.excluded, strikes, tuple(starts), used,
        )
        level = np.sqrt(np.mean(new**2))
        if level > 0:
            new = new * np.sqrt(np.mean(leader**2)) / level
            new = fill_missing(Audio(new, rate, 32), Audio(leader, rate, 32), s.fill).data
        out.sound[f] = (1 - s.amount) * sound[f] + s.amount * new
        if s.sound == "passage" and s.amount == 1:
            out.replaced.add(f)
    if not s.keep:
        out.muted = {a for a, _ in links} - followers
        for a in out.muted:
            out.sound[a] = np.zeros_like(sound[a])
    return out
