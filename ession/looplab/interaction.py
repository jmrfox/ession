"""Let two or more recordings act on each other.

Every recording is cut and ordered with its own settings, as in
:mod:`ession.looplab.slicer`. This gives one list of events for each
recording. Four interactions then change these lists or the sound:

1. **Rhythm:** a recording plays its pieces at the times at which another
   recording plays.
2. **Matching:** pieces of a recording are replaced by the most similar
   pieces of another recording.
3. **Loudness control:** the loudness of one track lowers or raises the
   volume of another track.
4. **Imprint:** the rhythm and tone colour of one track shape the sound of
   another. This one has its own module, :mod:`ession.looplab.imprinting`.

In all of them, one recording is the **leader** (it gives the times, the
model to match, or the loudness), and another is the **follower** (it
gives the sounds, or its volume is changed). Recordings are called A, B,
C and so on, in the order in which they are given. A **direction** such as
``ab`` means that A leads and B follows; ``ab,ba`` means both ways.
Nothing here is limited to two recordings.

The result has one new **track** for each recording. All tracks have the
same length, sample rate and tempo, and their sum is the mix, unless room is
made in the mix for covered tracks. No sound is
added that is not in the recordings.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import asdict, dataclass, field, fields, replace

import numpy as np
from scipy import fft

from ession.audio import Audio
from ession.circular import Memo
from ession.looplab.cutting import PieceSet, at_rate
from ession.looplab.effects import envelope
from ession.looplab.imprinting import (
    IMPRINT_PRESETS,
    METHODS,
    SOUNDS,
    ImprintSettings,
    imprint_tracks,
)
from ession.looplab.mixing import (
    INAUDIBLE,
    audibility,
    in_words,
    make_room,
    set_harshness,
)
from ession.looplab.ordering import (
    ORDERS,
    RHYTHMS,
    Event,
    Grid,
    arrange,
    thinned,
    until_next,
    usable,
)
from ession.looplab.render import PEAK, step_samples
from ession.looplab.slicer import (
    PRESETS,
    SAME_MOMENT,
    Player,
    Preset,
    Recipe,
    SliceSettings,
    loop_bars,
    piece_strengths,
    project_tempo,
    set_field,
)
from ession.looplab.treatment import FITS

LABELS = "ABCDEFGH"
"""Names of the recordings, in the order in which they are given."""

DIRECTIONS = {"ab": "A leads, B follows", "ba": "B leads, A follows", "ab,ba": "Both ways"}
"""The choices for two recordings."""

PICKS = {"loudest": "The loudest events first", "random": "Random events"}
CHOOSES = {
    "next": "Its next piece, in its own order",
    "moment": "The piece that it would play at that moment",
}
MODES = {
    "duck": "Lower the follower while the leader is loud",
    "open": "Raise the follower while the leader is loud",
}
LEVELS = {"recorded": "Keep the levels of the recordings", "equal": "Make the recordings equally loud"}
COMPARE = {
    "chance": "Only the random choices",
    "interactions": "The interactions: every combination of those that are switched on",
    "sweep": "One control, in steps",
}
CHOICES = {
    "rhythm.direction": DIRECTIONS, "match.direction": DIRECTIONS, "control.direction": DIRECTIONS,
    "rhythm.pick": PICKS, "rhythm.choose": CHOOSES, "control.mode": MODES, "levels": LEVELS,
    "imprint.direction": DIRECTIONS, "imprint.method": METHODS, "imprint.sound": SOUNDS,
    "order.method": ORDERS, "order.rhythm": RHYTHMS, "treat.fit": FITS,
}
"""Controls with named options. The last three belong to a recording."""

CONTROL_RATE = 1000
"""Points per second at which loudness control follows the leader."""


def pairs(direction: str, count: int) -> list[tuple[int, int]]:
    """Read a direction: ``"ab,ca"`` gives ``[(0, 1), (2, 0)]``.

    Each pair is ``(leader, follower)``.
    """
    found = []
    for text in direction.replace(" ", "").upper().split(","):
        pair = tuple(LABELS.find(letter) for letter in text)
        if len(pair) != 2 or min(pair) < 0 or pair[0] == pair[1]:
            raise ValueError(
                f"{direction!r} is not a direction. Write for example ab (A leads, B follows), "
                "or ab,ba for both ways."
            )
        if max(pair) >= count:
            raise ValueError(f"The direction {text.lower()} needs a recording that is not loaded.")
        if pair not in found:
            found.append(pair)
    return found


# ── Settings ────────────────────────────────────────────────────


def _check(group: str, settings, limits: dict[str, tuple[float, float]]) -> None:
    for name, (low, high) in limits.items():
        if not low <= getattr(settings, name) <= high:
            raise ValueError(f"{group}{name} must be between {low} and {high}")


@dataclass
class RhythmSettings:
    """The follower plays its pieces at the times of the leader's events."""

    on: bool = True
    direction: str = "ab"
    share: float = 1.0
    """Share of the leader's events that the follower plays."""
    pick: str = "loudest"
    """Which events are taken first (:data:`PICKS`)."""
    follow: float = 0.5
    """How far the loudness of the events follows the leader: 0 keeps the
    loudness of the follower's pieces, 1 copies that of the leader."""
    own: float = 0.0
    """Share of the follower's own events that also stay."""
    choose: str = "next"
    """Which piece the follower plays (:data:`CHOOSES`)."""

    def validate(self) -> None:
        _check("rhythm.", self, dict.fromkeys(("share", "follow", "own"), (0, 1)))


@dataclass
class MatchSettings:
    """Pieces of the leader are replaced by similar pieces of the follower."""

    on: bool = True
    direction: str = "ab"
    share: float = 0.5
    """Chance that a piece of the leader is replaced."""
    similarity: float = 1.0
    """1 always takes the most similar piece, 0 takes any piece."""
    tone: float = 1.0
    loudness: float = 0.3
    length: float = 0.3
    pitch: float = 0.0
    """Weights: how much each property counts when pieces are compared."""
    relative: float = 0.0
    """0 compares the pieces as they are. 1 compares each piece with the
    average of its own recording first."""
    limit: int = 0
    """How often one piece may be used before all others had their turn
    (0: no limit)."""
    follow: float = 0.5
    """0 keeps the loudness of the new piece, 1 gives it the loudness of
    the piece that it replaces."""
    same: bool = True
    """A piece of the leader that returns is treated the same way again."""

    def validate(self) -> None:
        names = ("share", "similarity", "tone", "loudness", "length", "pitch", "relative", "follow")
        _check("match.", self, dict.fromkeys(names, (0, 1)))
        _check("match.", self, {"limit": (0, 1000)})
        if self.on and not (self.tone or self.loudness or self.length or self.pitch):
            raise ValueError(
                "Matching needs at least one property to compare. Raise the weight of tone "
                "colour, loudness, length or pitch."
            )


@dataclass
class ControlSettings:
    """The loudness of the leader's track changes the follower's volume."""

    on: bool = True
    direction: str = "ab"
    mode: str = "duck"
    """See :data:`MODES`."""
    depth: float = 12.0
    """Largest change of volume in decibels."""
    range: float = 24.0
    """The control starts when the leader is this many decibels below its
    loudest moment, and is complete at the loudest moment."""
    attack: float = 5.0
    release: float = 150.0
    """Time constants in milliseconds for more and for less control."""
    low: float = 20.0
    high: float = 20000.0
    """Only frequencies of the leader between these two (in hertz) count."""

    def validate(self) -> None:
        _check("control.", self, {
            "depth": (0, 60), "range": (1, 60), "attack": (0, 5000), "release": (0, 5000),
            "low": (0, 20000), "high": (20, 24000),
        })
        if self.low >= self.high:
            raise ValueError("control.low must be below control.high")


@dataclass
class RecordingSettings(Recipe):
    """How one recording is cut, ordered and treated, and its volume."""

    volume: float = 0.0
    """Volume of the finished track in decibels."""

    def validate(self) -> None:
        super().validate()
        _check("", self, {"volume": (-60, 24)})


@dataclass
class InteractionSettings:
    """All settings for two or more recordings."""

    recordings: list[RecordingSettings] = field(
        default_factory=lambda: [RecordingSettings(), RecordingSettings()]
    )
    rhythm: RhythmSettings = field(default_factory=RhythmSettings)
    match: MatchSettings = field(default_factory=MatchSettings)
    control: ControlSettings = field(default_factory=ControlSettings)
    imprint: ImprintSettings = field(default_factory=ImprintSettings)
    tempo: float | None = None
    """Project tempo in BPM: the one grid that all results share. None takes
    that of the first recording that has a tempo, or else 120."""
    bars: int | None = None
    """Length in bars of four beats. None follows the longest recording, up to 8."""
    rate: int | None = None
    """Samples per second. None takes the highest of the recordings."""
    levels: str = "recorded"
    """See :data:`LEVELS`."""
    room: float = 0.0
    """Make room, from 0 to 1: a help for listening. It lets covered tracks be
    heard in the played mix, and never changes the separate tracks."""
    variations: int = 6
    compare: str = "chance"
    """What differs between the variations (:data:`COMPARE`)."""
    sweep: str = "rhythm.share"
    """The control that changes in steps if ``compare`` is ``sweep``."""
    sweep_from: float = 0.0
    sweep_to: float = 1.0
    seed: int = 0

    GROUPS = ("rhythm", "match", "control", "imprint")
    """The interactions, which can be switched on and off."""

    def validate(self) -> None:
        count = len(self.recordings)
        if not 2 <= count <= len(LABELS):
            raise ValueError(f"Use 2 to {len(LABELS)} recordings.")
        for part in (*self.recordings, self.rhythm, self.match, self.control, self.imprint):
            part.validate()
        for name in self.GROUPS:
            pairs(getattr(self, name).direction, count)
        for name, options in CHOICES.items():
            group, _, key = name.rpartition(".")
            if group in ("order", "treat"):
                continue  # checked by the recordings
            value = getattr(getattr(self, group) if group else self, key)
            if key != "direction" and value not in options:
                raise ValueError(f"{name} must be one of {tuple(options)}")
        _check("", self, {"room": (0, 1)})
        if self.compare not in COMPARE:
            raise ValueError(f"compare must be one of {tuple(COMPARE)}")
        if self.tempo is not None and not 40 <= self.tempo <= 300:
            raise ValueError("The project tempo must be between 40 and 300 BPM")
        if self.bars is not None and not 1 <= self.bars <= 64:
            raise ValueError("bars must be between 1 and 64")
        if self.rate is not None and not 22050 <= self.rate <= 192000:
            raise ValueError("rate must be between 22050 and 192000 samples per second")
        if not 1 <= self.variations <= 32:
            raise ValueError("variations must be between 1 and 32")
        if self.seed < 0:
            raise ValueError("The seed must be 0 or a positive whole number.")
        if self.compare == "interactions" and not self.active():
            raise ValueError("Switch on at least one interaction to compare them.")
        if self.compare == "sweep":
            self._check_sweep()

    def active(self) -> list[str]:
        """The names of the interactions that are switched on."""
        return [name for name in self.GROUPS if getattr(self, name).on]

    def _target(self, name: str):
        """The object that holds a setting, and the rest of its name."""
        group, _, key = name.partition(".")
        if len(group) == 1 and key:
            index = LABELS.find(group.upper())
            if not 0 <= index < len(self.recordings):
                raise ValueError(f"There is no recording for the setting {name!r}")
            return self.recordings[index], key
        return (getattr(self, group), key) if group in self.GROUPS else (self, name)

    def set(self, name: str, value) -> None:
        """Set one setting by its name. ``rhythm.share`` belongs to an
        interaction, and ``a.cut.method`` to recording A."""
        target, key = self._target(name)
        if isinstance(target, Recipe):
            target.set(key, value)
        elif key in ("recordings", *self.GROUPS):
            raise ValueError(f"There is no setting {name!r}")
        else:
            set_field(target, key, name, value)

    def values(self) -> dict[str, object]:
        """Every setting by the name that :meth:`set` uses."""
        out = {
            f.name: getattr(self, f.name) for f in fields(self)
            if f.name not in ("recordings", *self.GROUPS)
        }
        for group in self.GROUPS:
            out |= {f"{group}.{k}": v for k, v in asdict(getattr(self, group)).items()}
        for label, recording in zip(LABELS.lower(), self.recordings):
            out |= {f"{label}.{k}": v for k, v in recording.values().items()}
        return out

    # What differs between the variations

    def _check_sweep(self) -> None:
        name, values = self.sweep, self.values()
        group = name.partition(".")[0]
        if name not in values or "." not in name or ".cut." in name or name.endswith(".on"):
            raise ValueError(
                f"{name!r} cannot change in steps. Use a control of an interaction, such as "
                "rhythm.share, or of the order or treatment of a recording, such as a.order.change."
            )
        if group in self.GROUPS and not getattr(self, group).on:
            raise ValueError(f"Switch the interaction {group!r} on to change {name} in steps.")
        if group == "imprint" and not self.imprint.has_effect(name.partition(".")[2]):
            raise ValueError(
                f"{name} has no effect with the present method and sound of the imprint, so all "
                "variations would be equal. Its start and length only count for a passage, and the "
                "start only if the passage is not found automatically."
            )
        if isinstance(values[name], str) and self.options() is None:
            raise ValueError(f"{name!r} cannot change in steps.")
        for step in range(self.count()):
            changed = copy.deepcopy(self)
            changed.compare = "chance"
            changed.set(name, self.step(step))
            changed.validate()

    def options(self) -> list | None:
        """The options of the control that changes, if it has named ones."""
        name = self.sweep
        if isinstance(self.values().get(name), bool):
            return [False, True]
        table = CHOICES.get(name) or CHOICES.get(name.partition(".")[2])
        return list(table) if table else None

    def step(self, index: int):
        """The value of the control in variation ``index``."""
        if (options := self.options()) is not None:
            return options[index]
        value = self.sweep_from
        if self.variations > 1:
            value += (self.sweep_to - self.sweep_from) * index / (self.variations - 1)
        return round(value) if isinstance(self.values()[self.sweep], int) else round(value, 6)

    def count(self) -> int:
        """How many variations are made."""
        if self.compare == "interactions":
            return 2 ** len(self.active())
        if self.compare == "sweep" and (options := self.options()) is not None:
            return len(options)
        return self.variations

    def variation(self, index: int) -> tuple[InteractionSettings, int, str]:
        """The settings of variation ``index`` (from 0), the number for its
        random choices, and a few words about what is special in it.

        Only the comparison of random choices changes the random numbers.
        In the others, the thing that is compared is the only difference.
        """
        out = copy.deepcopy(self)
        if self.compare == "interactions":
            names = self.active()
            # First none, then single ones, then pairs, then all.
            choices = sorted(range(2 ** len(names)), key=lambda c: (c.bit_count(), c))
            for i, name in enumerate(names):
                getattr(out, name).on = bool(choices[index] >> i & 1)
            return out, 0, ""
        if self.compare == "sweep":
            value = self.step(index)
            out.set(self.sweep, value)
            shown = f"{value:g}" if isinstance(value, float) else value
            return out, 0, f"{self.sweep} = {shown}"
        return out, index, ""


PRESETS_BETWEEN = {
    "all": Preset(
        "Rhythm, matching and loudness control together",
        "B plays most of the rhythm of A, some pieces of A are replaced by similar pieces of B, "
        "and A lowers B while it is loud. Compare the interactions to hear what each one does.",
        rhythm__on=True, rhythm__share=0.75, match__on=True, control__on=True,
    ),
    "rhythm": Preset(
        "B plays the rhythm of A",
        "The new track of B has the pieces of B at the times at which A plays.",
        rhythm__on=True, rhythm__share=1.0, rhythm__follow=0.7, match__on=False, control__on=False,
    ),
    "rebuild": Preset(
        "Rebuild A from pieces of B",
        "Every piece of A is replaced by the most similar piece of B, with the loudness of the "
        "piece that it replaces. The volume of B's own track is not changed.",
        rhythm__on=False, match__on=True, match__share=1.0, match__follow=1.0, control__on=False,
    ),
    "duck": Preset(
        "A pushes B down",
        "Both recordings play as they are ordered, but B becomes quiet while A is loud.",
        rhythm__on=False, match__on=False,
        control__on=True, control__mode="duck", control__depth=24.0,
    ),
    "open": Preset(
        "A opens B",
        "B is almost silent and is heard while A is loud, so it takes on the shape of A. This "
        "gives a drone or another steady sound a rhythm.",
        rhythm__on=False, match__on=False,
        control__on=True, control__mode="open", control__depth=48.0, control__release=120.0,
    ),
    "exchange": Preset(
        "Exchange the rhythms",
        "A plays the rhythm of B, and B plays the rhythm of A.",
        rhythm__on=True, rhythm__direction="ab,ba", rhythm__share=1.0, rhythm__follow=0.7,
        match__on=False, control__on=False,
    ),
    **IMPRINT_PRESETS,
}
"""Starting points. Every value can be changed afterwards."""


def apply_preset(settings: InteractionSettings, name: str) -> None:
    """Fill in the interactions from :data:`PRESETS_BETWEEN`."""
    if name not in PRESETS_BETWEEN:
        raise ValueError(f"Unknown preset {name!r}; use one of {tuple(PRESETS_BETWEEN)}")
    for group in settings.GROUPS:  # what the preset does not name gets its default
        setattr(settings, group, type(getattr(settings, group))())
    for key, value in PRESETS_BETWEEN[name].items():
        settings.set(key, value)


def apply_recipe(recording: RecordingSettings, name: str) -> None:
    """Fill in how one recording is cut, ordered and treated, from the
    presets for one recording. ``plain`` keeps it as it is."""
    if name not in ("plain", *PRESETS):
        raise ValueError(f"Unknown preset {name!r}; use one of {('plain', *PRESETS)}")
    plain = Recipe()
    recording.cut, recording.order, recording.treat = plain.cut, plain.order, plain.treat
    for key, value in PRESETS.get(name, {}).items():
        recording.set(key, value)


# ── The recordings at one common rate ───────────────────────────


@dataclass(frozen=True)
class TrackEvent(Event):
    """An event whose piece can come from any recording (``source``)."""

    source: int = 0


@dataclass
class Recording:
    """One recording that is ready to interact."""

    pieces: PieceSet
    settings: RecordingSettings
    strength: np.ndarray
    """Loudness of each piece in decibels: that of its loudest 50 milliseconds."""
    allowed: list[int]
    index: int = 0
    scale: float = 1.0
    """Volume that makes the recordings equally loud, if that is wanted."""

    @property
    def relative(self) -> np.ndarray:
        """The strengths, compared with the loudest allowed piece."""
        return self.strength - self.strength[self.allowed].max()


def _loudness(pieces: PieceSet) -> float:
    """Average level of a recording in decibels, without its quiet parts.

    Blocks of 100 milliseconds that are more than 30 decibels below the
    loudest block do not count, so that pauses do not matter.
    """
    data, rate = pieces.material.audio.data, pieces.material.sample_rate
    width = min(len(data), int(0.1 * rate))
    power = np.mean(data[: len(data) // width * width] ** 2, axis=1).reshape(-1, width).mean(axis=1)
    return float(10 * np.log10(power[power >= power.max() * 1e-3].mean()))


def common_rate(sets: list[PieceSet], settings: InteractionSettings) -> int:
    return settings.rate or max(p.material.sample_rate for p in sets)


def prepare_recordings(sets: list[PieceSet], settings: InteractionSettings) -> list[Recording]:
    """Bring all recordings to one sample rate and measure their pieces."""
    if len(sets) != len(settings.recordings):
        raise ValueError(f"There are {len(sets)} recordings and {len(settings.recordings)} settings.")
    rate = common_rate(sets, settings)
    out = []
    for pieces, own in zip(sets, settings.recordings):
        beyond = [i + 1 for i in own.excluded if not 0 <= i < len(pieces)]
        if beyond:
            raise ValueError(
                f"{pieces.material.name} has {len(pieces)} pieces, so {beyond} cannot be excluded."
            )
        sweep = settings.compare == "sweep" and settings.sweep == "match.pitch"
        if settings.match.on and (settings.match.pitch or sweep):
            pieces.measure_pitches()  # before the conversion, so that it is done only once
        pieces = at_rate(pieces, rate)
        allowed = usable(pieces, frozenset(own.excluded))
        out.append(Recording(pieces, own, piece_strengths(pieces), allowed, len(out)))
    if settings.levels == "equal":
        level = [_loudness(r.pieces) for r in out]
        for r, own_level in zip(out, level):
            r.scale = 10 ** ((max(level) - own_level) / 20)
    return out


def result_tempo(sets: list[PieceSet], settings: InteractionSettings) -> tuple[float, str]:
    """The project tempo and where it comes from."""
    return project_tempo(settings.tempo, [p.material for p in sets])


def result_bars(sets: list[PieceSet], settings: InteractionSettings) -> int:
    return settings.bars or max(
        loop_bars(p.material, SliceSettings(order=own.order))
        for p, own in zip(sets, settings.recordings)
    )


# ── Interaction 1: rhythm ───────────────────────────────────────


def _taken(strength: np.ndarray, share: float, pick: str, rng: np.random.Generator) -> np.ndarray:
    """Which of the events are taken. A larger share only adds events."""
    order = rng.permutation(len(strength))
    if pick == "loudest":
        order = np.argsort(-np.round(strength, 3), kind="stable")
    out = np.zeros(len(strength), dtype=bool)
    out[order[: int(round(share * len(strength)))]] = True
    return out


def _event_strength(recording: Recording, event: Event) -> float:
    return float(recording.relative[event.piece] + 20 * np.log10(max(event.gain, 1e-6)))


def _heard(recording: Recording, events: list[TrackEvent]) -> list[TrackEvent]:
    """The events that are not silent, in the order of time."""
    found = [e for e in events if not recording.pieces.pieces[e.piece].silent and e.gain > 0]
    return sorted(found, key=lambda e: e.start)


def follow_rhythm(
    recordings: list[Recording], tracks: list[list[TrackEvent]], leaders: list[int],
    follower: int, s: RhythmSettings, grid: Grid, rng: np.random.Generator,
) -> list[TrackEvent]:
    """The follower's new events: its pieces at the leaders' times."""
    rate = recordings[follower].pieces.material.sample_rate
    moments: list[tuple[float, float]] = []  # start and strength
    found = sorted(
        (e.start % grid.length, _event_strength(recordings[i], e))
        for i in leaders for e in _heard(recordings[i], tracks[i])
    )
    for start, strength in found:
        if moments and start - moments[-1][0] < SAME_MOMENT * rate:
            moments[-1] = (moments[-1][0], max(moments[-1][1], strength))
        else:
            moments.append((start, strength))
    own = _heard(recordings[follower], tracks[follower])
    lead_rng, own_rng = rng.spawn(2)
    taken = _taken(np.array([m[1] for m in moments]), s.share, s.pick, lead_rng)
    kept = _taken(
        np.array([_event_strength(recordings[follower], e) for e in own]), s.own, s.pick, own_rng
    )
    stay = [e for e, keep in zip(own, kept) if keep]
    if not own:
        return stay
    moments = [m for m, take in zip(moments, taken) if take]
    borders = np.array(sorted([*(m[0] for m in moments), *(e.start for e in stay), grid.length]))
    out = []
    for number, (start, strength) in enumerate(moments):
        if s.choose == "moment":
            before = [e for e in own if e.start <= start + SAME_MOMENT * rate]
            model = (before or own)[-1]
        else:
            model = own[number % len(own)]
        own_strength = _event_strength(recordings[follower], model)
        gain = model.gain * 10 ** (s.follow * (strength - own_strength) / 20)
        later = borders[borders > start + 1]
        length = (later[0] if len(later) else start + grid.step) - start
        out.append(replace(model, start=start, length=length, gain=gain))
    return sorted([*out, *stay], key=lambda e: e.start)


# ── Interaction 2: matching ─────────────────────────────────────


@dataclass
class _Described:
    """The properties of the pieces of one recording, ready to compare."""

    tone: np.ndarray
    loudness: np.ndarray
    length: np.ndarray
    pitch: np.ndarray


def _describe(recording: Recording, relative: float) -> _Described:
    pieces, allowed = recording.pieces.pieces, recording.allowed
    rate = recording.pieces.material.sample_rate

    def shifted(values: np.ndarray) -> np.ndarray:
        """Move the average of the recording towards 0."""
        known = values[allowed]
        known = known[np.isfinite(known)] if known.ndim == 1 else known
        return values - relative * known.mean(axis=0) if len(known) else values

    return _Described(
        shifted(np.stack([p.features[:24] for p in pieces])),
        shifted(recording.relative / 10),
        shifted(np.log2([p.length / rate for p in pieces])),
        shifted(np.array([np.nan if p.pitch is None else p.pitch for p in pieces]) / 6),
    )


def differences(model: _Described, number: int, pool: _Described, s: MatchSettings) -> np.ndarray:
    """How different each piece of the pool is from piece ``number``.

    One unit is 10 decibels of tone colour or loudness, a factor of two in
    length, or 6 semitones of pitch. A pitch counts at most 2 units, and a
    piece without a clear pitch gets these 2 units. If the model itself has
    no clear pitch, pitch does not count.
    """
    total = s.tone * np.sum((pool.tone - model.tone[number]) ** 2, axis=1)
    total = total + s.loudness * (pool.loudness - model.loudness[number]) ** 2
    total = total + s.length * (pool.length - model.length[number]) ** 2
    if np.isfinite(model.pitch[number]):
        gap = np.nan_to_num(np.abs(pool.pitch - model.pitch[number]), nan=2.0)
        total = total + s.pitch * np.minimum(gap, 2.0) ** 2
    return np.sqrt(total)


def replace_matches(
    recordings: list[Recording], events: list[TrackEvent], leader: int, followers: list[int],
    s: MatchSettings, seed: list[int],
) -> list[TrackEvent]:
    """The leader's events, with pieces replaced by similar pieces of the followers."""
    model = _describe(recordings[leader], s.relative)
    pool = [(f, piece) for f in followers for piece in recordings[f].allowed]
    described = {f: _describe(recordings[f], s.relative) for f in followers}
    used: Counter = Counter()
    ranking: dict[int, list[tuple[int, int]]] = {}
    out = []
    for number, event in enumerate(events):
        piece = recordings[leader].pieces.pieces[event.piece]
        rng = np.random.default_rng([*seed, piece.number if s.same else number])
        play, u = rng.random(2)
        if piece.silent or play >= s.share:
            out.append(event)
            continue
        if piece.number not in ranking:
            apart = np.concatenate([
                differences(model, piece.number, described[f], s)[recordings[f].allowed]
                for f in followers
            ])
            ranking[piece.number] = [pool[i] for i in np.argsort(apart, kind="stable")]
        options = ranking[piece.number]
        if s.limit:
            if all(used[o] >= s.limit for o in options):
                used.clear()  # every piece had its turn
            options = [o for o in options if used[o] < s.limit]
        weights = max(1.0 - s.similarity, 1e-9) ** np.arange(len(options), dtype=float)
        edges = np.cumsum(weights / weights.sum())
        chosen = options[min(int(np.searchsorted(edges, u)), len(options) - 1)]
        used[chosen] += 1
        source, new = chosen
        old_level = recordings[leader].strength[piece.number] + 20 * np.log10(recordings[leader].scale)
        new_level = recordings[source].strength[new] + 20 * np.log10(recordings[source].scale)
        gain = event.gain * 10 ** (s.follow * (old_level - new_level) / 20)
        out.append(replace(event, piece=new, source=source, gain=gain))
    return out


# ── Interaction 3: loudness control ─────────────────────────────


def control_amount(track: np.ndarray, rate: int, s: ControlSettings) -> np.ndarray:
    """How strongly a track controls another one at each sample, from 0 to 1.

    The track is treated as a loop everywhere: its end leads into its start.
    The result therefore also joins without a jump.
    """
    n = len(track)
    if not np.any(track):
        return np.zeros(n)
    spectrum = fft.rfft(track, axis=0)
    hz = np.maximum(fft.rfftfreq(n, 1 / rate), 1e-6)
    band = 1 / np.sqrt((1 + (max(s.low, 1e-3) / hz) ** 8) * (1 + (hz / s.high) ** 8))
    level = envelope(fft.irfft(spectrum * band[:, None], n, axis=0), rate)
    if level.max() < 1e-3 * envelope(track, rate).max():
        return np.zeros(n)  # nothing but rounding errors and leakage in this band
    decibels = 20 * np.log10(np.maximum(level / level.max(), 1e-6))
    count = max(1, round(n * CONTROL_RATE / rate))
    places = np.arange(count) * n / count
    wanted = np.interp(places, np.arange(n), np.clip(1 + decibels / s.range, 0, 1), period=n)

    def part(milliseconds: float) -> float:
        """The part of the way to the wanted value that is gone in one step."""
        return 1.0 if milliseconds <= 0 else 1 - np.exp(-1000 / CONTROL_RATE / milliseconds)

    up, down = part(s.attack), part(s.release)
    now, amount = float(wanted.mean()), np.zeros(count)
    for _ in range(200):  # until the end of the loop leads into its start
        first = now
        for i, goal in enumerate(wanted.tolist()):
            now += (up if goal > now else down) * (goal - now)
            amount[i] = now
        if abs(now - first) < 1e-6:
            break
    return np.interp(np.arange(n), places, amount, period=n)


def control_gain(amount: np.ndarray, s: ControlSettings) -> np.ndarray:
    """The follower's volume at each sample, from the amount of control."""
    lowered = amount if s.mode == "duck" else 1 - amount
    return 10 ** (-s.depth * lowered / 20)


# ── Rendering ───────────────────────────────────────────────────


@dataclass
class Interaction:
    """One finished variation."""

    index: int
    style: str
    """The interactions that are active in it, in words."""
    settings: InteractionSettings
    tempo: float
    bars: int
    sample_rate: int
    tracks: list[np.ndarray]
    """One for each recording. Stored with 32 bits to save memory. Make room
    never changes them."""
    events: list[list[TrackEvent]]
    description: str
    warnings: list[str] = field(default_factory=list)
    audible: list[float] = field(default_factory=list)
    """The audibility of each track in the mix that is played, from 0 to 1."""
    played: np.ndarray | None = None
    """The mix with room made for covered tracks, if that is switched on."""

    @property
    def mix(self) -> np.ndarray:
        """The mix that is played: the sum of the tracks, unless room was made."""
        if self.played is not None:
            return self.played.astype(np.float64)
        return np.sum([t.astype(np.float64) for t in self.tracks], axis=0)

    def audio(self, track: int | None = None) -> Audio:
        return Audio(self.mix if track is None else self.tracks[track], self.sample_rate, 24)


NAMES = {"rhythm": "rhythm", "match": "matching", "control": "loudness control", "imprint": "imprint"}


def _own_seed(seed: int, recording: int) -> int:
    """Another seed for each recording. The first keeps the seed itself, so
    that it sounds as it does alone with the same settings."""
    return seed if recording == 0 else int(np.random.SeedSequence([seed, recording]).generate_state(1)[0])


def render_interaction(
    recordings: list[Recording], settings: InteractionSettings, tempo: float, bars: int, index: int = 0,
    memo: Memo | None = None,
) -> Interaction:
    """Make variation ``index`` (from 0), before the volume is set.

    ``memo`` keeps the analyses of the imprint for the next variation.
    """
    s, draws, special = settings.variation(index)
    rate = recordings[0].pieces.material.sample_rate
    count = len(recordings)
    grid = Grid(step_samples(tempo, rate), bars)
    seeds = [_own_seed(s.seed, i) for i in range(count)]
    # A step of a sweep can change the order or the treatment of a recording.
    recordings = [replace(r, settings=own) for r, own in zip(recordings, s.recordings)]

    own_events = []
    for i, r in enumerate(recordings):
        events = arrange(
            r.pieces, r.pieces, r.settings.order, grid, frozenset(r.settings.excluded), seeds[i], draws
        )
        own_events.append([TrackEvent(**vars(e), source=i) for e in events])

    tracks = list(own_events)
    if s.rhythm.on:
        links = pairs(s.rhythm.direction, count)
        for f in {f for _, f in links}:
            leaders = [a for a, b in links if b == f]
            rng = np.random.default_rng([seeds[f], draws, 3])
            tracks[f] = follow_rhythm(recordings, own_events, leaders, f, s.rhythm, grid, rng)
    if s.match.on:
        links, before = pairs(s.match.direction, count), list(tracks)
        for a in {a for a, _ in links}:
            followers = [f for b, f in links if b == a]
            tracks[a] = replace_matches(
                recordings, before[a], a, followers, s.match, [seeds[a], draws, 4]
            )

    players = [
        Player(r.pieces, r.settings.treat, grid.step, frozenset(r.settings.excluded), seeds[i], draws,
               longest=grid.length)
        for i, r in enumerate(recordings)
    ]
    sound = [np.zeros((grid.length, 2)) for _ in range(count)]
    for i, (events, own) in enumerate(zip(list(tracks), recordings)):
        # An event keeps its number, so leaving out others does not change it.
        numbers = range(len(events))
        if thin := own.settings.order.thin:
            loud = [
                recordings[e.source].strength[e.piece]
                + 20 * np.log10(max(e.gain * recordings[e.source].scale, 1e-6)) for e in events
            ]
            numbers = thinned(events, loud, thin, grid.step)
            tracks[i] = events = [events[k] for k in numbers]
        choke = own.settings.treat.choke
        gaps = until_next(events, grid.length, SAME_MOMENT * rate) if choke else [0.0] * len(events)
        for number, e, until in zip(numbers, events, gaps):
            players[e.source].play(
                sound[i], replace(e, gain=e.gain * recordings[e.source].scale), number, until,
                choke,
            )

    warnings = []
    muted: set[int] = set()
    links = pairs(s.imprint.direction, count) if s.imprint.on else []
    leaders, followers = {a for a, _ in links}, {f for _, f in links}

    def harsher(i: int, x: np.ndarray) -> np.ndarray:
        return set_harshness(x, rate, recordings[i].settings.treat.harshness)

    # An imprint evens out its follower, so the harshness of that comes afterwards.
    leading = [x if i in followers - leaders else harsher(i, x) for i, x in enumerate(sound)]
    if not links:
        sound = leading
    else:
        printed = imprint_tracks(sound, leading, tracks, links, recordings, s.imprint, memo or Memo())
        muted = printed.muted
        sound = [harsher(i, x) if i in followers else x for i, x in enumerate(printed.sound)]
        # A muted track still controls the loudness of others.
        leading = [old if i in muted else new for i, (old, new) in enumerate(zip(leading, sound))]
        for f in sorted(printed.replaced):
            changed = [
                NAMES[name] for name, place in (("rhythm", 1), ("match", 0))
                if getattr(s, name).on
                and f in [link[place] for link in pairs(getattr(s, name).direction, count)]
            ]
            own = recordings[f].settings
            if own.order.thin:
                changed.append("leaving out of weak hits")
            if own.treat.choke and s.imprint.method != "hits":
                changed.append("shortening of pieces")
            if changed:
                warnings.append(
                    f"Track {LABELS[f]} is made from a passage of its recording, so the "
                    f"{', '.join(changed)} of {LABELS[f]} cannot be heard. Use its track as the "
                    "sound of the imprint to hear this."
                )
        tracks = [[] if i in printed.replaced else events for i, events in enumerate(tracks)]
    if s.control.on:
        gains = [np.ones(grid.length) for _ in range(count)]
        amounts: dict[int, np.ndarray] = {}
        for a, f in pairs(s.control.direction, count):
            if a not in amounts:
                amounts[a] = control_amount(leading[a], rate, s.control)
                if not amounts[a].any():
                    result = (
                        "its loudness controls nothing" if s.control.mode == "duck"
                        else f"it never opens the other track, which stays {s.control.depth:g} "
                        "decibels lower"
                    )
                    warnings.append(
                        f"Track {LABELS[a]} has no sound between {s.control.low:g} and "
                        f"{s.control.high:g} hertz, so {result}."
                    )
            gains[f] = gains[f] * control_gain(amounts[a], s.control)
        sound = [x * gain[:, None] for x, gain in zip(sound, gains)]
    sound = [x * 10 ** (r.settings.volume / 20) for x, r in zip(sound, recordings)]
    sound = [x.astype(np.float32) for x in sound]
    heard_as = make_room(sound, rate, s.room)
    played = np.sum(heard_as, axis=0, dtype=np.float64).astype(np.float32) if s.room else None
    audible = audibility(heard_as, rate)
    for i, x in enumerate(sound):
        if not x.any() and i not in muted:
            why = "no event is left in it"
            if s.imprint.on and i in [f for _, f in pairs(s.imprint.direction, count)]:
                why = "the imprint has no sound, because one of its two sounds is silent"
            warnings.append(f"Track {LABELS[i]} is silent: {why}.")
        elif i not in muted and audible[i] < INAUDIBLE:
            warnings.append(
                f"Track {LABELS[i]} is practically inaudible in the mix, because the other tracks "
                "cover it. Its own file is not affected. To hear it in the mix, "
                + ("raise Make room (room)." if s.room < 1 else "raise its volume or lower the others.")
            )
    active = s.active()
    style = " + ".join(NAMES[a] for a in active) or "no interaction"
    text = _describe_result(s, tracks, count, muted)
    if any(p.treated for p in players):
        text += f" {sum(p.treated for p in players)} events with effects."
    if s.room:
        text += f" Make room: {s.room:g}, only in the mix that is played."
    changed = [
        f"{LABELS[i]} {r.settings.treat.harshness:+g}"
        for i, r in enumerate(recordings) if r.settings.treat.harshness
    ]
    if changed:
        text += f" Harshness: {', '.join(changed)}."
    heard = ", ".join(
        f"{LABELS[i]} {in_words(v)} ({v:.0%})" for i, v in enumerate(audible) if i not in muted
    )
    text += f" In the mix: {heard}."
    if special:
        text = f"{special}. {text}"
    return Interaction(index + 1, style, s, tempo, bars, rate, sound, tracks, text, warnings, audible,
                       played)


def _describe_result(s: InteractionSettings, tracks: list[list[TrackEvent]], count: int,
                     muted: set[int] = frozenset()) -> str:
    def said(direction: str) -> str:
        return " and ".join(f"{LABELS[a]} leads {LABELS[b]}" for a, b in pairs(direction, count))

    parts = []
    if s.rhythm.on:
        parts.append(f"Rhythm: {said(s.rhythm.direction)}, {s.rhythm.share:.0%} of the events.")
    if s.match.on:
        changed = sum(e.source != i for i, events in enumerate(tracks) for e in events)
        parts.append(f"Matching: {said(s.match.direction)}, {changed} pieces replaced.")
    if s.control.on:
        what = "lowers" if s.control.mode == "duck" else "opens"
        who = " and ".join(
            f"{LABELS[a]} {what} {LABELS[b]}" for a, b in pairs(s.control.direction, count)
        )
        parts.append(f"Loudness control: {who} by up to {s.control.depth:g} decibels.")
    if s.imprint.on:
        parts.append(f"Imprint ({METHODS[s.imprint.method].lower()}): {said(s.imprint.direction)}.")
        if muted:
            parts.append(f"The own track of {' and '.join(LABELS[i] for i in sorted(muted))} is muted.")
    counts = ", ".join(f"{LABELS[i]} {len(events)}" for i, events in enumerate(tracks))
    return " ".join([*parts, f"Events: {counts}."])


def make_interactions(
    sets: list[PieceSet], settings: InteractionSettings
) -> list[Interaction]:
    """Make all variations.

    One single volume is used for all tracks of all variations. It puts the
    highest peak of any track, or sum of tracks, at -1 decibel. The balance between the
    tracks is therefore kept, the tracks add up to the mix, and variations
    can be compared without a jump in level.
    """
    settings.validate()
    recordings = prepare_recordings(sets, settings)
    tempo, bars = result_tempo(sets, settings)[0], result_bars(sets, settings)
    memo = Memo()
    made = [
        render_interaction(recordings, settings, tempo, bars, i, memo) for i in range(settings.count())
    ]
    peak = max(
        float(np.abs(x).max()) for m in made for x in [np.sum(m.tracks, axis=0, dtype=float), *m.tracks]
    )
    if peak > 0:
        for m in made:
            m.tracks = [(x * (PEAK / peak)).astype(np.float32) for x in m.tracks]
        # Mixes with more room can have higher peaks. The tracks do not depend on that.
        loud = [m for m in made if m.played is not None]
        highest = max([peak, *(float(np.abs(m.played).max()) for m in loud)])
        for m in loud:
            m.played = (m.played * (PEAK / highest)).astype(np.float32)
    return made


def remarks(sets: list[PieceSet], settings: InteractionSettings) -> list[str]:
    """What the person should know about how the recordings are used."""
    tempo, origin = result_tempo(sets, settings)
    out = [f"The project tempo is {tempo:.2f} BPM, {origin}."]
    for label, p, own in zip(LABELS, sets, settings.recordings):
        m = p.material
        if m.tempo is None:
            placed = (
                "Its pieces are put on the nearest sixteenth notes of the project"
                if own.order.even == 1 else "Its pieces keep all or part of their free timing"
            )
            out.append(f"{label} ({m.name}): {m.tempo_origin}. {placed}, and its speed is not changed.")
        elif abs(m.tempo / tempo - 1) > 0.005:
            out.append(
                f"{label} ({m.name}) has a tempo of {m.tempo:.2f} BPM ({m.tempo_origin}). Its "
                f"rhythm is played {tempo / m.tempo:.2f} times as fast, to reach {tempo:.2f} BPM. "
                "Its pieces keep their pitch and length unless you choose otherwise."
            )
        out += [f"{label}: {note}" for note in [*m.notes, *p.notes]]
    return out
