"""Cut one recording into pieces, order them, and make loops.

The three choices are independent of each other:

1. how to cut (:mod:`ession.looplab.cutting`),
2. how to order (:mod:`ession.looplab.ordering`),
3. what to do to each piece (:mod:`ession.looplab.treatment`), which is
   nothing by default.

No sound is added that is not in the recording. Two changes are always
made. Sound that is too low to be heard is removed from the recording before
it is cut, and the volume of the finished loop is set so that its highest
peak is at -1 decibel. Nothing else is evened out.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from ession.audio import Audio
from ession.looplab.cutting import CUTS, EDGE_SECONDS, CutSettings, Material, PieceSet, cut
from ession.looplab.effects import place
from ession.looplab.mixing import set_harshness
from ession.looplab.ordering import (
    ORDERS,
    STEPS_PER_BAR,
    Event,
    Grid,
    OrderSettings,
    arrange,
    thinned,
    until_next,
    usable,
)
from ession.looplab.pitch_track import NOTE_NAMES, find_key, move_in_key
from ession.looplab.render import PEAK, step_samples
from ession.looplab.treatment import EFFECTS, TreatSettings, choked, draw, treat

DEFAULT_TEMPO = 120.0
"""The project tempo if none was typed and no recording has a tempo."""

COMPARE = {
    "chance": "Only the random choices",
    "order": "The way to order",
    "change": "The amount of change, from 0 to 1",
}


@dataclass
class Recipe:
    """The three choices for one recording, and the pieces that are left out."""

    cut: CutSettings = field(default_factory=CutSettings)
    order: OrderSettings = field(default_factory=OrderSettings)
    treat: TreatSettings = field(default_factory=TreatSettings)
    excluded: tuple[int, ...] = ()
    """Pieces that are not used, counted from 0."""

    def validate(self) -> None:
        self.cut.validate()
        self.order.validate()
        self.treat.validate()

    def set(self, name: str, value) -> None:
        """Set one setting by its name, such as ``order.change``.

        Effects are named ``chance.reverse`` and ``amount.pitch``. Text
        is turned into the right type.
        """
        group, _, key = name.rpartition(".")
        if group in ("chance", "amount"):
            if key not in EFFECTS:
                raise ValueError(f"There is no effect {key!r}; use one of {tuple(EFFECTS)}")
            getattr(self.treat, group)[key] = float(value)
            return
        target = {"": self, "cut": self.cut, "order": self.order, "treat": self.treat}.get(group)
        if key in ("cut", "order", "treat", "chance", "amount", "excluded"):
            target = None
        set_field(target, key, name, value)

    def values(self) -> dict[str, object]:
        """Every setting by the name that :meth:`set` uses."""
        out: dict[str, object] = {
            f.name: getattr(self, f.name) for f in fields(self)
            if f.name not in ("cut", "order", "treat", "excluded")
        }
        for group in ("cut", "order", "treat"):
            for key, value in asdict(getattr(self, group)).items():
                if key in ("chance", "amount"):
                    out.update({f"{key}.{effect}": v for effect, v in value.items()})
                else:
                    out[f"{group}.{key}"] = value
        return out


def set_field(target, key: str, name: str, value) -> None:
    """Set the field ``key`` of a settings object. Text is turned into the
    type of the field. ``name`` is the full name, for messages. A field
    that may be None gets None for 0, which means "automatic"."""
    known = {} if target is None else {f.name: str(f.type) for f in fields(target)}
    if key not in known:
        raise ValueError(f"There is no setting {name!r}")
    kind = known[key]
    if kind == "bool":
        if isinstance(value, str):
            if value.lower() not in ("yes", "no", "true", "false", "1", "0"):
                raise ValueError(f"{name} must be yes or no")
            value = value.lower() in ("yes", "true", "1")
        value = bool(value)
    elif kind == "str":
        value = str(value or "").strip()
    else:
        convert = int if kind.startswith("int") else float
        value = convert(value)
        if kind.endswith("| None"):
            value = value or None
    setattr(target, key, value)


@dataclass
class SliceSettings(Recipe):
    """All settings of the slicer."""

    tempo: float | None = None
    """Project tempo in BPM: the grid of the loop. None takes the source
    tempo, and :data:`DEFAULT_TEMPO` if the recording has none."""
    bars: int | None = None
    """Length in bars of four beats. None follows the recording."""
    variations: int = 6
    compare: str = "chance"
    """What differs between the variations (:data:`COMPARE`)."""
    seed: int = 0

    def validate(self) -> None:
        super().validate()
        if self.tempo is not None and not 40 <= self.tempo <= 300:
            raise ValueError("The project tempo must be between 40 and 300 BPM")
        if self.bars is not None and not 1 <= self.bars <= 64:
            raise ValueError("bars must be between 1 and 64")
        if not 1 <= self.variations <= 32:
            raise ValueError("variations must be between 1 and 32")
        if self.seed < 0:
            raise ValueError("The seed must be 0 or a positive whole number.")
        if self.compare not in COMPARE:
            raise ValueError(f"compare must be one of {tuple(COMPARE)}")


class Preset(dict):
    """A set of values, with a ``label`` and a ``help`` text."""

    def __init__(self, label: str, help: str, **values) -> None:
        super().__init__({k.replace("__", "."): v for k, v in values.items()})
        self.label, self.help = label, help


PRESETS = {
    "rearrange": Preset(
        "Rearrange a drum loop",
        "Cuts on the beat grid and keeps the original order, except that about half of the "
        "pieces are exchanged for others.",
        cut__method="beats", cut__division=2,
        order__method="original", order__change=0.5, order__alike=0.3, treat__fit="cut",
    ),
    "hits": Preset(
        "One piece per hit",
        "Cuts a drum loop at every hit, keeps each hit whole, and plays the hits in a new "
        "order in the rhythm of the recording.",
        cut__method="hits",
        order__method="shuffle", order__rhythm="source", treat__fit="whole",
    ),
    "bass": Preset(
        "Rearrange a bass line",
        "Cuts where the note changes, and orders the notes with a Markov chain that has "
        "learned which kind of note followed which. The original pitches are kept.",
        cut__method="notes", cut__shortest=100.0,
        order__method="markov", order__rhythm="own", order__longest=8,
        order__phrase=2, order__evolve=0.2, treat__fit="cut",
    ),
    "oneshot": Preset(
        "Percussion from one sound",
        "Cuts a single sound into pieces of equal energy and plays them, and the whole "
        "sound, in three Euclidean patterns at once.",
        cut__method="energy", cut__count=8, cut__whole=True,
        order__method="euclid", order__voices=3, order__pulses=5, order__step=1,
        order__change=0.15, order__alike=0.6, order__phrase=2, order__evolve=0.15,
        order__accent=0.3, treat__fit="whole",
    ),
    "texture": Preset(
        "Track from an unstructured sound",
        "Cuts any sound into grains and walks between grains that sound alike. A phrase of "
        "one bar repeats and slowly changes, which gives the sound a structure.",
        cut__method="grains", cut__grain_ms=180.0, cut__grain_count=64,
        order__method="graph", order__rhythm="even", order__step=1, order__palette=10,
        order__phrase=1, order__evolve=0.2, order__rests=0.25, order__accent=0.4,
        treat__fit="whole",
    ),
}
"""Starting points for five uses. Every value can be changed afterwards."""


def preset_settings(name: str) -> SliceSettings:
    """The default settings with the values of one preset filled in."""
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; use one of {tuple(PRESETS)}")
    settings = SliceSettings()
    for key, value in PRESETS[name].items():
        settings.set(key, value)
    return settings


@dataclass
class SliceVariation:
    """One finished loop."""

    index: int
    tempo: float
    bars: int
    sample_rate: int
    mix: np.ndarray
    voices: list[np.ndarray]
    """The separate patterns, if there are several. Their sum is the mix."""
    events: list[Event]
    description: str

    def audio(self, voice: int | None = None) -> Audio:
        return Audio(self.mix if voice is None else self.voices[voice], self.sample_rate, 24)


def project_tempo(typed: float | None, materials: list[Material]) -> tuple[float, str]:
    """The one tempo that all results share, and where it comes from.

    It is the typed one, or else that of the first recording with a tempo,
    or else :data:`DEFAULT_TEMPO`.
    """
    if typed:
        return float(typed), "set by hand"
    for m in materials:
        if m.tempo:
            return float(m.tempo), f"from {m.name or 'the recording'}"
    return DEFAULT_TEMPO, "the default, because no recording has a tempo"


def loop_tempo(material: Material, settings: SliceSettings) -> float:
    return project_tempo(settings.tempo, [material])[0]


def loop_bars(material: Material, settings: SliceSettings) -> int:
    """The chosen number of bars. Automatic is the nearest of 1, 2, 4 and
    8 to the length of the recording if the loop uses its rhythm. It is
    4 for other rhythms, and for a recording without a tempo."""
    if settings.bars:
        return settings.bars
    order = settings.order
    if not material.tempo or order.rhythm != "source" or order.method in ("euclid", "lsystem"):
        return 4
    own = material.audio.duration * material.tempo / 240.0
    return min((1, 2, 4, 8), key=lambda b: abs(np.log2(b / own)))


def key_of(pieces: PieceSet, settings: TreatSettings) -> tuple[int, str] | None:
    """The key to move notes in: set by hand, or found from the pitches."""
    if settings.key != "auto":
        return NOTE_NAMES.index(settings.key), settings.scale
    pieces.measure_pitches()
    known = [p for p in pieces.pieces if p.pitch is not None and not p.silent and not p.extra]
    return find_key([p.pitch for p in known], [p.length for p in known])


def key_remark(pieces: PieceSet, settings: TreatSettings) -> str:
    """What the page says about moving notes within the key."""
    if settings.move_chance == 0:
        return ""
    pieces.measure_pitches()
    known = sum(p.pitch is not None for p in pieces.pieces)
    key = key_of(pieces, settings)
    if known == 0:
        return "No piece has a clear pitch, so no notes are moved within a key."
    if key is None:
        return (
            "Fewer than three different notes were found, so the key is unknown and no notes "
            "are moved. Choose the key by hand to move them."
        )
    found = "set by hand" if settings.key != "auto" else "estimated, and may be wrong"
    return (
        f"Notes move within {NOTE_NAMES[key[0]]} {key[1]} ({found}). {len(pieces) - known} of "
        f"{len(pieces)} pieces have no clear pitch and stay as they are."
    )


def variation_settings(settings: SliceSettings, index: int) -> SliceSettings:
    """The settings of variation ``index`` (from 0) when comparing."""
    out = copy.deepcopy(settings)
    if settings.compare == "order":
        methods = list(ORDERS)
        first = methods.index(settings.order.method)
        out.order.method = methods[(first + index) % len(methods)]
        if out.order.method == "original" and out.order.change == 0:
            out.order.change = 0.3
    elif settings.compare == "change":
        out.order.change = index / max(1, settings.variations - 1)
    return out


STRENGTH_SECONDS = 0.05
SAME_MOMENT = 0.005
"""Events that are closer than this (in seconds) count as one moment."""
CHOKE_SECONDS = 0.005
"""The shortest fade of a piece that is stopped by the next one."""


def piece_strengths(pieces: PieceSet) -> np.ndarray:
    """Loudness of each piece in decibels: that of its loudest 50 milliseconds."""
    data, rate = pieces.material.audio.data, pieces.material.sample_rate
    total = np.concatenate([[0.0], np.cumsum(np.mean(data**2, axis=1))])
    width = int(STRENGTH_SECONDS * rate)
    out = []
    for p in pieces.pieces:
        size = min(width, p.length)
        sums = total[p.start + size : p.end + 1] - total[p.start : p.end + 1 - size]
        out.append(10 * np.log10(max(float(sums.max()) / size, 0.0) + 1e-18))
    return np.array(out)


class Player:
    """Turns events into sound: it treats each piece and places it in a loop.

    ``seed`` and ``draws`` decide the random treatment. A piece that is
    treated in the same way twice is computed once. A whole piece stops after
    ``longest`` samples, so that a drone is not laid over itself in a loop
    that is shorter than the drone (None: no limit).
    """

    def __init__(
        self, sounds: PieceSet, treat: TreatSettings, step: int,
        excluded: frozenset[int] = frozenset(), seed: int = 0, draws: int = 0,
        longest: int | None = None,
    ) -> None:
        self.sounds, self.settings, self.step = sounds, treat, step
        self.seed, self.draws, self.longest = seed, draws, longest
        self.key = None
        if treat.move_chance > 0 or treat.chance.get("ring"):
            # Ringing uses the pitch of the piece. Without this line it would
            # depend on whether the pitches were measured earlier.
            sounds.measure_pitches()
        if treat.move_chance > 0:
            self.key = key_of(sounds, treat)
        self.loudest = max(sounds.pieces[i].level_db for i in usable(sounds, excluded))
        self.treated = self.notes_moved = 0
        self._cache: dict[tuple, tuple[np.ndarray, int]] = {}

    def play(self, buffer: np.ndarray, event: Event, number: int, until: float = 0.0, choke: float = 0.0) -> None:
        """Add an event to a loop. ``number`` counts the events of the loop.
        ``choke`` shortens it at the next event of the track, after ``until`` samples."""
        sounds, t = self.sounds, self.settings
        sr = sounds.material.sample_rate
        piece = sounds.pieces[event.piece]
        slot = max(8, int(round(event.length)))
        chosen = draw(t, [self.seed, self.draws, 1, event.piece if t.same else number])
        self.treated += bool(chosen)
        move = 0.0
        # Whether the same piece moves is drawn per event: a new melody
        # needs the same note at different pitches.
        rng = np.random.default_rng([self.seed, self.draws, 2, number])
        u, v = rng.random(2)
        if self.key and piece.pitch is not None and u < t.move_chance:
            options = [d for d in range(-t.move_range, t.move_range + 1) if d] or [0]
            move = move_in_key(piece.pitch, options[int(v * len(options))], *self.key)
        self.notes_moved += move != 0
        # The slot length only matters to some choices.
        length = 0 if t.fit == "whole" and "stutter" not in chosen else slot
        name = (event.piece, length, round(move, 6), tuple(chosen.items()))
        if name not in self._cache:
            hz = None if piece.pitch is None else 440 * 2 ** ((piece.pitch - 69) / 12)
            edge = int(EDGE_SECONDS * sr)
            raw = sounds.raw(event.piece)
            if self.longest and t.fit == "whole":
                raw = raw[: self.longest + edge]  # the fades overlap where the loop repeats
            self._cache[name] = treat(
                raw, sr, t, chosen, slot, self.step,
                sounds.fade, edge, move, hz,
            )
        gain = event.gain
        if t.even_loudness and not piece.silent:
            gain *= 10 ** (t.even_loudness * (self.loudest - piece.level_db) / 20)
        sound, lead = self._cache[name]
        if choke:
            sound = choked(sound, lead + int(round(until)), choke, int(CHOKE_SECONDS * sr))
        place(buffer, sound, int(round(event.start)) - lead, gain)


def render(
    sounds: PieceSet, settings: SliceSettings, index: int = 0,
    rhythm: PieceSet | None = None,
) -> SliceVariation:
    """Make variation ``index`` (counted from 0).

    ``rhythm`` is the piece set whose cut points give the rhythm. It is
    ``sounds`` unless another one is given. An automatic tempo and length
    follow the recording that gives the rhythm. The two recordings may
    have different sample rates; the loop has that of ``sounds``.
    """
    settings.validate()
    s = variation_settings(settings, index)
    material, t = sounds.material, s.treat
    sr = material.sample_rate
    leader = (rhythm or sounds).material
    tempo, bars = loop_tempo(leader, s), loop_bars(leader, s)
    grid = Grid(step_samples(tempo, sr), bars)
    # Comparing the amount of change keeps the random numbers equal, so
    # that the amount is the only difference.
    draws = 0 if s.compare == "change" else index
    excluded = frozenset(s.excluded)
    events = arrange(rhythm or sounds, sounds, s.order, grid, excluded, s.seed, draws)

    player = Player(sounds, t, grid.step, excluded, s.seed, draws)
    count = max((e.voice for e in events), default=0) + 1
    voices = [np.zeros((grid.length, 2)) for _ in range(count)]
    # An event keeps its number, so leaving out others does not change it.
    numbers = range(len(events))
    if s.order.thin:
        strength = piece_strengths(sounds)
        loud = [strength[e.piece] + 20 * np.log10(max(e.gain, 1e-6)) for e in events]
        numbers = thinned(events, loud, s.order.thin, grid.step)
        events = [events[i] for i in numbers]
    gaps = [0.0] * len(events)
    for voice in range(count if t.choke else 0):  # each voice is a track of its own
        own = [i for i, e in enumerate(events) if e.voice == voice]
        for i, gap in zip(own, until_next([events[i] for i in own], grid.length, SAME_MOMENT * sr)):
            gaps[i] = gap
    for number, event, until in zip(numbers, events, gaps):
        player.play(voices[event.voice], event, number, until, t.choke)
    if t.harshness:
        voices = [set_harshness(x, sr, t.harshness) for x in voices]

    mix = np.sum(voices, axis=0)
    peak = max(float(np.abs(x).max()) for x in [mix, *voices])
    if peak > 0:
        mix, voices = mix * (PEAK / peak), [x * (PEAK / peak) for x in voices]
    used = {e.piece for e in events}
    method = "hits" if s.cut.method == "beats" and material.tempo is None else s.cut.method
    text = (
        f"{CUTS[method]}; {ORDERS[s.order.method].lower()}"
        f"{f', change {s.order.change:.2f}' if s.order.change else ''}; "
        f"{len(events)} events from {len(used)} of {len(sounds)} pieces; "
    )
    text += f"{player.treated} events with effects" if player.treated else "no effects"
    if player.notes_moved:
        text += f", {player.notes_moved} notes moved within the key"
    if t.transpose:
        text += f", all pieces moved by {t.transpose:g} semitones"
    if t.harshness:
        text += f", harshness {t.harshness:+g}"
    return SliceVariation(
        index + 1, tempo, bars, sr, mix, voices if count > 1 else [], events, text + "."
    )


def make_slices(pieces: PieceSet, settings: SliceSettings) -> list[SliceVariation]:
    """Make all variations."""
    settings.validate()
    return [render(pieces, settings, i) for i in range(settings.variations)]


def cut_for(material: Material, settings: SliceSettings) -> PieceSet:
    """Cut the material as the settings say."""
    return cut(material, settings.cut, settings.seed)


__all__ = [
    "COMPARE", "PRESETS", "STEPS_PER_BAR", "Player", "Recipe", "SliceSettings", "SliceVariation", "cut_for",
    "key_remark", "loop_bars", "loop_tempo", "make_slices", "preset_settings", "project_tempo", "render",
]
