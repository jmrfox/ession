"""The kinds of sounds that a kit contains.

A **recipe** is a complete description of one sound: which recordings, which
settings and which random numbers. It holds only text and numbers, so it is
saved in the list beside the project, and the same recipe always gives the
same sound.

Each kind of sound has two functions. ``plan`` draws a recipe, with the help
of a :class:`Planner` that knows the measurements of the recordings. ``make``
turns a recipe into sound with a :class:`~ession.kit.bench.Bench`. To add
another kind, write these two functions, register them with
:func:`sound`, and give it a line in :data:`MIX`. Nothing else has to change.

The starting values follow what a listener rated highly in earlier trials:
a clear pulse, few layers, low sounds made from recordings that are not
basses, imprints, and patterns rebuilt from one other recording. They are
drawn from ranges, so they do not limit the result to those examples.

A person can mark recordings as **structural**. Their hits keep their order
and their relative times in every sound (:meth:`Planner.kept`), and they
lead most of the others. A structural recording never follows another one
and never gives single pieces to another one, because its pieces would
then be heard in a new order.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import NamedTuple

import numpy as np

from ession.audio import Audio
from ession.generators.euclidean import bjorklund
from ession.instrument import Instrument, Rhythm, Tone, judge
from ession.kit.bench import Bench
from ession.kit.halfway import plan as plan_changes
from ession.kit.listen import Heard

GROUPS = {
    "drums": ("Drums", 9, "drum loops"),
    "percussion": ("Perc", 5, "percussion"),
    "bass": ("Bass", 7, "bass lines"),
    "imprints": ("Imprint", 11, "one recording shaped by another"),
    "pairs": ("Pair", 10, "two tracks that act on each other"),
    "textures": ("Texture", 4, "textures and drones that move with a rhythm"),
    "hits": ("Hit", 6, "single hits"),
    "changes": ("Change", 8, "fills, transitions and loops that break up and return"),
    "instruments": ("Instrument", 8, "recordings that ring, played with calculated tones"),
}
"""For each group: the word in the track names, its usual share, and what it is."""


class Part(NamedTuple):
    """The place of one kind of sound in a kit."""

    group: str
    share: float
    """How often it is planned, compared with the others of its group."""
    role: str
    """Which recordings fit it (:data:`ession.kit.listen.ROLES`). In a sound
    from two recordings this is the second one. The first gives the rhythm."""


STRUCTURE_SHARE = 0.7
"""How often a structural recording gives the rhythm, if there is one."""

MIX = {
    "drums-kept": Part("drums", 0, "rhythm"),  # planned twice for each structural recording
    "drums": Part("drums", 2, "rhythm"),
    "drums-rebuilt": Part("drums", 1.4, "strike"),
    "drums-heavy": Part("drums", 1.1, "rhythm"),
    "percussion": Part("percussion", 2, "strike"),
    "percussion-follows": Part("percussion", 1.2, "strike"),
    "bass": Part("bass", 1.6, "bass"),
    "bass-follows": Part("bass", 1, "bass"),
    "imprint-tone": Part("imprints", 1.9, "sustained"),
    "imprint-bands": Part("imprints", 1.7, "sustained"),
    "imprint-hits": Part("imprints", 0.8, "ringing"),
    "imprint-moments": Part("imprints", 0.7, "variety"),
    "imprint-shared": Part("imprints", 0.7, "sustained"),
    "pair-ducked": Part("pairs", 1, "bass"),
    "pair-low": Part("pairs", 1.7, "body"),
    "pair-opened": Part("pairs", 1.7, "body"),
    "pair-rhythm": Part("pairs", 0.9, "strike"),
    "pair-exchange": Part("pairs", 0.5, "strike"),
    "texture": Part("textures", 1, "sustained"),
    "hit": Part("hits", 1, "strike"),
    "break-up": Part("changes", 1.5, "rhythm"),
    "morph": Part("changes", 1, "sustained"),
    "fill": Part("changes", 1, "strike"),
    "swell": Part("changes", 0.8, "sustained"),
    "instrument-drums": Part("instruments", 1, "ring-drums"),
    "instrument-bass": Part("instruments", 1, "ring-bass"),
    "instrument-chords": Part("instruments", 1, "ring-chords"),
    "instrument-driven": Part("instruments", 1, "ring-driven"),
}
"""What a kit consists of. Together with :data:`GROUPS`, this is the only
place that decides how often each kind of sound occurs and which recordings
are paired."""


SINGLE = {name for name, part in MIX.items() if part.group in ("drums", "percussion", "bass", "hits", "changes")} - {
    "drums-rebuilt", "percussion-follows", "bass-follows", "morph"}
"""The kinds that are made from one recording. All others need a second one."""

ORDERED = {"drums-kept", "drums", "drums-heavy", "percussion", "bass", "break-up"}
"""The kinds that can be made from one structural recording."""

MOVING = {"stutter", "reverse", "stretch", "echo", "pitch"}
"""Effects that move or repeat hits, or change them one by one. Structural recordings never get them."""


@dataclass
class Recipe:
    """Everything that is needed to make one sound again."""

    maker: str
    group: str
    title: str
    sources: list[str]
    bars: int
    seed: int
    values: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


class SoundKind(NamedTuple):
    group: str
    plan: Callable[[Planner], Recipe]
    make: Callable[[Bench, Recipe], dict[str, np.ndarray]]
    """Returns one or more tracks. The names of several tracks tell them apart."""


SOUNDS: dict[str, SoundKind] = {}


def sound(name: str, make: Callable) -> Callable:
    """Register a kind of sound of :data:`MIX`. It decorates the function that plans it."""
    def register(plan: Callable[[Planner], Recipe]):
        SOUNDS[name] = SoundKind(MIX[name].group, plan, make)
        return plan
    return register


def unchanged(passage: float, tape: bool = False) -> dict:
    """The settings that keep all hits of a structural recording (:meth:`ession.kit.bench.Bench.kept`)."""
    return {"structure.passage": passage, "structure.tape": tape, "cut.method": "hits",
            "cut.sensitivity": 0.7, "order.method": "original", "treat.fit": "whole" if tape else "stretch"}


class Planner:
    """Draws recordings and settings for new recipes."""

    def __init__(self, heard: list[Heard], bars: int, wild: float, seed: int, stream: int = 0,
                 tempo: float = 120.0) -> None:
        self.heard = {h.name: h for h in heard}
        self.roles = {h.name: h.roles() for h in heard}
        self.bars, self.wild, self.seed, self.tempo = bars, wild, seed, tempo
        self.stream, self.rng = stream, np.random.default_rng([seed, stream])
        self.uses: Counter = Counter()
        self.structure = [h.name for h in heard if h.structure]
        self.others = [h.name for h in heard if not h.structure]
        self.wanted: str | None = None
        """A recording that the next recipe must use, if it can."""
        tonal = max(heard, key=lambda h: (self.roles[h.name]["bass"], h.name))
        self.root = round(tonal.pitch) % 12 if tonal.pitch is not None else 9
        """The note to which bass sounds are tuned, so that they fit together."""

    # Drawing

    def pick(self, role: str, but: tuple[str, ...] = ()) -> str:
        """A recording for a role. Better ones and rarely used ones are likelier.

        Structural recordings only give the rhythm, and share that role
        equally. Without any other recording they are used for all roles.
        """
        names = [n for n in self.others if n not in but] or self.others or self.structure
        if self.wanted in self.structure:
            names = self.structure if role == "rhythm" else names
        elif role == "rhythm" and self.structure and self.wanted is None and self.chance(STRUCTURE_SHARE):
            names = self.structure
        if self.wanted in names:
            name, self.wanted = self.wanted, None
        else:
            weight = np.array([(1.0 if n in self.structure else self.roles[n][role] ** 2) / (1 + self.uses[n])
                               for n in names])
            name = names[int(self.rng.choice(len(names), p=weight / weight.sum()))]
        self.uses[name] += 1
        return name

    def cast(self, maker: str, but: tuple[str, ...] = ()) -> str:
        """The recording that a kind of sound is made from, by its role in :data:`MIX`."""
        return self.pick(MIX[maker].role, but)

    def leader(self) -> str:
        """A recording that gives the rhythm. A wanted one that is not structural is kept for another role."""
        if self.wanted in self.structure:
            return self.pick("rhythm")
        wanted, self.wanted = self.wanted, None
        name = self.pick("rhythm")
        self.wanted = wanted
        return name

    def possible(self, maker: str, name: str | None = None) -> bool:
        """Whether this kind of sound can be made at all, and from the recording ``name``."""
        if MIX[maker].share == 0 or not self.others and maker not in ORDERED:
            return False
        if MIX[maker].group == "instruments":
            return possible_instrument(self, maker, name)
        return name not in self.structure or not self.others or maker not in SINGLE or MIX[maker].role == "rhythm"

    def chance(self, share: float) -> bool:
        return bool(self.rng.random() < share)

    def one(self, options):
        return options[int(self.rng.integers(len(options)))]

    def between(self, low: float, high: float) -> float:
        return round(float(self.rng.uniform(low, high)), 3)

    def recipe(self, maker: str, title: str, sources: list[str], bars: int | None = None, **values) -> Recipe:
        return Recipe(maker, SOUNDS[maker].group, title, sources, bars or self.bars,
                      int(self.rng.integers(1, 1_000_000)), values)

    # Settings for one recording

    def effects(self, *names: str, chance: float = 1.0, to: str = "") -> dict:
        """Up to two of the named effects. More wildness makes them likelier and stronger.

        ``to`` is the recording that gets them. A structural one gets none that move its hits.
        """
        names = tuple(n for n in names if to not in self.structure or n not in MOVING)
        out = {}
        for name in self.rng.permutation(names)[:2]:
            if self.chance(chance * (0.25 + 0.65 * self.wild)):
                out[f"chance.{name}"] = self.between(0.15, 0.3 + 0.7 * self.wild)
        return out

    def harsh(self, chance: float = 0.5) -> dict:
        """Harshness for some tracks: mostly up to 0.5, rarely 0.7."""
        if not self.chance(chance):
            return {}
        return {"treat.harshness": 0.7 if self.chance(0.1) else self.between(0.1, 0.3 + 0.2 * self.wild)}

    def kept(self) -> dict:
        """A structural recording: all hits in their order and at their times.

        Only its sound changes, and some of the weakest hits may be left out.
        """
        out = {**unchanged(self.between(0, 0.999), self.chance(0.4)),
               "treat.choke": self.one([0, 0, self.between(0.3, 1)])}
        if self.chance(0.5):
            out["order.thin"] = self.between(0.1, 0.35)
        return out | self.harsh() | self.effects("filter", "crush", "ring", "distortion", chance=0.7)

    def phrase(self) -> dict:
        """A short pattern that repeats and changes a little."""
        return {"order.phrase": self.one([1, 2, 2]), "order.evolve": self.between(0.08, 0.15 + 0.35 * self.wild)}

    def struck(self, name: str) -> dict:
        """How to cut a recording into pieces that sound like percussion."""
        h = self.heard[name]
        if h.kind == "loop" or h.hits >= 8 and self.roles[name]["strike"] >= 0.4:
            return {"cut.method": "hits", "cut.sensitivity": self.one([0.4, 0.5, 0.7]), "treat.fit": "cut"}
        if h.seconds <= 8:
            return {"cut.method": "energy", "cut.count": self.one([4, 6, 8]),
                    "cut.whole": h.kind == "hit", "treat.fit": "cut"}
        return {"cut.method": "grains", "cut.grain_ms": self.one([90.0, 140.0, 220.0]),
                "cut.grain_count": 48, "cut.grain_softness": 0.15, "treat.fit": "cut"}

    def pattern(self, voices: tuple[int, ...] = (1, 2, 3), name: str = "") -> dict:
        """An even spread of hits over a bar (a Euclidean pattern).

        A deep single hit, such as a kick drum, mostly plays on every beat.
        """
        if name and self.heard[name].kind == "hit" and self.heard[name].low > 0.5:
            return {"order.method": "euclid", "order.cycle": 16, "order.step": 1, "order.voices": self.one(voices),
                    "order.pulses": self.one([4, 4, 4, 4, 8, 3, 5]), "order.accent": self.between(0, 0.3)}
        cycle, step = self.one([(16, 1), (16, 1), (8, 2), (12, 1)])
        return {"order.method": "euclid", "order.cycle": cycle, "order.step": step,
                "order.pulses": int(self.rng.integers(3, 8 if cycle > 8 else 6)),
                "order.voices": self.one(voices), "order.accent": self.between(0, 0.4)}

    def drums(self, name: str) -> tuple[dict, str]:
        """Settings that turn a recording into a drum loop, and a word for them."""
        if name in self.structure:
            return self.kept(), "same rhythm"
        own, word = self._rearranged(name)
        if self.heard[name].density > 6 and self.chance(0.6):
            own["order.thin"] = self.between(0.1, 0.35)
        if self.chance(0.3):
            own["treat.choke"] = self.between(0.3, 0.8)
        return own | self.harsh(), word

    def _rearranged(self, name: str) -> tuple[dict, str]:
        if self.heard[name].kind != "loop":
            return {**self.struck(name), **self.pattern((2, 3, 3), name), **self.phrase(),
                    "order.change": self.between(0, 0.25)}, "pattern"
        style = self.one(["swap", "swap", "hits", "hits", "learned", "pattern"])
        change = self.between(0.25, 0.45 + 0.45 * self.wild)
        out = {
            "swap": {"cut.method": "beats", "cut.division": self.one([1, 2, 2, 4]), "treat.fit": "cut",
                     "order.method": "original", "order.change": change, "order.alike": self.between(0.2, 0.7),
                     **self.phrase()},
            "hits": {"cut.method": "hits", "order.method": "shuffle", "order.rhythm": "source",
                     "treat.fit": self.one(["whole", "cut"]), "order.palette": self.one([0, 4, 6, 8]),
                     **self.phrase()},
            "learned": {"cut.method": "hits", "order.method": "markov", "treat.fit": "cut",
                        "order.rhythm": self.one(["source", "even"]), "order.step": 2, **self.phrase()},
            "pattern": {"cut.method": "hits", "treat.fit": "cut", **self.pattern((2, 3)), **self.phrase()},
        }[style]
        return out, style

    def low(self, name: str) -> dict:
        """The change of pitch that turns a recording into a bass."""
        pitch = self.heard[name].pitch
        if pitch is None:
            move = self.one([-12, -12, -19, -24])
        else:  # the root note, or the fifth above it, between 41 and 98 hertz
            note = (self.root + self.one([0, 0, 0, 7])) % 12
            target = min((n for n in range(28, 44) if n % 12 == note), key=lambda n: abs(n - pitch + 12))
            move = float(np.clip(target - pitch, -48, 24))
        far = abs(move) > 19 or self.chance(0.4)
        return {"treat.transpose": round(move, 2), "treat.pitch_method": "tape" if far else "keep"}

    def loud_place(self, name: str) -> float:
        return float(self.one(self.heard[name].loud))

    def label(self, name: str) -> str:
        return self.heard[name].label


def _alone(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    return {"": bench.track(r.sources[0], r.values["own"], r.bars, r.seed)}


def _together(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    """Recordings that act on each other. ``heard`` says which tracks are used."""
    tracks = bench.interact(r.sources, r.values["own"], r.values["between"], r.bars, r.seed)
    names = r.values["heard"]
    return {(text if len(names) > 1 else ""): tracks[int(i)] for i, text in names.items()}


# ── Drums and percussion ────────────────────────────────────────


def close(p: Planner, name: str) -> list[Recipe]:
    """Two loops that are close to a structural recording. The first one only gets the tempo of the project."""
    plain = unchanged(0.0)
    changed = {**unchanged(p.between(0, 0.999)), "treat.harshness": p.between(0.2, 0.45),
               "order.thin": p.between(0.1, 0.25)}
    return [p.recipe("drums-kept", f"{p.label(name)}{word}", [name], own=own, first=first)
            for word, own, first in ((", as it is", plain, True), (", harsher", changed, False))]


@sound("drums-kept", _alone)
def _kept(p: Planner) -> Recipe:
    return close(p, p.cast("drums-kept"))[0]


@sound("drums", _alone)
def _drums(p: Planner) -> Recipe:
    name = p.cast("drums")
    values, word = p.drums(name)
    values |= p.effects("stutter", "reverse", "distortion", "crush", "pitch", to=name)
    return p.recipe("drums", f"{p.label(name)}, {word}", [name], own=values)


@sound("drums-rebuilt", _together)
def _rebuilt(p: Planner) -> Recipe:
    leader = p.leader()
    other = p.cast("drums-rebuilt", but=(leader,))
    values, _ = p.drums(leader)
    cut = {k: v for k, v in p.struck(other).items() if k.startswith("cut.")}
    return p.recipe(
        "drums-rebuilt", f"{p.label(leader)} from {p.label(other)}", [leader, other],
        own=[values, {**cut, **p.effects("distortion", "crush", chance=0.6)}],
        between={"match.on": True, "match.share": p.between(0.55, 0.8), "match.follow": 1.0,
                 "match.relative": p.one([0, 0.5, 1]), "match.limit": p.one([0, 0, 2])},
        heard={"0": "rebuilt"},
    )


def _make_heavy(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    return {"": bench.track(r.sources[0], r.values["own"], r.bars, r.seed, r.values["slow"])}


@sound("drums-heavy", _make_heavy)
def _heavy(p: Planner) -> Recipe:
    """Half speed, and lower like a slowed tape."""
    name = p.cast("drums-heavy")
    values, _ = p.drums(name)
    values |= {"treat.harshness": 0.7 if p.chance(0.2) else p.between(0.2, 0.5)}
    if name in p.structure:
        tape = p.chance(0.6)  # half speed is then an octave lower
        values |= unchanged(values["structure.passage"], tape)
        if not tape:
            values |= {"treat.transpose": p.one([-7, -5, -3])}
    else:
        values |= {"treat.transpose": p.one([-12, -7, -5, -3]), "treat.pitch_method": "tape"}
    return p.recipe("drums-heavy", f"{p.label(name)}, half speed", [name], own=values, slow=2)


@sound("percussion", _alone)
def _percussion(p: Planner) -> Recipe:
    name = p.cast("percussion")
    if name in p.structure:  # only if there is no other recording
        values = {**p.kept(), "treat.transpose": p.one([5, 7, 12]), "order.thin": p.between(0.2, 0.4),
                  "treat.choke": p.between(0.5, 1)}
        return p.recipe("percussion", f"{p.label(name)}, same rhythm", [name], own=values)
    values = {**p.struck(name), **p.pattern((1, 2, 2), name), **p.phrase(), "order.change": p.between(0, 0.3),
              "order.alike": 0.6, **p.harsh(0.3), "treat.choke": p.one([0, 0, p.between(0.4, 1)]),
              **p.effects("pitch", "reverse", "ring", "distortion", "echo", "pan")}
    if p.chance(0.3 + 0.3 * p.wild):
        values["treat.transpose"] = p.one([-12, -7, -5, 5, 7, 12])
    return p.recipe("percussion", f"{p.label(name)}", [name], own=values)


@sound("percussion-follows", _together)
def _follows(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.cast("percussion-follows", but=(leader,))
    return p.recipe(
        "percussion-follows", f"{p.label(name)} on {p.label(leader)}", [leader, name],
        own=[p.drums(leader)[0],
             {**p.struck(name), "order.palette": p.one([2, 3, 4]), "order.method": "shuffle",
              **p.effects("pitch", "distortion", "ring", "echo")}],
        between={"rhythm.on": True, "rhythm.share": p.between(0.25, 0.75), "rhythm.follow": p.between(0.4, 0.9),
                 "rhythm.pick": "loudest" if leader in p.structure else p.one(["loudest", "loudest", "random"])},
        heard={"1": name},
    )


# ── Bass ────────────────────────────────────────────────────────


def _bass_values(p: Planner, name: str) -> dict:
    h = p.heard[name]
    if h.seconds <= 8:
        cut = {"cut.method": "energy", "cut.count": p.one([2, 3, 4]), "cut.whole": True}
    elif h.hits >= 8:
        cut = {"cut.method": "notes", "cut.shortest": 120.0}
    else:
        cut = {"cut.method": "equal", "cut.count": 24}
    return {**cut, **p.low(name), "treat.fit": "cut", "treat.even_loudness": p.between(0.4, 1),
            "order.palette": p.one([1, 2, 3, 4]), **p.harsh(0.7)}


def _on_strong_hits(p: Planner, leader: str) -> dict:
    """A low sound under a structural recording plays at the times of its strong hits."""
    if leader not in p.structure:
        return {}
    return {"rhythm.on": True, "rhythm.share": p.between(0.2, 0.5), "rhythm.follow": p.between(0.2, 0.6)}


@sound("bass", _alone)
def _bass(p: Planner) -> Recipe:
    name = p.cast("bass")
    if name in p.structure:  # only if there is no other recording
        values = {**p.kept(), "treat.transpose": p.one([-12, -19, -24]), "order.thin": p.between(0.2, 0.4)}
        return p.recipe("bass", f"{p.label(name)}, same rhythm", [name], own=values)
    order = p.one([
        {**p.pattern((1,)), "order.pulses": p.one([3, 4, 5, 7])},
        {"order.method": "markov", "order.rhythm": "even", "order.step": p.one([2, 2, 4]), "order.rests": 0.2},
        {"order.method": "shuffle", "order.rhythm": "even", "order.step": 2, "order.rests": 0.35},
    ])
    if order["order.method"] == "euclid" and order["order.pulses"] > order["order.cycle"]:
        order["order.pulses"] = 5
    values = {**_bass_values(p, name), **order, **p.phrase(), "order.accent": p.between(0, 0.3)}
    return p.recipe("bass", f"{p.label(name)}", [name], own=values)


@sound("bass-follows", _together)
def _bass_follows(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.cast("bass-follows", but=(leader,))
    return p.recipe(
        "bass-follows", f"{p.label(name)} on {p.label(leader)}", [leader, name],
        own=[p.drums(leader)[0], {**_bass_values(p, name), "order.method": "shuffle"}],
        between={"rhythm.on": True, "rhythm.share": p.between(0.2, 0.5), "rhythm.follow": p.between(0.2, 0.6)},
        heard={"1": name},
    )


# ── Imprints ────────────────────────────────────────────────────


def _imprint_values(p: Planner, method: str, name: str) -> dict:
    out = {"imprint.on": True, "imprint.method": method, "imprint.sound": "passage",
           "imprint.fill": p.between(0.1, 0.5)}
    h = p.heard[name]
    if method not in ("hits", "moments"):
        # A loud place, as a share of the possible starts.
        length = p.one([0.0, 3.0, 1.5]) if h.seconds > 2 else 0.0
        out |= {"imprint.length": length, "imprint.find": p.chance(0.4),
                "imprint.position": round(min(p.loud_place(name) / max(h.seconds, 0.1), 1.0), 3)}
    out |= {
        "tone": {"imprint.detail": p.one([30, 50, 80]), "imprint.evened": p.between(0.7, 1)},
        "bands": {"imprint.bands": p.one([20, 40, 60]), "imprint.shift": p.one([0, 1, 2, 3]),
                  "imprint.evened": p.between(0.6, 1), "imprint.smoothing": p.one([2.0, 4.0, 12.0])},
        "hits": {"imprint.decay": p.between(0.3, 1.6), "imprint.evened": p.between(0.7, 0.9)},
        "moments": {"imprint.length": min(12.0, round(h.seconds, 2)), "imprint.evened": p.between(0.05, 0.25),
                    "imprint.find": True},
        "shared": {"imprint.balance": p.between(0.4, 0.65), "imprint.evened": p.between(0, 0.3)},
    }[method]
    return out


def _imprint(method: str, word: str) -> None:
    @sound(f"imprint-{method}", _together)
    def plan(p: Planner) -> Recipe:
        leader = p.leader()
        name = p.cast(f"imprint-{method}", but=(leader,))
        own = {k: v for k, v in p.struck(name).items() if k.startswith("cut.")} if method == "hits" else {}
        return p.recipe(
            f"imprint-{method}", f"{p.label(name)} {word} {p.label(leader)}", [leader, name],
            own=[{**p.drums(leader)[0], **p.effects("stutter", "reverse", chance=0.6, to=leader)},
                 {**own, **p.harsh()}],  # that of the leader acts before the imprint, this one after it
            between=_imprint_values(p, method, name), heard={"1": name},
        )


_imprint("tone", "speaks")
_imprint("bands", "played by")
_imprint("hits", "rung by")
_imprint("moments", "rebuilds")
_imprint("shared", "shares")


# ── Pairs ───────────────────────────────────────────────────────


@sound("pair-ducked", _together)
def _ducked(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.cast("pair-ducked", but=(leader,))
    return p.recipe(
        "pair-ducked", f"{p.label(leader)} + {p.label(name)}", [leader, name],
        own=[p.drums(leader)[0], {**_bass_values(p, name), "order.method": "euclid", "order.cycle": 16, "order.step": 1,
                                  "order.pulses": p.one([3, 4, 4, 6, 7])}],
        between={"control.on": True, "control.depth": p.between(12, 24), "control.range": 12.0,
                 "control.release": p.between(60, 160), **_on_strong_hits(p, leader)},
        heard={"0": p.label(leader), "1": p.label(name)},
    )


def _deeper(p: Planner, name: str) -> int:
    """One octave down, or two if the recording is bright."""
    return p.one([-12, -24]) if p.heard[name].brightness > 250 else -12


@sound("pair-low", _together)
def _pair_low(p: Planner) -> Recipe:
    """A recording that is not a bass plays low notes under a rhythm, which pushes it down."""
    leader = p.leader()
    name = p.cast("pair-low", but=(leader,))
    order = p.one([
        {"order.method": "markov", "order.rhythm": "even", "order.step": p.one([2, 4]), **p.phrase()},
        {"order.method": "euclid", "order.cycle": 16, "order.step": 1, "order.pulses": p.one([3, 4, 6, 7, 8])},
    ])
    own = {**_bass_values(p, name), **order, "treat.transpose": _deeper(p, name),
           "treat.pitch_method": p.one(["keep", "tape"])}
    return p.recipe(
        "pair-low", f"{p.label(leader)} + low {p.label(name)}", [leader, name], own=[p.drums(leader)[0], own],
        between={"control.on": True, "control.depth": p.between(10, 18), "control.range": 12.0,
                 "control.release": p.between(60, 160), **_on_strong_hits(p, leader)},
        heard={"0": p.label(leader), "1": f"low {p.label(name)}"},
    )


def _make_opened(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    v = r.values
    first, second = v["heard"]
    leader = bench.track(r.sources[0], v["own"], r.bars, r.seed)
    low = bench.passage(r.sources[1], v["start"], r.bars, v["semitones"])
    closed = 1 - bench.loudness(leader, v["release"])
    return {first: leader, second: low * 10 ** (-v["depth"] * closed / 20)[:, None]}


@sound("pair-opened", _make_opened)
def _pair_opened(p: Planner) -> Recipe:
    """A rhythm opens a sustained sound that was moved down by an octave or two."""
    leader = p.leader()
    name = p.cast("pair-opened", but=(leader,))
    return p.recipe(
        "pair-opened", f"{p.label(leader)} opens low {p.label(name)}", [leader, name], own=p.drums(leader)[0],
        start=p.loud_place(name), semitones=_deeper(p, name), depth=p.between(20, 36),
        release=p.between(100, 220), heard=[p.label(leader), f"low {p.label(name)}"],
    )


@sound("pair-rhythm", _together)
def _pair_rhythm(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.cast("pair-rhythm", but=(leader,))
    return p.recipe(
        "pair-rhythm", f"{p.label(leader)} + {p.label(name)}", [leader, name],
        own=[p.drums(leader)[0], {**p.struck(name), "order.palette": p.one([3, 5]), "order.method": "shuffle",
                                  **p.effects("distortion", "pitch", "reverse")}],
        between={"rhythm.on": True, "rhythm.share": p.between(0.4, 0.75), "rhythm.follow": 0.7},
        heard={"0": p.label(leader), "1": p.label(name)},
    )


@sound("pair-exchange", _together)
def _exchange(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.cast("pair-exchange", but=(leader,))
    return p.recipe(
        "pair-exchange", f"{p.label(leader)} x {p.label(name)}", [leader, name],
        own=[p.drums(leader)[0], {**p.struck(name), **p.pattern((1, 2), name)}],
        between={"match.on": True, "match.direction": "ab" if leader in p.structure else "ab,ba", "match.share": p.between(0.4, 0.7),
                 "match.follow": 1.0, "control.on": True, "control.depth": 9.0},
        heard={"0": p.label(leader), "1": p.label(name)},
    )


# ── Textures ────────────────────────────────────────────────────


def _make_texture(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    v = r.values
    sound_ = bench.passage(r.sources[1], v["start"], r.bars, v["semitones"])
    amount = bench.loudness(bench.track(r.sources[0], v["own"], r.bars, r.seed), v["release"])
    away = amount if v["mode"] == "duck" else 1 - amount
    return {"": sound_ * 10 ** (-v["depth"] * away / 20)[:, None]}


@sound("texture", _make_texture)
def _texture(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.cast("texture", but=(leader,))
    mode = p.one(["duck", "open", "open"])
    word = {"duck": "ducked by", "open": "opened by"}[mode]
    return p.recipe(
        "texture", f"{p.label(name)} {word} {p.label(leader)}", [leader, name],
        own=p.drums(leader)[0], start=p.loud_place(name), mode=mode,
        semitones=p.one([0, 0, -5, -7, -12, 7]), depth=p.between(14, 24 + 12 * p.wild),
        release=p.between(80, 300),
    )


# ── Single hits ─────────────────────────────────────────────────


def _make_hit(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    return {"": bench.hit(r.sources[0], r.values["own"], r.values["choice"], r.seed)}


@sound("hit", _make_hit)
def _hit(p: Planner) -> Recipe:
    name = p.cast("hit")
    values = {**p.struck(name), "treat.fit": "whole"}
    single = p.heard[name].hits <= 3 and p.heard[name].seconds <= 8
    # A recording of one hit must be changed, or the result would be the recording.
    if single or p.chance(0.4 + 0.4 * p.wild):
        for effect in p.rng.permutation(["distortion", "ring", "reverb", "crush", "stretch"])[:2]:
            values[f"chance.{effect}"] = 1.0
        values |= {"treat.transpose": p.one([-24, -12, -7, -5, 5]), "treat.pitch_method": "tape"}
    return p.recipe("hit", f"{p.label(name)}", [name], 1, own=values, choice=p.between(0, 0.999))


# ── Changes ─────────────────────────────────────────────────────


def _make_breaking(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    return {"": bench.breaking(r.sources[0], r.values["own"], r.bars, r.seed)}


@sound("break-up", _make_breaking)
def _break_up(p: Planner) -> Recipe:
    name = p.cast("break-up")
    own, _ = p.drums(name)
    strong = 0.5 + 0.5 * p.wild
    bars = max(8, p.bars) if p.chance(0.6) else 16
    if name in p.structure:  # its sound breaks up, and its rhythm stays
        own = {k: v for k, v in own.items() if not k.startswith("chance.")} | {"treat.same": False}
        own |= {f"chance.{effect}": strong * p.between(0.6, 1)
                for effect in p.rng.permutation(["crush", "distortion", "ring", "filter"])[:2]}
        return p.recipe("break-up", f"{p.label(name)} dissolves, returns", [name], bars, own=own)
    own |= {"order.phrase": p.one([1, 2]), "order.change": strong, "order.evolve": strong, "order.alike": 0.2,
            "treat.same": False, "chance.stutter": 0.5 * strong, "chance.reverse": 0.5 * strong,
            f"chance.{p.one(['pitch', 'crush', 'distortion', 'ring'])}": 0.6 * strong}
    return p.recipe("break-up", f"{p.label(name)} breaks, returns", [name], bars, own=own)


def _make_morph(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    own, new = bench.interact(r.sources, r.values["own"], r.values["between"], r.bars, r.seed)
    turn = bench.swing(r.bars)[:, None] * np.pi / 2
    return {"": own * np.cos(turn) + new * np.sin(turn)}


@sound("morph", _make_morph)
def _morph(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.cast("morph", but=(leader,))
    method = p.one(["tone", "tone", "bands", "bands", "shared"])
    return p.recipe(
        "morph", f"{p.label(leader)} into {p.label(name)}", [leader, name], max(8, p.bars),
        own=[{**p.drums(leader)[0], **({} if leader in p.structure else {"order.phrase": 2})}, {}],
        between={**_imprint_values(p, method, name), "imprint.keep": True},
    )


def _make_roll(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    return {"": bench.roll(r.sources[0], r.values["own"], r.values["steps"], r.seed, r.values["choices"])}


ROLLS = (
    [4, 4, 2, 2, 1, 1, 1, 1],
    [2, 2, 2, 2, 1, 1, 1, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    [3, 3, 2, 3, 3, 2],
    [4, 4, 4, 4, 2, 2, 2, 2, 1, 1, 1, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
)
"""Distances between the hits of a fill, in sixteenth notes. Each adds up to whole bars."""


@sound("fill", _make_roll)
def _fill(p: Planner) -> Recipe:
    name = p.cast("fill")
    steps = [float(s) for s in p.one(ROLLS)]
    return p.recipe(
        "fill", f"{p.label(name)} fill", [name], round(sum(steps) / 16), steps=steps, choices=p.one([1, 2, 3]),
        own={**p.struck(name), **p.effects("pitch", "distortion", "crush", "reverse")},
    )


def _make_swell(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    v = r.values
    return {"": bench.swell(r.sources[0], v["start"], r.bars, v["backwards"], v["pattern"])}


@sound("swell", _make_swell)
def _swell(p: Planner) -> Recipe:
    name = p.cast("swell")
    return p.recipe(
        "swell", f"{p.label(name)} rises", [name], p.one([2, 4]), start=p.loud_place(name),
        backwards=p.chance(0.6), pattern=[int(x) for x in bjorklund(p.one([5, 7, 8, 11]), 16)],
    )


# ── Instruments ─────────────────────────────────────────────────
#
# The tones of these sounds are calculated from tones that were measured in a
# recording (:mod:`ession.instrument`). They are a group of their own, so that a
# person can always tell them from sounds that are recorded.


def _leads(p: Planner, maker: str, name: str) -> bool:
    """Whether a recording has enough clear hits for this way of playing. Chords and driving need none."""
    if maker in ("instrument-chords", "instrument-driven"):
        return True
    # The search for hits also hears half a second on both sides of the loop, and needs 4 hits.
    # The kit can play the recording more slowly than it was, at 0.7 times its speed or more.
    bars = p.bars // 2 if p.bars >= 4 else p.bars  # the second half repeats the first one
    return p.heard[name].clear_hits * (bars * 240 / p.tempo + 1) >= 6


def possible_instrument(p: Planner, maker: str, name: str | None) -> bool:
    if not any(p.roles[n][MIX[maker].role] > 0 for n in p.others):
        return False
    if name in p.structure:
        return _leads(p, maker, name)
    return name is None or p.roles[name][MIX[maker].role] > 0


def _spread(p: Planner, names: list[str], role: str, purpose: str) -> str:
    """A recording for a role. One that this group used less often for the same purpose is much likelier."""
    if p.wanted in names:
        name, p.wanted = p.wanted, None
    else:
        weight = np.array([(1.0 if n in p.structure else p.roles[n][role] ** 2) / (1 + p.uses[purpose, n]) ** 2
                           for n in names])
        name = names[int(p.rng.choice(len(names), p=weight / weight.sum()))]
    p.uses[purpose, name] += 1
    p.uses[name] += 1
    return name


def _instrument(p: Planner, maker: str, word: str, tone: dict, other: float, **values) -> Recipe:
    """Draw the recording that is played and the one that leads.

    A structural recording leads in :data:`STRUCTURE_SHARE` of the cases, if
    one has clear hits. Of the rest, or if none is marked, ``other`` is the share
    in which another recording leads. Without a leader, a pattern gives the times.
    """
    role = MIX[maker].role
    marked = [n for n in p.structure if _leads(p, maker, n)]
    must_lead = p.wanted in marked
    name = _spread(p, [n for n in p.others if p.roles[n][role] > 0], role, "played")
    free = [n for n in p.others if n != name and _leads(p, maker, n)]
    leader = None
    if marked and (must_lead or p.chance(STRUCTURE_SHARE)):
        leader = _spread(p, marked, "rhythm", "leads")
    elif free and p.chance(other):
        leader = _spread(p, free, "rhythm", "leads")
    elif maker == "instrument-driven":  # it cannot do without
        leader = _spread(p, marked or [name], "rhythm", "leads")
    values |= {"tone": {k: p.between(*v) for k, v in tone.items()}}
    title = f"{p.label(name)}, {word}"
    if not leader:
        return p.recipe(maker, title, [name], **values)
    values.pop("pattern", None)
    title += f" {p.label(leader)}" if maker == "instrument-driven" else f" on {p.label(leader)}"
    return p.recipe(maker, title, [leader, name], own=p.drums(leader)[0], **values)


def _played(bench: Bench, r: Recipe) -> tuple[Instrument, Tone, Audio | None]:
    name = r.sources[-1]

    def measured():
        audio = bench.material(name).audio
        return Instrument.from_recording(audio, bench.rate, judge(audio))

    leader = None
    if len(r.sources) > 1:
        leader = Audio(bench.track(r.sources[0], r.values["own"], r.bars, r.seed), bench.rate, 32)
    return bench.keep(("instrument", name), measured), Tone(**r.values["tone"]), leader


def _make_line(way: str) -> Callable:
    """Drums or a bass line: single notes at the hits of a leader, or of a pattern."""
    def make(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
        instrument, tone, leader = _played(bench, r)
        rhythm = Rhythm.from_loop(leader) if leader else Rhythm.from_pattern(
            bench.step, r.bars, bench.rate, r.seed, **r.values["pattern"])
        return {"": getattr(instrument, way)(rhythm.thinned(r.values["share"]), tone, r.seed).data}
    return make


@sound("instrument-drums", _make_line("drums"))
def _instrument_drums(p: Planner) -> Recipe:
    return _instrument(
        p, "instrument-drums", "drums", other=0.5, share=p.between(0.6, 1),
        tone={"brightness": (0.6, 0.85), "roughness": (0.4, 0.8), "attack": (0.3, 0.8), "decay": (0.15, 0.6)},
        pattern={"style": p.one(["breakbeat", "techno"]), "density": p.between(0.3, 0.7)})


@sound("instrument-bass", _make_line("bass"))
def _instrument_bass(p: Planner) -> Recipe:
    return _instrument(
        p, "instrument-bass", "bass line", other=0.5, share=p.between(0.3, 0.8),
        tone={"brightness": (0.5, 0.75), "roughness": (0.6, 0.95), "attack": (0.3, 0.7), "decay": (0.4, 1.2)},
        pattern={"style": "euclid", "pulses": p.one([3, 5, 7, 9])})


def _make_chords(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    instrument, tone, leader = _played(bench, r)
    return {"": instrument.chords(r.bars * bench.bar, tone, r.seed, r.values["changes"], leader).data}


@sound("instrument-chords", _make_chords)
def _instrument_chords(p: Planner) -> Recipe:
    changes = p.one([1, 2, 4])
    return _instrument(
        p, "instrument-chords", "drone" if changes == 1 else "chords", other=0.3, changes=changes,
        tone={"brightness": (0.45, 0.75), "roughness": (0.25, 0.6), "attack": (0, 0.6), "decay": (3, 9)})


def _make_driven(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    instrument, tone, leader = _played(bench, r)
    return {"": instrument.driven(leader, tone, r.seed, r.values["follow"]).data}


@sound("instrument-driven", _make_driven)
def _instrument_driven(p: Planner) -> Recipe:
    return _instrument(
        p, "instrument-driven", "struck by", other=1.0, follow=p.between(0.4, 0.8),
        tone={"brightness": (0.6, 0.85), "roughness": (0.4, 0.8), "attack": (0.2, 0.7), "decay": (0.2, 1.2)})


# ── A whole plan ────────────────────────────────────────────────


def shares(count: int, groups: tuple[str, ...]) -> dict[str, int]:
    """How many sounds each group gets, in proportion to its usual share."""
    total = sum(GROUPS[g][1] for g in groups)
    exact = {g: count * GROUPS[g][1] / total for g in groups}
    out = {g: int(x) for g, x in exact.items()}
    for g in sorted(groups, key=lambda g: out[g] - exact[g])[: count - sum(out.values())]:
        out[g] += 1
    return out


def draw_plan(planner: Planner, wanted: dict[str, int], needed: list[str], extra: float = 1.5,
              each: int = 2) -> list[Recipe]:
    """More recipes than needed, for every group.

    Afterwards, recordings in ``needed`` that occur in fewer than ``each`` recipes get
    more, so that each one can be used even if some of its sounds are dropped. Every
    loop of four or more bars gets a change halfway (:mod:`ession.kit.halfway`).
    """
    out = []
    if planner.stream == 0 and wanted.get("drums"):
        out += [recipe for name in planner.structure for recipe in close(planner, name)]
    for group, count in wanted.items():
        if not count:
            continue
        names = [n for n, kind in SOUNDS.items() if kind.group == group and planner.possible(n)]
        weight = np.array([MIX[n].share for n in names])
        # Every kind of sound gets its share, so that no draw leaves one out.
        number = int(np.ceil(count * extra)) + 1
        places = (np.arange(number) + planner.rng.random()) / number
        kinds = np.searchsorted(np.cumsum(weight / weight.sum()), places)
        out += [SOUNDS[names[min(k, len(names) - 1)]].plan(planner) for k in kinds]
    groups = [g for g, count in wanted.items() if count]
    for name in needed:
        for _ in range(each - sum(name in r.sources for r in out)):
            names = [n for n, kind in SOUNDS.items() if kind.group in groups and planner.possible(n, name)]
            if not names:
                break
            planner.wanted = name
            out.append(SOUNDS[planner.one(names)].plan(planner))
            planner.wanted = None
    loops = [r for r in out if r.group not in ("hits", "changes") and r.bars >= 4]
    ordered = [bool(set(r.sources) & set(planner.structure)) for r in loops]
    for recipe, change in zip(loops, plan_changes(ordered, [planner.seed, planner.stream, 7])):
        recipe.values["halfway"] = change
    return out
