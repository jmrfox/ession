"""The kinds of sounds that a kit contains.

A **recipe** is a complete description of one sound: which recordings, which
settings and which random numbers. It holds only text and numbers, so it is
saved in the list beside the project, and the same recipe always gives the
same sound.

Each kind of sound has two functions. ``plan`` draws a recipe, with the help
of a :class:`Planner` that knows the measurements of the recordings. ``make``
turns a recipe into sound with a :class:`~ession.kit.bench.Bench`. To add
another kind, write these two functions and register them with
:func:`sound`. Nothing else has to change.

The starting values follow what a listener rated highly in earlier trials:
a clear pulse, few layers, tones as low bass, imprints, and patterns rebuilt
from another recording. They are drawn from ranges, so they do not limit the
result to those examples.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import NamedTuple

import numpy as np

from ession.generators.euclidean import bjorklund
from ession.kit.bench import Bench
from ession.kit.listen import Heard

GROUPS = {
    "drums": ("Drums", 9, "drum loops"),
    "percussion": ("Perc", 7, "percussion"),
    "bass": ("Bass", 8, "bass lines"),
    "imprints": ("Imprint", 10, "one recording shaped by another"),
    "pairs": ("Pair", 5, "two tracks that act on each other"),
    "textures": ("Texture", 5, "textures and drones that move with a rhythm"),
    "hits": ("Hit", 7, "single hits"),
    "changes": ("Change", 9, "fills, transitions and loops that break up and return"),
}
"""For each group: the word in the track names, its usual share, and what it is."""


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
    weight: float
    """How often it is planned, compared with the others of its group."""
    plan: Callable[[Planner], Recipe]
    make: Callable[[Bench, Recipe], dict[str, np.ndarray]]
    """Returns one or more tracks. The names of several tracks tell them apart."""


SOUNDS: dict[str, SoundKind] = {}


def sound(name: str, group: str, weight: float, make: Callable) -> Callable:
    """Register a kind of sound. It decorates the function that plans it."""
    def register(plan: Callable[[Planner], Recipe]):
        SOUNDS[name] = SoundKind(group, weight, plan, make)
        return plan
    return register


class Planner:
    """Draws recordings and settings for new recipes."""

    def __init__(self, heard: list[Heard], bars: int, wild: float, seed: int, stream: int = 0) -> None:
        self.heard = {h.name: h for h in heard}
        self.roles = {h.name: h.roles() for h in heard}
        self.bars, self.wild, self.seed = bars, wild, seed
        self.rng = np.random.default_rng([seed, stream])
        self.uses: Counter = Counter()
        self.wanted: str | None = None
        """A recording that the next recipe must use, if it can."""
        tonal = max(heard, key=lambda h: (self.roles[h.name]["bass"], h.name))
        self.root = round(tonal.pitch) % 12 if tonal.pitch is not None else 9
        """The note to which bass sounds are tuned, so that they fit together."""

    # Drawing

    def pick(self, role: str, but: tuple[str, ...] = ()) -> str:
        """A recording for a role. Better ones and rarely used ones are likelier."""
        names = [n for n in self.heard if n not in but] or list(self.heard)
        if self.wanted in names:
            name, self.wanted = self.wanted, None
        else:
            weight = np.array([self.roles[n][role] ** 2 / (1 + self.uses[n]) for n in names])
            name = names[int(self.rng.choice(len(names), p=weight / weight.sum()))]
        self.uses[name] += 1
        return name

    def leader(self) -> str:
        """A recording that gives the rhythm. ``wanted`` is kept for another role."""
        wanted, self.wanted = self.wanted, None
        name = self.pick("rhythm")
        self.wanted = wanted
        return name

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

    def effects(self, *names: str, chance: float = 1.0) -> dict:
        """Up to two of the named effects. More wildness makes them likelier and stronger."""
        out = {}
        for name in self.rng.permutation(names)[:2]:
            if self.chance(chance * (0.25 + 0.65 * self.wild)):
                out[f"chance.{name}"] = self.between(0.15, 0.3 + 0.7 * self.wild)
        return out

    def phrase(self) -> dict:
        """A short pattern that repeats and changes a little."""
        return {"order.phrase": self.one([1, 1, 2]), "order.evolve": self.between(0, 0.1 + 0.4 * self.wild)}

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

    def pattern(self, voices: tuple[int, ...] = (1, 2, 3)) -> dict:
        """An even spread of hits over a bar (a Euclidean pattern)."""
        cycle, step = self.one([(16, 1), (16, 1), (8, 2), (12, 1)])
        return {"order.method": "euclid", "order.cycle": cycle, "order.step": step,
                "order.pulses": int(self.rng.integers(3, 8 if cycle > 8 else 6)),
                "order.voices": self.one(voices), "order.accent": self.between(0, 0.4)}

    def drums(self, name: str) -> tuple[dict, str]:
        """Settings that turn a recording into a drum loop, and a word for them."""
        if self.heard[name].kind != "loop":
            return {**self.struck(name), **self.pattern((2, 3, 3)), **self.phrase(),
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


@sound("drums", "drums", 2, _alone)
def _drums(p: Planner) -> Recipe:
    name = p.pick("rhythm")
    values, word = p.drums(name)
    values |= p.effects("stutter", "reverse", "distortion", "crush", "pitch")
    return p.recipe("drums", f"{p.label(name)}, {word}", [name], own=values)


@sound("drums-rebuilt", "drums", 1.4, _together)
def _rebuilt(p: Planner) -> Recipe:
    leader = p.leader()
    other = p.pick("strike", but=(leader,))
    values, _ = p.drums(leader)
    cut = {k: v for k, v in p.struck(other).items() if k.startswith("cut.")}
    return p.recipe(
        "drums-rebuilt", f"{p.label(leader)} from {p.label(other)}", [leader, other],
        own=[values, {**cut, **p.effects("distortion", "crush", chance=0.6)}],
        between={"match.on": True, "match.share": p.between(0.6, 1), "match.follow": 1.0,
                 "match.relative": p.one([0, 0.5, 1]), "match.limit": p.one([0, 0, 2])},
        heard={"0": "rebuilt"},
    )


@sound("percussion", "percussion", 2, _alone)
def _percussion(p: Planner) -> Recipe:
    name = p.pick("strike")
    values = {**p.struck(name), **p.pattern((1, 2, 2)), **p.phrase(), "order.change": p.between(0, 0.3),
              "order.alike": 0.6, **p.effects("pitch", "reverse", "ring", "distortion", "echo", "pan")}
    if p.chance(0.3 + 0.3 * p.wild):
        values["treat.transpose"] = p.one([-12, -7, -5, 5, 7, 12])
    return p.recipe("percussion", f"{p.label(name)}", [name], own=values)


@sound("percussion-follows", "percussion", 1.2, _together)
def _follows(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.pick("strike", but=(leader,))
    return p.recipe(
        "percussion-follows", f"{p.label(name)} on {p.label(leader)}", [leader, name],
        own=[p.drums(leader)[0],
             {**p.struck(name), "order.palette": p.one([2, 3, 4]), "order.method": "shuffle",
              **p.effects("pitch", "distortion", "ring", "echo")}],
        between={"rhythm.on": True, "rhythm.share": p.between(0.25, 0.75), "rhythm.follow": p.between(0.4, 0.9),
                 "rhythm.pick": p.one(["loudest", "loudest", "random"])},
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
            "order.palette": p.one([1, 2, 3, 4]), "chance.distortion": p.between(0.3, 0.6 + 0.4 * p.wild),
            "amount.distortion": p.between(12, 20 + 14 * p.wild)}


@sound("bass", "bass", 1.6, _alone)
def _bass(p: Planner) -> Recipe:
    name = p.pick("bass")
    order = p.one([
        {**p.pattern((1,)), "order.pulses": p.one([3, 4, 5, 7])},
        {"order.method": "markov", "order.rhythm": "even", "order.step": p.one([2, 2, 4]), "order.rests": 0.2},
        {"order.method": "shuffle", "order.rhythm": "even", "order.step": 2, "order.rests": 0.35},
    ])
    if order["order.method"] == "euclid" and order["order.pulses"] > order["order.cycle"]:
        order["order.pulses"] = 5
    values = {**_bass_values(p, name), **order, **p.phrase(), "order.accent": p.between(0, 0.3)}
    return p.recipe("bass", f"{p.label(name)}", [name], own=values)


@sound("bass-follows", "bass", 1, _together)
def _bass_follows(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.pick("bass", but=(leader,))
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
        "hits": {"imprint.decay": p.between(0.3, 1.6), "imprint.evened": p.between(0.6, 1)},
        "moments": {"imprint.length": min(12.0, round(h.seconds, 2)), "imprint.evened": p.between(0.2, 0.8),
                    "imprint.find": True},
        "shared": {"imprint.balance": p.between(0.4, 0.65), "imprint.evened": p.between(0, 0.5)},
    }[method]
    return out


def _imprint(method: str, role: str, weight: float, word: str) -> None:
    @sound(f"imprint-{method}", "imprints", weight, _together)
    def plan(p: Planner) -> Recipe:
        leader = p.leader()
        name = p.pick(role, but=(leader,))
        own = {k: v for k, v in p.struck(name).items() if k.startswith("cut.")} if method == "hits" else {}
        return p.recipe(
            f"imprint-{method}", f"{p.label(name)} {word} {p.label(leader)}", [leader, name],
            own=[{**p.drums(leader)[0], **p.effects("stutter", "reverse", chance=0.6)}, own],
            between=_imprint_values(p, method, name), heard={"1": name},
        )


_imprint("tone", "sustained", 1.4, "speaks")
_imprint("bands", "sustained", 1, "played by")
_imprint("hits", "strike", 1.2, "rung by")
_imprint("moments", "variety", 1, "rebuilds")
_imprint("shared", "sustained", 0.8, "shares")


# ── Pairs ───────────────────────────────────────────────────────


@sound("pair-ducked", "pairs", 1.2, _together)
def _ducked(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.pick("bass", but=(leader,))
    return p.recipe(
        "pair-ducked", f"{p.label(leader)} + {p.label(name)}", [leader, name],
        own=[p.drums(leader)[0], {**_bass_values(p, name), **p.pattern((1,)), "order.pulses": 5}],
        between={"control.on": True, "control.depth": p.between(12, 24), "control.range": 12.0,
                 "control.release": p.between(60, 160)},
        heard={"0": p.label(leader), "1": p.label(name)},
    )


@sound("pair-rhythm", "pairs", 1.2, _together)
def _pair_rhythm(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.pick("strike", but=(leader,))
    return p.recipe(
        "pair-rhythm", f"{p.label(leader)} + {p.label(name)}", [leader, name],
        own=[p.drums(leader)[0], {**p.struck(name), "order.palette": p.one([3, 5]), "order.method": "shuffle",
                                  **p.effects("distortion", "pitch", "reverse")}],
        between={"rhythm.on": True, "rhythm.share": p.between(0.4, 0.75), "rhythm.follow": 0.7},
        heard={"0": p.label(leader), "1": p.label(name)},
    )


@sound("pair-exchange", "pairs", 0.8, _together)
def _exchange(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.pick("strike", but=(leader,))
    return p.recipe(
        "pair-exchange", f"{p.label(leader)} x {p.label(name)}", [leader, name],
        own=[p.drums(leader)[0], {**p.struck(name), **p.pattern((1, 2))}],
        between={"match.on": True, "match.direction": "ab,ba", "match.share": p.between(0.4, 0.7),
                 "match.follow": 1.0, "control.on": True, "control.depth": 9.0},
        heard={"0": p.label(leader), "1": p.label(name)},
    )


# ── Textures ────────────────────────────────────────────────────


def _make_texture(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    v = r.values
    sound_ = bench.passage(r.sources[1], v["start"], r.bars, v["semitones"])
    amount = bench.loudness(bench.track(r.sources[0], v["own"], r.bars, r.seed), v["release"])
    away = amount if v["mode"] == "duck" else 1 - amount
    depth = v["depth"] * (bench.swing(r.bars) if v["grows"] else 1.0)
    return {"": sound_ * 10 ** (-depth * away / 20)[:, None]}


@sound("texture", "textures", 1, _make_texture)
def _texture(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.pick("sustained", but=(leader,))
    mode, grows = p.one(["duck", "open", "open"]), p.chance(0.5)
    word = {"duck": "ducked by", "open": "opened by"}[mode]
    return p.recipe(
        "texture", f"{p.label(name)} {word} {p.label(leader)}", [leader, name], p.bars * (2 if grows else 1),
        own=p.drums(leader)[0], start=p.loud_place(name), mode=mode, grows=grows,
        semitones=p.one([0, 0, -5, -7, -12, 7]), depth=p.between(14, 24 + 12 * p.wild),
        release=p.between(80, 300),
    )


# ── Single hits ─────────────────────────────────────────────────


def _make_hit(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    return {"": bench.hit(r.sources[0], r.values["own"], r.values["choice"], r.seed)}


@sound("hit", "hits", 1, _make_hit)
def _hit(p: Planner) -> Recipe:
    name = p.pick("strike")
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


@sound("break-up", "changes", 1.5, _make_breaking)
def _break_up(p: Planner) -> Recipe:
    name = p.pick("rhythm")
    own, _ = p.drums(name)
    strong = 0.5 + 0.5 * p.wild
    own |= {"order.phrase": p.one([1, 2]), "order.change": strong, "order.evolve": strong, "order.alike": 0.2,
            "treat.same": False, "chance.stutter": 0.5 * strong, "chance.reverse": 0.5 * strong,
            f"chance.{p.one(['pitch', 'crush', 'distortion', 'ring'])}": 0.6 * strong}
    bars = max(8, p.bars) if p.chance(0.6) else 16
    return p.recipe("break-up", f"{p.label(name)} breaks, returns", [name], bars, own=own)


def _make_morph(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    own, new = bench.interact(r.sources, r.values["own"], r.values["between"], r.bars, r.seed)
    turn = bench.swing(r.bars)[:, None] * np.pi / 2
    return {"": own * np.cos(turn) + new * np.sin(turn)}


@sound("morph", "changes", 1, _make_morph)
def _morph(p: Planner) -> Recipe:
    leader = p.leader()
    name = p.pick("sustained", but=(leader,))
    method = p.one(["tone", "bands", "hits", "shared"])
    return p.recipe(
        "morph", f"{p.label(leader)} into {p.label(name)}", [leader, name], max(8, p.bars),
        own=[{**p.drums(leader)[0], "order.phrase": 2}, {}],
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


@sound("fill", "changes", 1, _make_roll)
def _fill(p: Planner) -> Recipe:
    name = p.pick("strike")
    steps = [float(s) for s in p.one(ROLLS)]
    return p.recipe(
        "fill", f"{p.label(name)} fill", [name], round(sum(steps) / 16), steps=steps, choices=p.one([1, 2, 3]),
        own={**p.struck(name), **p.effects("pitch", "distortion", "crush", "reverse")},
    )


def _make_swell(bench: Bench, r: Recipe) -> dict[str, np.ndarray]:
    v = r.values
    return {"": bench.swell(r.sources[0], v["start"], r.bars, v["backwards"], v["pattern"])}


@sound("swell", "changes", 0.8, _make_swell)
def _swell(p: Planner) -> Recipe:
    name = p.pick("sustained")
    return p.recipe(
        "swell", f"{p.label(name)} rises", [name], p.one([2, 4]), start=p.loud_place(name),
        backwards=p.chance(0.6), pattern=[int(x) for x in bjorklund(p.one([5, 7, 8, 11]), 16)],
    )


# ── A whole plan ────────────────────────────────────────────────


def shares(count: int, groups: tuple[str, ...]) -> dict[str, int]:
    """How many sounds each group gets, in proportion to its usual share."""
    total = sum(GROUPS[g][1] for g in groups)
    exact = {g: count * GROUPS[g][1] / total for g in groups}
    out = {g: int(x) for g, x in exact.items()}
    for g in sorted(groups, key=lambda g: out[g] - exact[g])[: count - sum(out.values())]:
        out[g] += 1
    return out


def draw_plan(planner: Planner, wanted: dict[str, int], needed: list[str], extra: float = 1.7,
              each: int = 2) -> list[Recipe]:
    """More recipes than needed, for every group.

    Afterwards, recordings in ``needed`` that occur in fewer than ``each`` recipes get
    more, so that each one can be used even if some of its sounds are dropped.
    """
    out = []
    for group, count in wanted.items():
        if not count:
            continue
        names = [n for n, kind in SOUNDS.items() if kind.group == group]
        weight = np.array([SOUNDS[n].weight for n in names])
        # Every kind of sound gets its share, so that no draw leaves one out.
        number = int(np.ceil(count * extra)) + 1
        places = (np.arange(number) + planner.rng.random()) / number
        kinds = np.searchsorted(np.cumsum(weight / weight.sum()), places)
        out += [SOUNDS[names[min(k, len(names) - 1)]].plan(planner) for k in kinds]
    groups = [g for g, count in wanted.items() if count]
    for name in needed:
        for _ in range(each - sum(name in r.sources for r in out)):
            names = [n for n, kind in SOUNDS.items() if kind.group in groups]
            planner.wanted = name
            out.append(SOUNDS[planner.one(names)].plan(planner))
            planner.wanted = None
    return out
