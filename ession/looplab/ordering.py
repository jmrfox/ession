"""Decide which piece plays when: the second of the slicer's three choices.

Two questions are answered separately:

1. **When does something play?** The rhythm. It comes from the cut
   points of a piece set, from the lengths of the chosen pieces, from an
   even grid, or from a pattern.
2. **Which piece plays?** The order.

:func:`arrange` takes the piece set that gives the rhythm and the piece
set that gives the sounds as two arguments. They are the same set now.
Keeping them apart makes room for a second recording later.

Which piece may be used is decided by the sound alone. No piece is
treated as a kick, a snare or a hi-hat.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from ession.generators.euclidean import bjorklund
from ession.generators.lsystem import LSystem
from ession.generators.markov import MarkovChain
from ession.generators.tone_graph import ToneGraph
from ession.looplab.cutting import PieceSet

STEPS_PER_BAR = 16

ORDERS = {
    "original": "Close to the original",
    "shuffle": "Shuffled",
    "similarity": "By similarity",
    "euclid": "Euclidean pattern",
    "lsystem": "L-system pattern",
    "graph": "Tone graph",
    "markov": "Markov chain learned from the recording",
}
RHYTHMS = {
    "source": "The rhythm of the recording",
    "own": "Each piece lasts as long as it is",
    "even": "Even steps",
}
RULES = ("F=F+F-F", "F=F[+F]-F", "F=F.+F-", "F=FF+[F-F].")
"""Built-in L-system rules. See :func:`_lsystem_steps`."""


@dataclass
class OrderSettings:
    """How to order the pieces. All chances run from 0 (never) to 1 (always)."""

    method: str = "original"
    change: float = 0.0
    """Chance that an event plays another piece than the method chose."""
    alike: float = 0.5
    """How similar a replacement, or the next piece by similarity, must
    be: 0 takes any piece, 1 always takes the most similar one."""
    rhythm: str = "source"
    """original, shuffle, similarity, graph, markov: see :data:`RHYTHMS`."""
    step: int = 2
    """Length of one step in sixteenth notes (even rhythm and patterns)."""
    longest: int = 16
    """Rhythm "own": longest time for one piece, in sixteenth notes."""
    palette: int = 0
    """Use only this many different pieces (0: all)."""
    phrase: int = 0
    """Make a pattern of this many bars and repeat it (0: no repeats)."""
    evolve: float = 0.0
    """Chance that an event gets another piece when the phrase repeats."""
    tightness: float = 0.0
    """How far events move to the nearest sixteenth note (0 to 1)."""
    even: float = 1.0
    """Only for loose timing or no tempo, in the recording's own rhythm.
    loose: 1 puts every tracked beat on a beat of the project, 0 keeps the
    drift. none: how far each piece moves to the nearest sixteenth note."""
    swing: float = 0.0
    """How late every second sixteenth note is, as a share of a step."""
    rests: float = 0.0
    """Chance that an event is left out."""
    thin: float = 0.0
    """Share of the hits of the finished track that is left out, the weakest
    first (:func:`thinned`)."""
    accent: float = 0.0
    """How much the loudness of events varies at random."""
    pulses: int = 5
    """euclid: events in one cycle of the first voice."""
    cycle: int = 16
    """euclid: steps in one cycle."""
    voices: int = 1
    """euclid: patterns that play at once, each with its own pieces."""
    neighbours: int = 3
    """graph: similar pieces that each piece can lead to."""
    groups: int = 6
    """markov: groups of similar pieces between which moves are learned."""
    rule: str = ""
    """lsystem: a rule such as ``F=F+F-F`` (empty: a built-in one)."""

    def validate(self) -> None:
        if self.method not in ORDERS:
            raise ValueError(f"Unknown order {self.method!r}; use one of {tuple(ORDERS)}")
        if self.rhythm not in RHYTHMS:
            raise ValueError(f"Unknown rhythm {self.rhythm!r}; use one of {tuple(RHYTHMS)}")
        for name in ("change", "alike", "evolve", "even", "tightness", "swing", "rests", "accent", "thin"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"order.{name} must be between 0 and 1")
        for name, low, high in (
            ("step", 1, 16), ("longest", 1, 256), ("palette", 0, 1000), ("phrase", 0, 64),
            ("pulses", 1, 64), ("cycle", 1, 64), ("voices", 1, 8), ("neighbours", 1, 32),
            ("groups", 1, 32),
        ):
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"order.{name} must be between {low} and {high}")
        if self.method == "euclid" and self.pulses > self.cycle:
            raise ValueError("order.pulses cannot be larger than order.cycle")
        if self.rule:
            parse_rule(self.rule)


@dataclass
class Grid:
    """The time grid of a loop. ``step`` is a sixteenth note in samples."""

    step: int
    bars: int

    @property
    def length(self) -> int:
        return self.bars * STEPS_PER_BAR * self.step


@dataclass(frozen=True)
class Event:
    """One piece played once. Times are in samples of the loop."""

    start: float
    length: float
    piece: int
    gain: float = 1.0
    voice: int = 0


def thinned(events: list[Event], strength: list[float], share: float, step: int) -> list[int]:
    """The numbers of the events that stay when ``share`` of them is left out.

    ``strength`` is the loudness of each event in decibels. The weakest go
    first. A hit between the eighth notes counts as 3 decibels weaker and one
    between the beats as 1.5, so that of equally loud hits the ones on the
    beat stay. The strongest event always stays.
    """
    def rank(i: int) -> tuple[float, int]:
        place = round(events[i].start / step) % 4
        return strength[i] - (0.0, 3.0, 1.5, 3.0)[place], -i

    order = sorted(range(len(events)), key=rank)
    return sorted(order[min(int(round(share * len(order))), max(len(order) - 1, 0)):])


def until_next(events: list[Event], length: int, apart: float) -> list[float]:
    """For every event, the time until the next one starts, in samples.

    Events that are closer than ``apart`` count as one moment. The last
    event is followed by the first one, because the loop repeats.
    """
    starts = np.sort([e.start % length for e in events])
    out = []
    for e in events:
        gaps = (starts - e.start) % length
        gaps = gaps[(gaps > apart) & (gaps < length - apart)]
        out.append(float(gaps.min()) if len(gaps) else float(length))
    return out


class Chooser:
    """Picks pieces by how similar they sound."""

    def __init__(self, pieces: PieceSet, allowed: list[int]) -> None:
        self.pieces = pieces
        self.allowed = np.array(allowed, dtype=int)
        self._near: dict[int, np.ndarray] = {}

    def ranked(self, number: int) -> np.ndarray:
        """The allowed pieces except this one, most similar first."""
        if number not in self._near:
            others = self.allowed[self.allowed != number]
            order = np.argsort(self.pieces.distances(number)[others], kind="stable")
            self._near[number] = others[order]
        return self._near[number]

    def like(
        self, number: int, alike: float, rng: np.random.Generator,
        among: set[int] | None = None,
    ) -> int:
        """Another piece. The r-th most similar has weight ``(1 - alike) ** r``."""
        u = rng.random()
        options = self.ranked(number)
        if among is not None:
            options = np.array([o for o in options if o in among], dtype=int)
        if len(options) == 0:
            return number
        weights = np.maximum(1.0 - alike, 1e-9) ** np.arange(len(options), dtype=float)
        edges = np.cumsum(weights / weights.sum())
        return int(options[min(int(np.searchsorted(edges, u)), len(options) - 1)])

    def line(self) -> list[int]:
        """The allowed pieces on a line, so that neighbours sound alike.

        The line is the direction in which the pieces differ most (their
        first principal component), from darker to brighter.
        """
        table = np.stack([self.pieces.pieces[i].features for i in self.allowed])
        table = table - table.mean(axis=0)
        if len(table) < 3 or not np.any(table):
            return self.allowed.tolist()
        axis = np.linalg.svd(table, full_matrices=False)[2][0]
        bands = len(axis) - 3
        if np.dot(axis[:bands], np.arange(bands)) < np.mean(np.arange(bands)) * axis[:bands].sum():
            axis = -axis
        return self.allowed[np.argsort(table @ axis, kind="stable")].tolist()

    def split(self, groups: int) -> list[list[int]]:
        """Groups of similar pieces (k-means). The loudest group comes first."""
        groups = min(groups, len(self.allowed))
        table = np.stack([self.pieces.pieces[i].features for i in self.allowed])
        # Start from pieces that are far apart, so that the result does not
        # depend on chance.
        centres = [int(np.argmax([self.pieces.pieces[i].level_db for i in self.allowed]))]
        while len(centres) < groups:
            gap = np.min([np.sum((table - table[c]) ** 2, axis=1) for c in centres], axis=0)
            gap[centres] = -1.0
            centres.append(int(np.argmax(gap)))
        middle = table[centres]
        for _ in range(20):
            near = np.argmin(((table[:, None] - middle[None]) ** 2).sum(axis=2), axis=1)
            middle = np.stack([
                table[near == g].mean(axis=0) if np.any(near == g) else middle[g]
                for g in range(groups)
            ])
        out = [self.allowed[near == g].tolist() for g in range(groups) if np.any(near == g)]
        return sorted(out, key=lambda g: -max(self.pieces.pieces[i].level_db for i in g))


def usable(pieces: PieceSet, excluded: frozenset[int] = frozenset()) -> list[int]:
    """Pieces that are neither silent nor excluded by the person."""
    found = [p.number for p in pieces.pieces if not p.silent and p.number not in excluded]
    if not found:
        raise ValueError("Every piece is excluded. Use at least one piece again.")
    return found


def _palette(chooser: Chooser, size: int, rng: np.random.Generator) -> list[int]:
    """A few pieces that differ from each other: each new one is the
    piece that is farthest from those already taken."""
    allowed = chooser.allowed
    if size == 0 or size >= len(allowed):
        return allowed.tolist()
    level = np.array([chooser.pieces.pieces[i].level_db for i in allowed])
    weight = 10 ** ((level - level.max()) / 20)
    taken = [int(rng.choice(allowed, p=weight / weight.sum()))]
    while len(taken) < size:
        gap = np.min([chooser.pieces.distances(t)[allowed] for t in taken], axis=0)
        gap = gap * rng.uniform(0.7, 1.0, len(gap))
        gap[np.isin(allowed, taken)] = -1.0
        taken.append(int(allowed[np.argmax(gap)]))
    return sorted(taken)


# ── When: slots ─────────────────────────────────────────────────


def time_ratio(pieces: PieceSet, grid: Grid) -> float:
    """Samples of the loop per sample of the recording, so that a beat of
    the recording lasts a beat of the loop. It is 1 for a recording without
    a tempo, which is never played faster or slower to fit a beat."""
    m = pieces.material
    return 4 * grid.step * m.tempo / (60.0 * m.sample_rate) if m.tempo else 1.0


def _snapped(
    slots: list[tuple[float, float, int]], pieces: PieceSet, step: int, length: float
) -> list[tuple[float, float, int]]:
    """The slots on the nearest sixteenth notes of the project.

    If several pieces fall on one sixteenth note, the loudest one stays.
    Each piece then has the time until the next one.
    """
    level = [p.level_db for p in pieces.pieces]
    at: dict[int, int] = {}
    last = int(length // step) - 1
    for start, _, number in slots:
        place = min(int(round(start / step)), last)
        if place not in at or level[number] > level[at[place]]:
            at[place] = number
    places = sorted(at)
    return [
        (float(a * step), float((b - a) * step), at[a])
        for a, b in zip(places, [*places[1:], last + 1])
    ]


def source_slots(
    pieces: PieceSet, grid: Grid, length: float, even: float = 1.0
) -> list[tuple[float, float, int]]:
    """The cut points of the recording as ``(start, length, piece)``.

    ``even`` matters to loose timing, where it evens out the drift, and to
    a recording without a tempo, whose pieces have no grid of their own. At
    1 they are put on the grid of the project (:func:`_snapped`).

    The recording is repeated if it is shorter than ``length``. Each
    repeat starts on a beat. The loop starts with the piece that contains
    the first beat, so that the first hit is never lost. Pieces before it
    (usually silence) are left out.
    """
    m = pieces.material
    ratio = time_ratio(pieces, grid)
    timed = [p for p in pieces.pieces if not p.extra]
    # A cut within 20 milliseconds of the beat belongs to it. Otherwise the
    # beat lies inside a piece.
    beat_one = m.first_beat + pieces.offset
    first = min((p.start for p in timed), key=lambda start: abs(start - beat_one))
    if abs(first - beat_one) > 0.02 * m.sample_rate:
        first = max((p.start for p in timed if p.start <= beat_one), default=first)
    timed = [p for p in timed if p.start >= first]
    beat = 4 * grid.step

    def place(sample: int) -> float:
        """Where a moment of the recording lies in the loop."""
        plain = (sample - first) * ratio
        if m.beats is None:
            return plain
        # The tracked beats are stretched one by one onto the project's beats.
        number, zero = m.beat_of(np.array([sample, first]) - pieces.offset)
        return plain + even * (float(number - zero) * beat - plain)

    beats = place(len(m.audio)) / beat
    period = beat * max(1, round(beats) if m.is_loop else int(np.ceil(beats - 0.02)))
    out = []
    for turn in range(int(np.ceil(length / period))):
        # If the loop ends inside the recording, a cut just before that end
        # belongs to the next beat. The loop plays its own first piece there,
        # and both together would sound like a double hit.
        inside = (turn + 1) * period > length + 1 and pieces.settings.method != "grains"
        end = length - (0.02 * m.sample_rate if inside else 1)
        for p in timed:
            start = turn * period + place(p.start)
            if start >= end:
                break
            # Until the next cut point. Grains overlap and last as long as they are.
            span = place(p.end) - place(p.start)
            out.append((start, min(span, length - start), p.number))
    if m.tempo is None and even == 1:
        return _snapped(out, pieces, grid.step, length)
    if m.tempo is None and even:
        def moved(at: float) -> float:
            return at + even * (min(round(at / grid.step) * grid.step, length) - at)

        out = [(moved(a), max(moved(a + span) - moved(a), 1.0), number) for a, span, number in out]
    return out


# ── Which: orders ───────────────────────────────────────────────


def _sequence(
    method: str, chooser: Chooser, settings: OrderSettings, rng: np.random.Generator
) -> Iterator[int]:
    """An endless series of pieces for the methods that need no pattern."""
    allowed = chooser.allowed.tolist()
    if method == "shuffle":
        while True:
            yield from (int(i) for i in rng.permutation(allowed))
    elif method == "similarity":
        current = int(rng.choice(allowed))
        left = set(allowed) - {current}
        while True:
            yield current
            if not left:  # everything has been played once
                left = set(allowed) - {current}
            current = chooser.like(current, settings.alike, rng, among=left)
            left.discard(current)
    elif method == "graph":
        graph = ToneGraph(seed=int(rng.integers(2**31)))
        for i, number in enumerate(allowed):
            graph.add_node(number)
            for rank, other in enumerate(chooser.ranked(number)[: settings.neighbours], 1):
                graph.add_edge(number, int(other), 1.0 / rank)
            follower = allowed[(i + 1) % len(allowed)]  # what came next in the recording
            if follower != number:
                graph.add_edge(number, follower, 1.0)
        start = int(rng.choice(allowed))
        while True:
            walk = graph.random_walk(256, start)
            yield from walk
            onward = graph.successors(walk[-1])
            start = next(iter(onward), walk[-1])
    elif method == "markov":
        groups = chooser.split(settings.groups)
        group_of = {i: g for g, members in enumerate(groups) for i in members}
        observed = [group_of[i] for i in allowed]
        # The end of the recording leads to its start, so no group is a dead end.
        chain = MarkovChain.from_sequence(
            list(range(len(groups))), [*observed, observed[0]], seed=int(rng.integers(2**31))
        )
        start = int(rng.choice(observed))
        while True:
            walk = chain.walk(257, start)
            for group in walk[:-1]:
                yield int(rng.choice(groups[group]))
            start = walk[-1]
    else:  # original
        while True:
            yield from (p.number for p in chooser.pieces.pieces if not p.extra)


def parse_rule(text: str) -> dict[str, str]:
    """Read rules such as ``F=F+F-F; X=F.X``."""
    rules = {}
    for part in text.replace(",", ";").split(";"):
        left, equals, right = (t.strip().upper() for t in part.partition("="))
        if not equals or len(left) != 1 or not set(right) <= set("FX+-.[]") or left not in "FX":
            raise ValueError(
                f"{part.strip()!r} is not a rule. Write for example F=F+F-F, with F (play), "
                ". (rest), + and - (next or previous piece), [ and ] (remember, return) and X."
            )
        rules[left] = right
    if "F" not in "".join(rules.values()):
        raise ValueError("The rule never plays anything. It needs an F on the right side.")
    return rules


def _lsystem_steps(rule: str, count: int) -> list[int | None]:
    """The first ``count`` steps of an L-system: a position on the line of
    similar pieces, or None for a rest."""
    rules = parse_rule(rule)
    axiom = "F" if "F" in rules else "X"
    system, text = LSystem(axiom, rules), axiom
    for rounds in range(1, 12):
        try:
            text = system.expand(rounds, max_length=200_000)
        except ValueError:  # grew too long: the last text is long enough
            break
        if text.count("F") + text.count(".") >= count:
            break
    steps: list[int | None] = []
    position, saved = 0, []
    for c in text:
        if c == "F":
            steps.append(position)
        elif c == ".":
            steps.append(None)
        elif c in "+-":
            position += 1 if c == "+" else -1
        elif c == "[":
            saved.append(position)
        elif c == "]" and saved:
            position = saved.pop()
    if not any(s is not None for s in steps):
        raise ValueError("The rule never plays anything.")
    return [steps[i % len(steps)] for i in range(count)]


def _phrase_events(
    rhythm: PieceSet, chooser: Chooser, s: OrderSettings, grid: Grid, length: int,
    rng: np.random.Generator, index: int,
) -> list[Event]:
    step = s.step * grid.step
    count = int(np.ceil(length / step))

    def even(k: int) -> tuple[float, float]:
        return k * step, min(step, length - k * step)

    if s.method == "euclid":
        events = []
        groups = chooser.split(s.voices)
        for voice, group in enumerate(groups):
            pulses, turn = s.pulses, 0
            if voice or index:
                turn = int(rng.integers(s.cycle))
            if voice:
                pulses = int(rng.integers(max(1, s.pulses // 2), min(s.cycle, s.pulses + 3) + 1))
            pattern = np.roll(bjorklund(pulses, s.cycle), turn)
            main = int(rng.choice(group))
            hits = [k for k in range(count) if pattern[k % s.cycle]]
            for k, after in zip(hits, [*hits[1:], count]):
                start = k * step
                events.append(Event(start, min(after * step, length) - start, main, voice=voice))
        return events
    if s.method == "lsystem":
        rule = s.rule or RULES[int(rng.integers(len(RULES)))]
        line = chooser.line()
        home = int(rng.integers(len(line)))
        steps = _lsystem_steps(rule, count)
        return [
            Event(*even(k), line[(home + p) % len(line)])
            for k, p in enumerate(steps) if p is not None
        ]

    sequence = _sequence(s.method, chooser, s, rng)
    if s.rhythm == "even":
        return [Event(*even(k), next(sequence)) for k in range(count)]
    if s.rhythm == "own":
        events, at, ratio = [], 0, time_ratio(chooser.pieces, grid)
        while at < length:
            piece = next(sequence)
            size = round(chooser.pieces.pieces[piece].length * ratio / grid.step)
            size = min(max(1, size), s.longest) * grid.step
            events.append(Event(at, min(size, length - at), piece))
            at += size
        return events
    slots = source_slots(rhythm, grid, length, s.even)
    if s.method == "original" and rhythm is chooser.pieces:
        return [Event(*slot) for slot in slots]
    silent = {p.number for p in rhythm.pieces if p.silent}
    return [Event(a, n, next(sequence)) for a, n, number in slots if number not in silent]


def arrange(
    rhythm: PieceSet, sounds: PieceSet, settings: OrderSettings, grid: Grid,
    excluded: frozenset[int] = frozenset(), seed: int = 0, index: int = 0,
) -> list[Event]:
    """Fill a loop with events. ``index`` numbers the variation, from 0.

    ``rhythm`` gives the cut points for the rhythm of the recording, and
    ``sounds`` gives the pieces. ``excluded`` belongs to ``sounds``. An
    excluded piece is replaced by the most similar piece that is allowed.
    """
    settings.validate()
    s = settings
    streams = np.random.SeedSequence([seed, index]).spawn(5)
    order_rng, change_rng, evolve_rng, rest_rng, accent_rng = map(np.random.default_rng, streams)
    chooser = Chooser(sounds, usable(sounds, excluded))
    chooser = Chooser(sounds, _palette(chooser, s.palette, order_rng))
    allowed = set(chooser.allowed.tolist())
    bars = min(s.phrase or grid.bars, grid.bars)
    length = bars * STEPS_PER_BAR * grid.step
    phrase = _phrase_events(rhythm, chooser, s, grid, length, order_rng, index)

    def exchanged(event: Event, chance: float, rng: np.random.Generator) -> Event:
        # Both numbers are always drawn, so a higher chance only adds changes.
        u, own = rng.random(), np.random.default_rng(int(rng.integers(2**63)))
        if u >= chance or sounds.pieces[event.piece].silent:
            return event
        return replace(event, piece=chooser.like(event.piece, s.alike, own))

    def permitted(event: Event) -> Event:
        piece = sounds.pieces[event.piece]
        if piece.number in allowed or piece.silent and piece.number not in excluded:
            return event
        return replace(event, piece=int(chooser.ranked(event.piece)[0]))

    phrase = [exchanged(permitted(e), s.change, change_rng) for e in phrase]
    events = []
    for turn in range(int(np.ceil(grid.bars / bars))):
        offset = turn * length
        for e in phrase:
            if offset + e.start >= grid.length:
                continue
            e = replace(e, start=offset + e.start, length=min(e.length, grid.length - offset - e.start))
            events.append(exchanged(e, s.evolve, evolve_rng) if turn else e)

    def moved(time: float) -> float:
        nearest = round(time / grid.step)
        time += s.tightness * (nearest * grid.step - time)
        return time + s.swing * grid.step * (nearest % 2)

    out = []
    for e in events:
        skip, quieter = rest_rng.random() < s.rests, accent_rng.random()
        start = moved(e.start)
        # The next event moves too, so the time until it changes. Two events
        # that are pulled to the same moment keep their lengths.
        length = moved(e.start + e.length) - start
        if length < 0.1 * grid.step:
            length = e.length
        if not skip:
            out.append(replace(e, start=start, length=length, gain=1.0 - s.accent * quieter))
    return out
