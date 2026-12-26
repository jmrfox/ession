"""Tone graphs: melodies as paths through a network of pitches.

A tone graph is a set of pitches (the "nodes") joined by
one-way arrows (the "edges"). An arrow from C4 to E4 means
"after C4, the melody may go to E4". Each arrow has a
weight, a positive number that says how strongly the melody
prefers that move.

A melody is a path that follows the arrows. This module
offers three ways to choose a path:

- :meth:`ToneGraph.random_walk` picks each next pitch at
  random, with chances in proportion to the arrow weights.
- :meth:`ToneGraph.shortest_path` and
  :meth:`ToneGraph.most_likely_path` find the most direct
  route from one pitch to another.
- :meth:`ToneGraph.eulerian_path` finds a route that uses
  every arrow exactly once, if one exists.

A node may be ``None`` to stand for a rest (silence).
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Hashable

import numpy as np

from ession.audio import Audio
from ession.note import Note
from ession.oscillator import Oscillator

Pitch = Hashable  # a note name, a frequency in Hz, or None


class ToneGraph:
    """A directed, weighted graph of pitches.

    "Directed" means each edge goes one way only. "Weighted"
    means each edge carries a positive number.

    Parameters
    ----------
    edges:
        Optional list of ``(from_pitch, to_pitch)`` or
        ``(from_pitch, to_pitch, weight)`` tuples. The weight
        is 1.0 when left out.
    seed:
        Random seed, so that random walks can be repeated
        exactly.
    """

    def __init__(
        self,
        edges: list[tuple] | None = None,
        seed: int | None = None,
    ) -> None:
        # self.edges[a][b] is the weight of the edge a -> b.
        self.edges: dict[Pitch, dict[Pitch, float]] = {}
        self.rng = np.random.default_rng(seed)
        for edge in edges or []:
            self.add_edge(*edge)

    # ── Building the graph ───────────────────────────────────────

    def add_node(self, pitch: Pitch) -> None:
        """Add a pitch with no edges (does nothing if present)."""
        self.edges.setdefault(pitch, {})

    def add_edge(
        self,
        a: Pitch,
        b: Pitch,
        weight: float = 1.0,
    ) -> None:
        """Add an edge from ``a`` to ``b``.

        If that edge already exists, its weight is replaced,
        not added to. The weight must be a finite number
        greater than zero.
        """
        if not (weight > 0 and math.isfinite(weight)):
            raise ValueError(
                f"Edge weight must be positive and finite, got {weight}"
            )
        self.add_node(a)
        self.add_node(b)
        self.edges[a][b] = float(weight)

    @classmethod
    def from_sequence(
        cls,
        observed: list[Pitch],
        seed: int | None = None,
    ) -> ToneGraph:
        """Build a graph from an example melody.

        Every move from one pitch to the next in ``observed``
        becomes an edge. The weight of an edge is the number
        of times that move happens in the example.
        """
        graph = cls(seed=seed)
        for p in observed:
            graph.add_node(p)
        for a, b in zip(observed[:-1], observed[1:]):
            graph.edges[a][b] = graph.edges[a].get(b, 0.0) + 1.0
        return graph

    @property
    def nodes(self) -> list[Pitch]:
        """All pitches in the graph, in the order they were added."""
        return list(self.edges)

    def successors(self, pitch: Pitch) -> dict[Pitch, float]:
        """The pitches reachable in one step, with edge weights."""
        return dict(self.edges[pitch])

    # ── Paths ────────────────────────────────────────────────────

    def random_walk(
        self,
        n_steps: int,
        start: Pitch | None = None,
    ) -> list[Pitch]:
        """Walk through the graph at random.

        At each pitch, the next pitch is chosen among the
        pitches its edges point to. An edge with twice the
        weight is twice as likely to be chosen.

        Parameters
        ----------
        n_steps:
            Number of pitches to return, counting the start.
        start:
            The first pitch. A random node if left out.
            (Because ``None`` here means "random", a walk can
            only start on a rest node by being chosen at
            random.)

        Note: if the walk reaches a pitch with no outgoing
        edges (a dead end), it stops there, so the result can
        be shorter than ``n_steps``.
        """
        if not self.edges:
            raise ValueError("The graph has no nodes")
        if start is None:
            nodes = self.nodes
            current = nodes[self.rng.integers(len(nodes))]
        else:
            self._check_node(start)
            current = start
        path: list[Pitch] = []
        for i in range(n_steps):
            path.append(current)
            if i == n_steps - 1:
                break
            options = self.edges[current]
            if not options:
                break
            targets = list(options)
            weights = np.array(list(options.values()))
            k = self.rng.choice(
                len(targets), p=weights / weights.sum()
            )
            current = targets[k]
        return path

    def shortest_path(self, start: Pitch, end: Pitch) -> list[Pitch]:
        """The path from ``start`` to ``end`` with the fewest steps.

        Weights are ignored. If several paths are equally
        short, the one found first is returned (edges are
        tried in the order they were added).

        Raises
        ------
        ValueError
            If ``end`` cannot be reached from ``start``.
        """
        self._check_node(start)
        self._check_node(end)
        previous: dict[Pitch, Pitch] = {}
        seen = {start}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            if node == end:
                return self._trace_back(previous, start, end)
            for nxt in self.edges[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    previous[nxt] = node
                    queue.append(nxt)
        raise ValueError(f"No path from {start!r} to {end!r}")

    def most_likely_path(
        self,
        start: Pitch,
        end: Pitch,
    ) -> list[Pitch]:
        """The path from ``start`` to ``end`` a random walk is most likely to take.

        From each pitch, the chance of taking an edge is its
        weight divided by the total weight of all edges
        leaving that pitch, as in :meth:`random_walk`. The
        chance of a whole path is the product of those
        chances. This method returns the path whose chance is
        highest.

        It uses Dijkstra's shortest-path algorithm with the
        cost of each edge set to ``-log(chance)``. Adding
        these costs is the same as multiplying the chances,
        and the lowest total cost is the highest chance.

        Raises
        ------
        ValueError
            If ``end`` cannot be reached from ``start``.
        """
        self._check_node(start)
        self._check_node(end)
        best = {start: 0.0}
        previous: dict[Pitch, Pitch] = {}
        done: set = set()
        # The counter breaks ties, so pitches themselves are
        # never compared (a note name and None cannot be).
        counter = 0
        heap: list[tuple[float, int, Pitch]] = [(0.0, counter, start)]
        while heap:
            cost, _, node = heapq.heappop(heap)
            if node in done:
                continue
            done.add(node)
            if node == end:
                return self._trace_back(previous, start, end)
            options = self.edges[node]
            total = sum(options.values())
            for nxt, w in options.items():
                new_cost = cost - math.log(w / total)
                if nxt not in best or new_cost < best[nxt]:
                    best[nxt] = new_cost
                    previous[nxt] = node
                    counter += 1
                    heapq.heappush(heap, (new_cost, counter, nxt))
        raise ValueError(f"No path from {start!r} to {end!r}")

    def eulerian_path(self, start: Pitch | None = None) -> list[Pitch]:
        """A path that uses every edge exactly once.

        Such a path is called an Eulerian path, after
        Leonhard Euler. It passes through every move in the
        graph once, so the melody "covers" the whole graph
        without repeating a move. Weights are ignored.

        A directed graph has an Eulerian path only when (1)
        all its edges are connected to each other, ignoring
        their direction, and (2) every pitch has as many
        edges going in as coming out, except that one pitch
        may have one more going out (the path must start
        there) and one pitch may have one more coming in (the
        path ends there).

        Parameters
        ----------
        start:
            Where to start. Only used when every pitch has
            equal numbers of edges in and out (then the path
            is a loop and may start anywhere that has an
            edge). Left out, the first such pitch is used.

        Raises
        ------
        ValueError
            If the graph has no edges, or no Eulerian path
            exists, or ``start`` cannot be used.
        """
        n_edges = sum(len(v) for v in self.edges.values())
        if n_edges == 0:
            raise ValueError("The graph has no edges")

        out_deg = {n: len(v) for n, v in self.edges.items()}
        in_deg = {n: 0 for n in self.edges}
        for targets in self.edges.values():
            for b in targets:
                in_deg[b] += 1

        starts = [n for n in self.edges if out_deg[n] - in_deg[n] == 1]
        ends = [n for n in self.edges if in_deg[n] - out_deg[n] == 1]
        unbalanced = [
            n for n in self.edges
            if abs(out_deg[n] - in_deg[n]) > 1
        ]
        if unbalanced or len(starts) > 1 or len(ends) > 1 or (
            len(starts) != len(ends)
        ):
            raise ValueError(
                "No Eulerian path: the numbers of edges in and "
                "out of the pitches do not balance"
            )

        if starts:
            first = starts[0]
            if start is not None and start != first:
                raise ValueError(
                    f"An Eulerian path here must start at {first!r}"
                )
        elif start is not None:
            self._check_node(start)
            if out_deg[start] == 0:
                raise ValueError(f"{start!r} has no outgoing edges")
            first = start
        else:
            first = next(n for n in self.edges if out_deg[n] > 0)

        # Hierholzer's algorithm: follow unused edges until
        # stuck, then back up and splice in loops found along
        # the way.
        remaining = {n: list(v) for n, v in self.edges.items()}
        for n in remaining:
            remaining[n].reverse()  # pop() then takes edges in order
        stack = [first]
        path: list[Pitch] = []
        while stack:
            node = stack[-1]
            if remaining[node]:
                stack.append(remaining[node].pop())
            else:
                path.append(stack.pop())
        path.reverse()

        # If some edges were never reached, the graph was not
        # connected.
        if len(path) != n_edges + 1:
            raise ValueError(
                "No Eulerian path: the edges are not all "
                "connected to each other"
            )
        return path

    # ── Notes and audio ──────────────────────────────────────────

    @staticmethod
    def path_to_notes(
        path: list[Pitch],
        duration: float = 1.0,
        amplitude: float = 1.0,
    ) -> list[Note]:
        """Turn a list of pitches into Notes of equal length."""
        return [
            Note(pitch=p, duration=duration, amplitude=amplitude)
            for p in path
        ]

    def generate_notes(
        self,
        n_steps: int,
        duration: float = 1.0,
        amplitude: float = 1.0,
        start: Pitch | None = None,
    ) -> list[Note]:
        """Generate a list of Notes from a random walk."""
        return self.path_to_notes(
            self.random_walk(n_steps, start), duration, amplitude
        )

    def generate_audio(
        self,
        n_steps: int,
        duration: float = 1.0,
        amplitude: float = 1.0,
        tempo: float = 120.0,
        oscillator: Oscillator | None = None,
        sample_rate: int = Audio.DEFAULT_SAMPLE_RATE,
        start: Pitch | None = None,
    ) -> Audio:
        """Render a random walk directly to Audio."""
        from ession.sequence import Sequence

        notes = self.generate_notes(n_steps, duration, amplitude, start)
        seq = Sequence(
            notes=notes,
            tempo=tempo,
            oscillator=oscillator or Oscillator(),
        )
        return seq.render(sample_rate=sample_rate)

    # ── Helpers ──────────────────────────────────────────────────

    def _check_node(self, pitch: Pitch) -> None:
        if pitch not in self.edges:
            raise ValueError(f"{pitch!r} is not in the graph")

    @staticmethod
    def _trace_back(
        previous: dict[Pitch, Pitch],
        start: Pitch,
        end: Pitch,
    ) -> list[Pitch]:
        path = [end]
        while path[-1] != start:
            path.append(previous[path[-1]])
        path.reverse()
        return path

    def __repr__(self) -> str:
        n_edges = sum(len(v) for v in self.edges.values())
        return f"ToneGraph({len(self.edges)} nodes, {n_edges} edges)"
