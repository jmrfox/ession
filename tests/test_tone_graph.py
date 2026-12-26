"""Tests for tone graphs (ession/generators/tone_graph.py)."""

from collections import Counter

import pytest

from ession import ToneGraph


def test_add_edge_and_nodes():
    g = ToneGraph([("C4", "E4"), ("E4", "G4", 2.5)])
    assert g.nodes == ["C4", "E4", "G4"]
    assert g.successors("E4") == {"G4": 2.5}
    assert g.successors("G4") == {}
    g.add_edge("C4", "E4", 3.0)  # replaces the weight
    assert g.successors("C4") == {"E4": 3.0}


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf")])
def test_weights_must_be_positive(weight):
    with pytest.raises(ValueError):
        ToneGraph().add_edge("C4", "D4", weight)


def test_from_sequence_counts_moves():
    g = ToneGraph.from_sequence(["C4", "D4", "C4", "D4", "E4"])
    assert g.successors("C4") == {"D4": 2.0}
    assert g.successors("D4") == {"C4": 1.0, "E4": 1.0}


def test_random_walk_follows_edges_and_is_repeatable():
    edges = [("C4", "E4"), ("E4", "G4"), ("G4", "C4"), ("G4", "E4")]
    walk1 = ToneGraph(edges, seed=1).random_walk(50, start="C4")
    walk2 = ToneGraph(edges, seed=1).random_walk(50, start="C4")
    assert walk1 == walk2
    assert len(walk1) == 50 and walk1[0] == "C4"
    allowed = set((a, b) for a, b in edges)
    for a, b in zip(walk1[:-1], walk1[1:]):
        assert (a, b) in allowed


def test_random_walk_chooses_in_proportion_to_weight():
    g = ToneGraph([("A", "B", 3.0), ("A", "C", 1.0), ("B", "A"), ("C", "A")], seed=0)
    walk = g.random_walk(8001, start="A")
    after_a = Counter(walk[i + 1] for i in range(0, 8000, 2))
    share_b = after_a["B"] / 4000
    assert share_b == pytest.approx(0.75, abs=0.03)


def test_random_walk_stops_at_dead_end():
    g = ToneGraph([("C4", "D4")])
    assert g.random_walk(10, start="C4") == ["C4", "D4"]


def test_shortest_and_most_likely_paths():
    # Direct route C->G is unlikely (weight 1 against 9);
    # the two-step route through E is more likely.
    g = ToneGraph([
        ("C", "G", 1.0), ("C", "E", 9.0),
        ("E", "G", 1.0),
    ])
    assert g.shortest_path("C", "G") == ["C", "G"]
    assert g.most_likely_path("C", "G") == ["C", "E", "G"]
    assert g.shortest_path("C", "C") == ["C"]
    with pytest.raises(ValueError):
        g.shortest_path("G", "C")
    with pytest.raises(ValueError):
        g.most_likely_path("G", "C")


def test_paths_allow_rest_nodes():
    g = ToneGraph([("C4", None), (None, "E4")])
    assert g.most_likely_path("C4", "E4") == ["C4", None, "E4"]
    notes = g.path_to_notes(g.shortest_path("C4", "E4"))
    assert [n.is_rest for n in notes] == [False, True, False]


def is_eulerian(path, edges):
    used = Counter(zip(path[:-1], path[1:]))
    return used == Counter((e[0], e[1]) for e in edges)


def test_eulerian_path_open():
    edges = [("A", "B"), ("B", "C"), ("C", "A"), ("A", "D")]
    path = ToneGraph(edges).eulerian_path()
    assert path[0] == "A" and path[-1] == "D"
    assert is_eulerian(path, edges)


def test_eulerian_path_closed_loop_with_start():
    edges = [("A", "B"), ("B", "A"), ("B", "C"), ("C", "B")]
    path = ToneGraph(edges).eulerian_path(start="C")
    assert path[0] == "C" and path[-1] == "C"
    assert is_eulerian(path, edges)


@pytest.mark.parametrize(
    "edges",
    [
        [("A", "B"), ("A", "C")],  # two pitches with an extra edge in
        [("A", "B"), ("B", "A"), ("C", "D"), ("D", "C")],  # two pieces
    ],
)
def test_eulerian_path_missing(edges):
    with pytest.raises(ValueError):
        ToneGraph(edges).eulerian_path()


def test_generate_audio_has_expected_length():
    g = ToneGraph([("A4", "E5"), ("E5", "A4")], seed=3)
    notes = g.generate_notes(4, duration=0.5, start="A4")
    assert [n.pitch for n in notes] == ["A4", "E5", "A4", "E5"]
    # 4 notes of 0.5 beats at 120 beats per minute is 1 second.
    audio = g.generate_audio(4, duration=0.5, tempo=120, sample_rate=8000)
    assert abs(len(audio) - 8000) <= 8
