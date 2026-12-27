import numpy as np
import pytest

from ession import MarkovChain, Note

from conftest import SR


def test_rows_are_normalized():
    mc = MarkovChain(["A", "B"], [[1, 3], [2, 2]])
    np.testing.assert_allclose(mc.matrix, [[0.25, 0.75], [0.5, 0.5]])


def test_callers_matrix_is_not_changed():
    m = np.array([[0.0, 0.0], [2.0, 2.0]])
    MarkovChain(["A", "B"], m)
    np.testing.assert_array_equal(m, [[0.0, 0.0], [2.0, 2.0]])


def test_matrix_shape_must_match_states():
    with pytest.raises(ValueError):
        MarkovChain(["A", "B"], [[1, 0, 0], [0, 1, 0]])


def test_deterministic_cycle():
    mc = MarkovChain(["C4", "E4", "G4"], [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    assert mc.walk(7, start=0) == ["C4", "E4", "G4", "C4", "E4", "G4", "C4"]


def test_same_seed_same_walk():
    a = MarkovChain.uniform(list("ABCD"), seed=5).walk(50)
    b = MarkovChain.uniform(list("ABCD"), seed=5).walk(50)
    assert a == b


def test_walk_follows_probabilities():
    mc = MarkovChain(["X", "Y"], [[0.9, 0.1], [0.5, 0.5]], seed=0)
    walk = mc.walk(20000, start=0)
    after_x = [b for a, b in zip(walk[:-1], walk[1:]) if a == "X"]
    assert after_x.count("Y") / len(after_x) == pytest.approx(0.1, abs=0.02)


def test_from_sequence_counts_transitions():
    mc = MarkovChain.from_sequence(["A", "B"], ["A", "B", "A", "A", "B"])
    # After A: B, A, B -> 2/3 B. After B: A -> always A.
    np.testing.assert_allclose(mc.matrix, [[1 / 3, 2 / 3], [1, 0]])


def test_from_sequence_ignores_unknown_states():
    mc = MarkovChain.from_sequence(["A", "B"], ["A", "Z", "B", "A"])
    np.testing.assert_allclose(mc.matrix, [[0.5, 0.5], [1, 0]])


def test_dead_end_state_does_not_crash_the_walk():
    """Bug fix: a state that is never followed by anything used to crash walk().

    Here G4 only appears at the end of the observed melody, so its row has no
    counts. It now gets equal chances of moving to every state.
    """
    mc = MarkovChain.from_sequence(["C4", "E4", "G4"], ["C4", "E4", "G4"], seed=0)
    np.testing.assert_allclose(mc.matrix[2], [1 / 3, 1 / 3, 1 / 3])
    walk = mc.walk(30, start=0)
    assert walk[:3] == ["C4", "E4", "G4"]
    assert len(walk) == 30


def test_generate_notes_with_rest_state():
    mc = MarkovChain([None, "A4"], [[0, 1], [1, 0]])
    notes = mc.generate_notes(4, duration=0.5, amplitude=0.7, start=0)
    assert all(isinstance(n, Note) for n in notes)
    assert [n.is_rest for n in notes] == [True, False, True, False]
    assert all(n.duration == 0.5 and n.amplitude == 0.7 for n in notes)


def test_generate_audio_length_matches_tempo():
    mc = MarkovChain.uniform(["A4", "C5"], seed=1)
    a = mc.generate_audio(4, duration=1.0, tempo=120, sample_rate=SR)
    assert len(a) == 4 * (SR // 2)  # 4 beats of half a second each
    assert np.abs(a.data).max() > 0.9


def test_repr():
    assert repr(MarkovChain.uniform([1, 2, 3])) == "MarkovChain(3 states)"


@pytest.mark.parametrize("bad", [-0.5, float("nan"), float("inf")])
def test_negative_and_non_finite_weights_are_refused(bad):
    with pytest.raises(ValueError, match="zero or more"):
        MarkovChain(["A", "B"], [[1.5, bad], [1, 1]])


def test_empty_states_are_refused():
    with pytest.raises(ValueError, match="states must not be empty"):
        MarkovChain([], [])
