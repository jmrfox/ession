import warnings

import numpy as np
import pytest

from ession import CellularAutomaton

from conftest import SR


def test_rule_must_be_in_range():
    for bad in (-1, 256):
        with pytest.raises(ValueError):
            CellularAutomaton(rule=bad)


def test_default_start_is_single_centre_cell():
    grid = CellularAutomaton(rule=30, width=11).run(1)
    assert grid.shape == (1, 11)
    assert grid[0].tolist() == [0] * 5 + [1] + [0] * 5


def test_rule_30_matches_known_pattern():
    # Rule 30 grown from one cell gives this well-known triangle.
    grid = CellularAutomaton(rule=30, width=11).run(4)
    expected = [
        "00000100000",
        "00001110000",
        "00011001000",
        "00110111100",
    ]
    assert ["".join(map(str, row)) for row in grid] == expected


def test_rule_90_makes_sierpinski_triangle():
    grid = CellularAutomaton(rule=90, width=9).run(4)
    expected = [
        "000010000",
        "000101000",
        "001000100",
        "010101010",
    ]
    assert ["".join(map(str, row)) for row in grid] == expected


def test_edges_wrap_around():
    # Rule 204 copies each cell unchanged; rule 170 shifts every cell one
    # place to the left, so the leftmost cell must reappear on the right.
    start = np.array([1, 0, 0, 0, 0], dtype=np.uint8)
    assert (CellularAutomaton(rule=204, width=5).run(3, start) == start).all()
    shifted = CellularAutomaton(rule=170, width=5).run(2, start)
    assert shifted[1].tolist() == [0, 0, 0, 0, 1]


def test_random_initial_uses_seed_and_density():
    a = CellularAutomaton(width=1000, seed=3).random_initial(0.2)
    b = CellularAutomaton(width=1000, seed=3).random_initial(0.2)
    assert (a == b).all()
    assert set(np.unique(a)) <= {0, 1}
    assert 0.15 < a.mean() < 0.25


def test_to_waveform_maps_cells_to_plus_and_minus_one():
    ca = CellularAutomaton(rule=30, width=16)
    grid = ca.run(5)
    a = ca.to_waveform(5, sample_rate=SR)
    assert len(a) == 5 * 16
    assert a.sample_rate == SR
    np.testing.assert_array_equal(a.data[:, 0], grid.flatten() * 2.0 - 1.0)


def test_to_spectral_is_normalized_and_repeatable():
    a = CellularAutomaton(rule=30, width=64, seed=1).to_spectral(
        20, sample_rate=SR, hop_length=16
    )
    b = CellularAutomaton(rule=30, width=64, seed=1).to_spectral(
        20, sample_rate=SR, hop_length=16
    )
    assert len(a) > 0
    assert np.max(np.abs(a.data)) == pytest.approx(1.0)
    np.testing.assert_array_equal(a.data, b.data)


def test_to_spectral_of_empty_grid_is_silent():
    ca = CellularAutomaton(rule=0, width=32, seed=1)
    a = ca.to_spectral(10, initial=np.zeros(32), sample_rate=SR, hop_length=8)
    assert not a.data.any()


@pytest.mark.parametrize("width", [64, 256, 257, 2048])
def test_to_spectral_default_is_continuous(width):
    """The default used to give isolated spikes with silence between them."""
    ca = CellularAutomaton(rule=30, width=width, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # SciPy used to warn "NOLA condition failed"
        x = ca.to_spectral(100, ca.random_initial()).data[:, 0]
    assert np.mean(np.abs(x) < 0.01) < 0.1  # it was 98% of all samples
    assert np.sqrt(np.mean(x**2)) > 0.1
    # Every stretch as long as one row sounds.
    pieces = x[: len(x) // width * width].reshape(-1, width)
    assert np.abs(pieces).max(axis=1).min() > 0.1


@pytest.mark.parametrize("width", [64, 257])
def test_to_spectral_of_a_single_row_does_not_fail(width):
    # The length is (rows - 1) * hop, plus one sample for an odd width.
    assert len(CellularAutomaton(width=width, seed=1).to_spectral(1)) == width % 2


def test_to_spectral_refuses_hops_that_leave_gaps():
    ca = CellularAutomaton(width=64, seed=1)
    assert len(ca.to_spectral(10, hop_length=32)) > 0
    for bad in (0, 33, 512):
        with pytest.raises(ValueError, match="hop_length"):
            ca.to_spectral(10, hop_length=bad)


def test_to_note_triggers_default_follows_the_starting_cell():
    """The default used to be the edge cell, silent for 129 steps."""
    triggers = CellularAutomaton(rule=30).to_note_triggers(16)
    assert "".join("x" if t else "." for t in triggers) == "xx.xxx..xx...x.x"


def test_rule_90_survives_at_the_default_width():
    """At the old default width of 256, every row from 128 on was empty."""
    assert CellularAutomaton(rule=90).run(3000).any(axis=1).all()
    old = CellularAutomaton(rule=90, width=256, seed=1)
    assert not old.run(300)[128:].any()
    assert not old.run(300, old.random_initial())[128:].any()


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: CellularAutomaton(width=0), "width"),
        (lambda: CellularAutomaton(width=8).run(0), "generations"),
        (lambda: CellularAutomaton(width=8).run(2, []), "8 values"),
        (lambda: CellularAutomaton(width=2).run(2, [0, 2]), "only 0 and 1"),
    ],
)
def test_bad_input_is_explained(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_to_note_triggers():
    ca = CellularAutomaton(rule=30, width=11)
    triggers = ca.to_note_triggers(4, cell_index=5)
    assert triggers == [True, True, False, True]
    assert all(isinstance(t, bool) for t in triggers)


def test_repr():
    assert repr(CellularAutomaton(rule=110, width=8)) == "CellularAutomaton(rule=110, width=8)"
