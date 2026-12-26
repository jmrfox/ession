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


def test_to_spectral_default_settings_warn():
    """Known limitation, kept on purpose so it is noticed.

    With the default width (256) and hop length (512), each frame is only
    256 samples long but frames start 512 samples apart, so SciPy warns that
    the spectrogram cannot be turned back into sound exactly. This test
    records that behaviour; see the pull request for details.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CellularAutomaton(seed=1).to_spectral(10, sample_rate=SR)
    assert any("NOLA" in str(w.message) for w in caught)


def test_to_note_triggers():
    ca = CellularAutomaton(rule=30, width=11)
    triggers = ca.to_note_triggers(4, cell_index=5)
    assert triggers == [True, True, False, True]
    assert all(isinstance(t, bool) for t in triggers)


def test_repr():
    assert repr(CellularAutomaton(rule=110, width=8)) == "CellularAutomaton(rule=110, width=8)"
