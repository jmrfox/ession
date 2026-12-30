"""Tests of the calm and the intense version of a loop."""

import numpy as np
import pytest
from test_halfway import BAR, LENGTH, RATE, STEP, beat

from ession.kit import versions
from ession.kit.choose import PEAK, measure
from ession.kit.halfway import _Half as Loop
from ession.kit.recipes import Recipe

FEATURES = np.zeros(1)


def recipe(maker="drums", source="a.wav", group="drums", bars=2):
    return Recipe(maker, group, "x", [source], bars, 1)


def energies(sound):
    """The energy in each sixteenth note, without the few milliseconds at its end where the next hit begins."""
    return np.array([np.sum(sound[k * STEP : (k + 1) * STEP - 500] ** 2) for k in range(len(sound) // STEP)])


@pytest.fixture(scope="module", params=[False, True], ids=["free", "structural"])
def made(request):
    normal = 0.6 * beat()
    return normal, versions.find(normal, recipe(), RATE, BAR, request.param, False, FEATURES, []), request.param


def test_calm_has_fewer_hits_and_intense_has_more(made):
    normal, found, strict = made
    before = versions.describe(Loop(normal, RATE, BAR))
    calm, intense = (found[name][2] for name in versions.NAMES)
    assert calm["hits_per_bar"] < before["hits_per_bar"]
    assert calm["brightness"] < before["brightness"] < intense["brightness"]
    assert calm["loudness"] < before["loudness"] < intense["loudness"] < calm["loudness"] + 6
    assert intense["hits_per_bar"] > before["hits_per_bar"] or strict
    assert max(calm["peak"], intense["peak"]) <= PEAK + 1e-6


def test_the_strong_hits_stay_the_accents_and_the_added_ones_repeat(made):
    normal, found, strict = made
    strong = np.arange(0, 32, 4)
    for name in versions.NAMES:
        got = energies(found[name][0])
        assert got[strong].min() > 2 * np.delete(got, strong).max()
    calm, intense = (energies(found[name][0]) for name in versions.NAMES)
    assert np.all(calm[1::2] < 1e-3 * calm.max())  # no hit at a new place
    if strict:  # a structural recording gets no new hits either
        assert np.all(intense[1::2] < 1e-3 * intense.max())
    else:
        new = intense[1::2] > 1e-3 * intense.max()
        assert new.any() and np.array_equal(new[:8], new[8:])  # the same places in both bars


def test_hits_keep_their_exact_times(made):
    normal, found, _ = made
    for name in versions.NAMES:
        for step in range(4, 32, 4):
            place = slice(step * STEP, step * STEP + 3000)
            lags = np.correlate(found[name][0][place, 0], normal[place, 0][200:2800], "valid")
            assert abs(np.argmax(lags) - 200) <= 10


def test_versions_follow_each_other_in_any_order_without_a_click():
    # A sustained sound shows a wrong join best, because no pause hides it.
    t = np.arange(LENGTH) / LENGTH
    hum = 0.08 * sum(np.sin(2 * np.pi * 441 * k * t + k) / k for k in range(1, 9))[:, None]
    normal = 0.5 * beat() + hum
    values = {"calm": {"leave_out": 0.35, "softness": 0.6}, "intense": {"add": 1, "harshness": 0.7}}
    three = [normal, *(versions.make(n, normal, RATE, BAR, values[n]) for n in versions.NAMES)]
    near = slice(BAR - 1000, BAR + 1000)
    largest = max(np.abs(np.diff(x[near], axis=0)).max() for x in three)
    for first in three:
        assert first.shape == normal.shape and np.isfinite(first).all()
        for second in three:
            cut = np.concatenate([first[:BAR], second[BAR:]])
            np.testing.assert_allclose(cut[BAR - 2 : BAR + 2], normal[BAR - 2 : BAR + 2], atol=2e-3)
            assert np.abs(np.diff(cut[near], axis=0)).max() <= largest + 1e-12


def test_a_sound_with_one_hit_gets_no_versions():
    single = np.zeros((LENGTH, 2))
    single[:4000] = beat()[:4000]
    with pytest.raises(versions.Unfit, match="too few"):
        versions.find(single, recipe(), RATE, BAR, False, False, FEATURES, [])


def test_sounds_are_spread_over_groups_and_hits_and_textures_are_left_out():
    groups = ["drums"] * 4 + ["bass", "imprints", "hits", "textures", "changes", "pairs"]
    makers = ["drums"] * 4 + ["bass", "imprint-tone", "hit", "texture", "fill", "pair-low"]
    sounds = [(i, recipe(m, f"{i}.wav", g), 0.9 - 0.01 * i) for i, (m, g) in enumerate(zip(makers, groups))]
    order = versions.order(sounds, [])
    assert set(order[:3]) == {0, 4, 5} and set(order) == {0, 1, 2, 3, 4, 5}
    assert 3 not in versions.order([(3, recipe(), 0.1)], []) and versions.order([(3, recipe(), 0.1)], ["a.wav"]) == [3]


def test_a_hit_and_its_repetition_go_or_stay_together():
    normal = 0.6 * beat()
    half = LENGTH // 2
    normal[6 * STEP : 6 * STEP + 4000] *= 2.6  # this weak hit is loud in the first half only
    values = {"leave_out": 0.35, "softness": 0.3}
    calm = versions.make("calm", normal, RATE, BAR, values, halves=True)
    first, second = (energies(x) > 1e-3 * energies(calm).max() for x in (calm[:half], calm[half:]))
    assert np.array_equal(first, second) and first[6] and first.sum() < 8


def test_the_loudest_hit_stays_even_between_the_beats():
    normal = 0.3 * beat()
    for bar in range(2):
        normal[(16 * bar + 6) * STEP :][:4000] = 0.8 * beat()[:4000]
    calm = energies(versions.make("calm", normal, RATE, BAR, {"leave_out": 0.35, "softness": 0.3}, halves=True))
    assert np.argsort(calm)[-2:].tolist() in ([6, 22], [22, 6])
    assert np.sum(calm > 1e-3 * calm.max()) < 16


def test_a_version_that_is_nearer_to_another_sound_is_not_used():
    normal = 0.6 * beat()
    near = measure({"": normal}, recipe(), RATE, BAR, {}).features
    with pytest.raises(versions.Unfit, match="nearer to another sound"):
        versions.find(normal, recipe(), RATE, BAR, False, False, near + 10, [near])


def test_a_place_with_a_strong_hit_in_any_bar_stays_in_all_bars():
    normal = 0.6 * np.tile(beat(), (2, 1))  # four bars
    for bar in (1, 3):
        normal[(16 * bar + 12) * STEP :][:4000] *= 0.4  # a main beat that is weak in every second bar
    calm = energies(versions.make("calm", normal, RATE, BAR, {"leave_out": 0.35, "softness": 0.3}, halves=True))
    plays = (calm > 1e-3 * calm.max()).reshape(4, 16)
    assert plays[:, 12].all() and np.all(plays == plays[0])
    assert plays.sum() < np.sum(energies(normal) > 1e-3 * energies(normal).max())


def test_loud_hits_go_in_all_bars_or_stay_and_always_stay_in_a_structural_recording():
    normal = 0.4 * np.tile(beat(), (2, 1))  # four bars
    for step in range(2, 64, 4):
        normal[step * STEP : step * STEP + 4000] *= 2.6  # as loud as the main beats
    values = {"leave_out": 0.35, "softness": 0.3}
    calm = energies(versions.make("calm", normal, RATE, BAR, values, halves=True))
    plays = (calm > 1e-3 * calm.max()).reshape(4, 16)
    assert np.all(plays == plays[0]) and plays[0, 0] and 2 <= plays[0].sum() < 8
    with pytest.raises(versions.Unfit, match="too few weak hits"):
        versions.make("calm", normal, RATE, BAR, values, strict=True, halves=True)
