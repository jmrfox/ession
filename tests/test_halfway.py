"""Tests of the small change in the second half of a loop."""

from types import SimpleNamespace

import numpy as np
import pytest

from ession.kit import halfway
from ession.kit.halfway import CHANGES, LARGEST, ORDERED, SMALLEST, develop, outline
from ession.kit.recipes import Recipe

RATE, STEP = 44100, 5512
BAR = 16 * STEP
LENGTH = 2 * BAR


def beat(pitch=1.0, seed=0, every=2):
    """Two bars with a strong hit on each beat and weak ones between them, which end in silence."""
    rng = np.random.default_rng(seed)
    t = np.arange(4000) / RATE
    out = np.zeros((LENGTH, 2))
    for step in range(0, 32, every):
        strong = step % 4 == 0
        sound = np.sin(2 * np.pi * (90 if strong else 700 + 60 * step) * pitch * t) * np.exp(-40 * t)
        sound = sound + (0.1 if strong else 0.5) * rng.standard_normal(len(t)) * np.exp(-90 * t)
        out[step * STEP : step * STEP + len(t)] += ((0.8 if strong else 0.25) * sound)[:, None]
    return out


def drone(low=220):
    """A sustained loop with whole periods and many overtones."""
    t = np.arange(LENGTH) / LENGTH
    turns = round(low * LENGTH / RATE)
    tone = sum(np.sin(2 * np.pi * turns * k * t + k) / k for k in range(1, 15)) * (1 + 0.4 * np.sin(4 * np.pi * t))
    return 0.2 * np.stack([tone, np.roll(tone, 100)], axis=1)


def difference(first, second):
    return halfway.difference(outline(first, RATE, BAR), outline(second, RATE, BAR))


def values(change, ordered=False, early=False):
    return {"change": change, "ordered": ordered, "early": early}


def jump(sound, at):
    """The step between two samples at a place, compared with the largest ones nearby."""
    around = np.abs(np.diff(np.roll(sound, 3000 - at, axis=0)[:6000], axis=0)).max(axis=1)
    return around[2999] / max(np.quantile(around, 0.99), 1e-9)


@pytest.mark.parametrize("source", [beat, drone])
@pytest.mark.parametrize("change", list(CHANGES))
def test_the_change_is_small_and_leaves_no_click(change, source):
    sound = source()
    out, made, size = develop(sound, values(change), RATE, BAR, 3)
    assert out.shape == (2 * LENGTH, 2) and np.isfinite(out).all()
    np.testing.assert_array_equal(out[:LENGTH], sound)
    assert SMALLEST <= size <= LARGEST
    assert size == pytest.approx(difference(out[:LENGTH], out[LENGTH:]), abs=0.01)
    if source is beat:
        assert made == change
    for place in (0, LENGTH):
        assert jump(out, place) < 1.5
    # The second half ends in the sound that was there before, so it leads into the start.
    np.testing.assert_allclose(out[-3:], sound[-3:], atol=2e-3)


def test_no_change_makes_a_new_click_inside():
    sound = drone()
    usual = np.abs(np.diff(sound, axis=0)).max()
    for change in ("fill", "exchange", "gap"):
        out, _, _ = develop(sound, values(change), RATE, BAR, 5)
        assert np.abs(np.diff(out, axis=0)).max() < 1.6 * usual


def test_the_second_half_is_nearer_than_any_other_loop():
    loops = [beat(), beat(2.6, 1, every=3), drone(), drone(330)]
    for i, sound in enumerate(loops):
        others = [difference(sound, other) for j, other in enumerate(loops) if j != i]
        for change in list(CHANGES)[i % 3 :: 3]:  # each change with one beat and one drone or more
            assert develop(sound, values(change), RATE, BAR, 1)[2] < 2 / 3 * min(others)


@pytest.mark.parametrize("change", ORDERED)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_structural_rhythm_keeps_its_strong_hits_in_place(change, seed):
    sound = beat()
    out, made, _ = develop(sound, values(change, ordered=True), RATE, BAR, seed)
    assert made in ORDERED
    before, after = sound.mean(axis=1), out[LENGTH:].mean(axis=1)
    for step in range(32):
        place = slice(step * STEP, (step + 1) * STEP - 300)
        old, new = np.sum(before[place] ** 2), np.sum(after[place] ** 2)
        if step % 2:
            assert new < 1e-3 * np.sum(before[: 2 * STEP] ** 2)  # no hit at a new place
        elif step % 4 == 0:
            assert new > 0.2 * old  # every strong hit is still there
            lags = np.correlate(after[place][:3000], before[place][200:2800], "valid")
            assert abs(np.argmax(lags) - 200) <= 10  # at its time
    with pytest.raises(ValueError, match="must be one of"):
        develop(sound, values("fill", ordered=True), RATE, BAR, seed)


@pytest.mark.parametrize("strength", halfway.STRENGTHS)
def test_no_loud_sound_is_left_out_with_a_weak_hit(strength):
    sound = beat()
    # From a weak hit on, a note slowly becomes as loud as the strong hits. No hit is found where it is loud.
    size = 2 * STEP
    swell = 0.8 * np.sin(np.pi * np.arange(size) / size) ** 4 * np.sin(2 * np.pi * 90 * np.arange(size) / RATE)
    loud = slice(10 * STEP, 12 * STEP)
    sound[loud] = 0.02 * sound[loud] + swell[:, None]
    half = halfway._Half(sound, RATE, BAR)
    for seed in range(20):
        out = halfway._thin(half, strength, np.random.default_rng(seed))
        assert out is None or np.sum(out[loud] ** 2) > 0.5 * np.sum(sound[loud] ** 2)


def test_a_filter_does_not_remove_strong_hits():
    # Deep hits under a brighter hiss: most of the bands stay as they are if the hits disappear.
    rng = np.random.default_rng(0)
    deep = np.sin(2 * np.pi * 60 * np.arange(4000) / RATE) * np.hanning(4000)
    sound = np.repeat(0.12 * rng.standard_normal((LENGTH, 1)), 2, axis=1)
    for step in range(0, 32, 4):
        sound[step * STEP : step * STEP + 4000] += 0.5 * deep[:, None]
    half = halfway._Half(sound, RATE, BAR)
    made = 0
    for seed in range(8):
        for strength in halfway.STRENGTHS:
            out = halfway._filter(half, strength, np.random.default_rng(seed))
            for step in range(0, 32, 4):
                place = slice(step * STEP, step * STEP + 4000)
                assert out is None or np.sum(out[place] ** 2) > 0.09 * np.sum(sound[place] ** 2)
            made += out is not None
    assert made


def test_weak_hits_can_come_in_halfway():
    sound = beat()
    out, made, _ = develop(sound, values("thin", early=True), RATE, BAR, 3)
    assert made == "thin"
    np.testing.assert_array_equal(out[LENGTH:], sound)
    assert np.sum(out[:LENGTH] ** 2) < np.sum(sound**2)


@pytest.mark.parametrize("long, second, expected, renders", [
    (True, beat(1.3), "goes on", [4]), (True, beat(), "thin", [4, 2]), (True, drone(), "thin", [4, 2]),
    (True, 0.35 * beat(1.3), "thin", [4, 2]), (False, None, "thin", [2]),
], ids=["goes on", "repeats itself", "too different", "ends too quiet", "too short"])
def test_a_long_structural_recording_goes_on(long, second, expected, renders):
    asked = []

    def render(_, recipe):
        asked.append(recipe.bars)
        return {"": beat() if recipe.bars == 2 else np.concatenate([beat(), second])}

    bench = SimpleNamespace(bar=BAR, rate=RATE, reaches=lambda name, bars, slow: long)
    recipe = Recipe("drums", "drums", "x", ["a.wav"], 4, 1, {"halfway": values("thin", ordered=True)})
    tracks, told = halfway.make(bench, recipe, render)
    assert tracks[""].shape == (2 * LENGTH, 2) and asked == renders and told[""]["change"] == expected
