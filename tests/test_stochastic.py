import numpy as np
import pytest

from ession import Audio, BrownianMotion, OrnsteinUhlenbeck, PoissonProcess

from conftest import SR

# ── Brownian motion ─────────────────────────────────────────────


def test_brownian_is_repeatable_with_seed():
    a = BrownianMotion(seed=1).sample(100)
    b = BrownianMotion(seed=1).sample(100)
    np.testing.assert_array_equal(a, b)


def test_brownian_steps_have_expected_mean_and_spread():
    x = BrownianMotion(drift=0.5, volatility=2.0, seed=0).sample(100000, dt=0.25)
    steps = np.diff(x)
    assert steps.mean() == pytest.approx(0.5 * 0.25, abs=0.02)
    assert steps.std() == pytest.approx(2.0 * np.sqrt(0.25), rel=0.02)


def test_brownian_without_noise_is_a_straight_line():
    x = BrownianMotion(drift=1.0, volatility=0.0, seed=0).sample(5, dt=0.5)
    np.testing.assert_allclose(x, [0.5, 1.0, 1.5, 2.0, 2.5])


def test_brownian_to_audio_is_normalized():
    a = BrownianMotion(seed=2).to_audio(0.2, sample_rate=SR)
    assert len(a) == int(0.2 * SR) and a.sample_rate == SR
    assert np.max(np.abs(a.data)) == pytest.approx(1.0)


def test_brownian_to_control_stays_in_range():
    c = BrownianMotion(seed=3).to_control(1000, low=200, high=800)
    assert c.min() >= 200 and c.max() <= 800


@pytest.mark.parametrize("n", [1000, 100_000])
def test_brownian_to_control_does_not_stick(n):
    """A squashing curve used to pin long signals at one end of the range."""
    for seed in range(5):
        c = BrownianMotion(seed=seed).to_control(n, low=200, high=800)
        assert c.min() == pytest.approx(200) and c.max() == pytest.approx(800)
        assert np.mean((c < 206) | (c > 794)) < 0.25  # within 1% of an end
        assert np.abs(np.diff(c)).max() < 0.25 * 600  # it drifts, not jumps


def test_controls_of_length_zero_are_empty():
    assert len(BrownianMotion(seed=0).to_control(0)) == 0
    assert len(OrnsteinUhlenbeck(seed=0).to_control(0)) == 0


def test_brownian_zero_duration():
    assert len(BrownianMotion(seed=0).to_audio(0.0, sample_rate=SR)) == 0


# ── Ornstein-Uhlenbeck ──────────────────────────────────────────


def test_ou_without_noise_decays_to_mean():
    ou = OrnsteinUhlenbeck(theta=1.0, mu=2.0, sigma=0.0, x0=0.0)
    x = ou.sample(4, dt=0.5)
    # Each step closes half the remaining gap to the mean of 2.
    np.testing.assert_allclose(x, [0.0, 1.0, 1.5, 1.75])


def test_ou_long_run_mean_and_spread():
    theta, mu, sigma = 2.0, 1.0, 0.5
    x = OrnsteinUhlenbeck(theta, mu, sigma, x0=mu, seed=0).sample(200000, dt=0.01)
    assert x.mean() == pytest.approx(mu, abs=0.05)
    # Theory: the long-run spread is sigma / sqrt(2 * theta).
    assert x.std() == pytest.approx(sigma / np.sqrt(2 * theta), rel=0.1)


def test_ou_to_audio_and_control():
    ou = OrnsteinUhlenbeck(seed=4)
    a = ou.to_audio(0.1, sample_rate=SR)
    assert len(a) == int(0.1 * SR)
    assert np.max(np.abs(a.data)) == pytest.approx(1.0)
    c = OrnsteinUhlenbeck(seed=4).to_control(500, low=-3, high=3)
    assert c.min() == pytest.approx(-3) and c.max() == pytest.approx(3)


def test_ou_default_control_drifts_slowly():
    """With the old default dt of 1.0 neighbouring values were unrelated."""
    c = OrnsteinUhlenbeck(seed=1).to_control(20_000)
    d = c - c.mean()
    related = lambda lag: np.mean(d[:-lag] * d[lag:]) / np.mean(d**2)
    assert related(1) > 0.97
    # The memory is about 100 values: the theory gives exp(-1) = 0.37 there.
    assert related(100) == pytest.approx(np.exp(-1), abs=0.15)


def test_ou_constant_control_sits_in_the_middle():
    c = OrnsteinUhlenbeck(sigma=0.0, x0=0.0, mu=0.0).to_control(10, low=0, high=10)
    np.testing.assert_allclose(c, 5.0)


def test_ou_zero_duration():
    assert len(OrnsteinUhlenbeck(seed=0).to_audio(0.0, sample_rate=SR)) == 0


# ── Poisson process ─────────────────────────────────────────────


def test_poisson_times_are_sorted_and_in_range():
    t = PoissonProcess(rate=50, seed=0).event_times(2.0)
    assert np.all(np.diff(t) > 0)
    assert t.min() >= 0 and t.max() < 2.0


def test_poisson_count_matches_rate_on_average():
    counts = [len(PoissonProcess(rate=20, seed=s).event_times(5.0)) for s in range(200)]
    assert np.mean(counts) == pytest.approx(100, rel=0.05)


def test_poisson_impulses_land_on_event_times():
    times = PoissonProcess(rate=30, seed=7).event_times(1.0)
    a = PoissonProcess(rate=30, seed=7).to_impulse_audio(1.0, sample_rate=SR, amplitude=0.5)
    assert len(a) == SR
    hits = np.flatnonzero(a.data[:, 0])
    np.testing.assert_array_equal(hits, np.unique((times * SR).astype(int)))
    assert set(a.data[hits, 0]) == {0.5}


def test_poisson_scatter_sound_places_copies():
    click = Audio(np.ones(10), SR)
    pp = PoissonProcess(rate=5, seed=1)
    times = PoissonProcess(rate=5, seed=1).event_times(1.0)
    out = pp.scatter_sound(click, 1.0, amplitude_range=(0.5, 0.5))
    assert len(out) == SR
    assert out.sample_rate == SR
    for t in times:
        i = int(t * SR)
        assert out.data[i, 0] >= 0.5
    # Each copy adds 10 samples of 0.5 (copies cut off at the end are shorter).
    assert out.data.sum() <= len(times) * 10 * 0.5 + 1e-9
    assert out.data.sum() > 0


def test_poisson_scatter_keeps_stereo():
    stereo = Audio(np.ones((5, 2)), SR)
    out = PoissonProcess(rate=10, seed=0).scatter_sound(stereo, 0.5)
    assert out.is_stereo


def test_reprs():
    assert repr(BrownianMotion(0.1, 2)) == "BrownianMotion(drift=0.1, volatility=2)"
    assert repr(OrnsteinUhlenbeck(1, 0, 0.3)) == "OrnsteinUhlenbeck(theta=1, mu=0, sigma=0.3)"
    assert repr(PoissonProcess(4)) == "PoissonProcess(rate=4)"


@pytest.mark.parametrize("bit_depth", [16, 24, 32])
def test_poisson_scatter_keeps_bit_depth(bit_depth):
    sound = Audio(np.ones(5), SR, bit_depth)
    out = PoissonProcess(rate=10, seed=0).scatter_sound(sound, 0.5)
    assert out.bit_depth == bit_depth
