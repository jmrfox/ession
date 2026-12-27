import numpy as np
import pytest

from ession import LogisticMap, LorenzAttractor

from conftest import SR

# ── Logistic map ────────────────────────────────────────────────


def test_logistic_follows_formula():
    xs = LogisticMap(r=3.9, x0=0.2).iterate(5)
    assert xs[0] == 0.2
    for a, b in zip(xs[:-1], xs[1:]):
        assert b == pytest.approx(3.9 * a * (1 - a))


def test_logistic_settles_to_fixed_point_for_small_r():
    # For r between 1 and 3 the map settles on the value 1 - 1/r.
    xs = LogisticMap(r=2.5, x0=0.1).iterate(200)
    assert xs[-1] == pytest.approx(1 - 1 / 2.5)


def test_logistic_period_two_for_r_3_2():
    xs = LogisticMap(r=3.2, x0=0.3).iterate(1000)
    assert xs[-1] == pytest.approx(xs[-3])
    assert xs[-1] != pytest.approx(xs[-2])


def test_logistic_to_audio_and_control():
    lm = LogisticMap(r=3.99, x0=0.1)
    a = lm.to_audio(1000, sample_rate=SR)
    assert len(a) == 1000 and a.sample_rate == SR
    assert a.data.min() >= -1 and a.data.max() <= 1
    np.testing.assert_allclose(a.data[:, 0], lm.iterate(1000) * 2 - 1)
    ctrl = lm.to_control(50)
    assert ctrl.min() >= 0 and ctrl.max() <= 1


def test_logistic_repr():
    assert repr(LogisticMap(3.5, 0.25)) == "LogisticMap(r=3.5, x0=0.25)"


@pytest.mark.parametrize("r", [-1, 0, 0.5, 1, 4.0001, 5, float("nan")])
def test_logistic_refuses_growth_rates_that_run_away_or_die(r):
    with pytest.raises(ValueError, match="r must be"):
        LogisticMap(r=r, x0=0.4)


@pytest.mark.parametrize("x0", [-0.1, 0, 1, 1.5, float("nan")])
def test_logistic_refuses_starts_outside_zero_to_one(x0):
    with pytest.raises(ValueError, match="x0 must be"):
        LogisticMap(x0=x0)


def test_logistic_refuses_the_start_that_sticks_at_zero():
    with pytest.raises(ValueError, match="stays at 0"):
        LogisticMap(r=4, x0=0.5)


def test_logistic_does_not_get_stuck_at_zero_through_rounding():
    # This start reaches 0.5 (up to rounding) after one step, and so 1 after two.
    xs = LogisticMap(r=4, x0=(2 - np.sqrt(2)) / 4).iterate(1000)
    assert xs.min() > 0 and xs.max() < 1
    assert xs[100:].std() > 0.2


# ── Lorenz attractor ────────────────────────────────────────────


def test_lorenz_fixed_point_does_not_move():
    # With rho=28 and beta=8/3, the point below is a resting point of the
    # Lorenz equations, so the trajectory must stay put.
    c = np.sqrt(8 / 3 * 27)
    lz = LorenzAttractor(state=(c, c, 27.0))
    traj = lz.integrate(100)
    np.testing.assert_allclose(traj, np.tile([c, c, 27.0], (100, 1)), atol=1e-9)


def test_lorenz_first_step_matches_derivative():
    # For a tiny time step, one step moves the state by about dt * slope.
    dt = 1e-6
    lz = LorenzAttractor(dt=dt, state=(1.0, 2.0, 3.0))
    traj = lz.integrate(2)
    slope = np.array([10 * (2 - 1), 1 * (28 - 3) - 2, 1 * 2 - 8 / 3 * 3])
    np.testing.assert_allclose((traj[1] - traj[0]) / dt, slope, rtol=1e-4)


def test_lorenz_integrate_continues_from_last_state():
    a = LorenzAttractor()
    first = a.integrate(10)
    second = a.integrate(10)
    joined = LorenzAttractor().integrate(20)
    np.testing.assert_allclose(np.vstack([first, second]), joined)


def test_lorenz_stays_on_bounded_attractor():
    traj = LorenzAttractor(dt=0.01).integrate(5000)
    assert np.all(np.isfinite(traj))
    assert np.abs(traj[:, :2]).max() < 30
    assert 0 < traj[1000:, 2].min() and traj[:, 2].max() < 60


def test_lorenz_to_audio_and_stereo():
    a = LorenzAttractor(dt=1e-3).to_audio(0.1, sample_rate=SR, axis=2)
    assert a.is_mono and len(a) == int(0.1 * SR)
    assert np.max(np.abs(a.data)) == pytest.approx(1.0)
    s = LorenzAttractor(dt=1e-3).to_stereo(0.1, sample_rate=SR)
    assert s.is_stereo and len(s) == int(0.1 * SR)
    assert np.max(np.abs(s.data)) == pytest.approx(1.0)


def test_lorenz_zero_duration_gives_empty_audio():
    assert len(LorenzAttractor().to_audio(0.0, sample_rate=SR)) == 0
    assert len(LorenzAttractor().to_stereo(0.0, sample_rate=SR)) == 0


def test_lorenz_to_control_scales_each_column_to_zero_one():
    ctrl = LorenzAttractor().to_control(500)
    assert ctrl.shape == (500, 3)
    np.testing.assert_allclose(ctrl.min(axis=0), 0)
    np.testing.assert_allclose(ctrl.max(axis=0), 1)


def test_lorenz_control_of_length_zero_is_empty():
    assert LorenzAttractor().to_control(0).shape == (0, 3)
