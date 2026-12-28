"""Tests for the grain cloud engine (ession.generators.granular)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ession import Audio, Grain, GrainCloud

SR = 8000  # a low sample rate keeps the tests fast


def sine(freq: float, seconds: float = 1.0, sr: int = SR) -> Audio:
    t = np.arange(int(seconds * sr)) / sr
    return Audio(np.sin(2 * np.pi * freq * t), sr)


def dominant_frequency(x: np.ndarray, sr: int) -> float:
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / sr)[np.argmax(spectrum)]


def one_grain(**kw) -> Grain:
    settings = dict(onset=0.0, length=50.0, pitch=0.0, position=0.0, pan=0.0, amplitude=1.0)
    settings.update(kw)
    return Grain(**settings)


# ── Output shape and repeatability ──────────────────────────────


def test_output_is_stereo_with_requested_length():
    cloud = GrainCloud(sine(440), seed=0)
    out = cloud.render(2.0)
    assert out.channels == 2
    assert len(out) == 2 * SR
    assert out.sample_rate == SR
    assert np.isclose(np.max(np.abs(out.data)), 0.9)


def test_same_seed_gives_identical_output():
    a = GrainCloud(sine(440), grain_length=(5, 60), pitch=(-7, 7), seed=42).render(1.0)
    b = GrainCloud(sine(440), grain_length=(5, 60), pitch=(-7, 7), seed=42).render(1.0)
    np.testing.assert_array_equal(a.data, b.data)


def test_different_seeds_give_different_output():
    a = GrainCloud(sine(440), seed=1).render(1.0)
    b = GrainCloud(sine(440), seed=2).render(1.0)
    assert not np.array_equal(a.data, b.data)


def test_stereo_source_is_accepted():
    src = Audio(np.stack([sine(440).data[:, 0], sine(660).data[:, 0]], axis=1), SR)
    out = GrainCloud(src, seed=0).render(0.5)
    assert out.channels == 2 and np.any(out.data != 0)


def test_stereo_source_is_averaged_to_mono():
    # Left at 1.0 and right at 0.0 average to 0.5. Reading only one
    # channel would give 1.0 or 0.0 instead.
    src = Audio(np.stack([np.ones(SR), np.zeros(SR)], axis=1), SR)
    cloud = GrainCloud(src, fade=0.0)
    np.testing.assert_allclose(cloud.grain_samples(one_grain(length=20)), 0.5)
    # Opposite channels cancel out completely.
    opposite = Audio(np.stack([sine(440).data[:, 0], -sine(440).data[:, 0]], axis=1), SR)
    silent = GrainCloud(opposite, seed=0).render(0.5, normalize=None)
    assert np.all(silent.data == 0)


# ── Schedule: density, timing and setting ranges ────────────────


def test_regular_timing_spacing_and_count():
    grains = GrainCloud(sine(440), density=20, timing="regular").schedule(2.0)
    onsets = np.array([g.onset for g in grains])
    assert len(grains) == 40
    np.testing.assert_allclose(np.diff(onsets), 1 / 20)


@pytest.mark.parametrize("duration, density, count", [(8.3, 30, 249), (16.1, 30, 483), (1.1, 10, 11), (2.0, 20, 40)])
def test_regular_timing_never_starts_a_grain_at_the_end(duration, density, count):
    # np.arange(0, 8.3, 1/30) has a last value equal to 8.3 because of
    # rounding, which put a grain at the very end of the output.
    grains = GrainCloud(sine(440), density=density, timing="regular").schedule(duration)
    assert len(grains) == count
    assert grains[-1].onset < duration


def test_random_timing_average_density():
    grains = GrainCloud(sine(440), density=100, seed=3).schedule(20.0)
    # A Poisson process with 2000 expected grains has a standard
    # deviation of about 45, so 1850..2150 is a very safe margin.
    assert 1850 <= len(grains) <= 2150
    onsets = [g.onset for g in grains]
    assert onsets == sorted(onsets)
    assert onsets[0] == 0.0 and onsets[-1] < 20.0


def test_settings_stay_within_their_ranges():
    cloud = GrainCloud(
        sine(440),
        grain_length=(10, 30),
        pitch=(-3, 5),
        position=(0.2, 0.4),
        pan=(-0.5, 0.25),
        amplitude=(0.1, 0.2),
        seed=0,
    )
    grains = cloud.schedule(5.0)
    for name, (lo, hi) in [
        ("length", (10, 30)),
        ("pitch", (-3, 5)),
        ("position", (0.2, 0.4)),
        ("pan", (-0.5, 0.25)),
        ("amplitude", (0.1, 0.2)),
    ]:
        values = np.array([getattr(g, name) for g in grains])
        assert values.min() >= lo and values.max() <= hi
        assert values.max() - values.min() > 0.5 * (hi - lo)  # really spread out


def test_fixed_value_gives_identical_grains():
    grains = GrainCloud(sine(440), grain_length=25, pitch=-2, pan=0.3, seed=0).schedule(1.0)
    assert {g.length for g in grains} == {25.0}
    assert {g.pitch for g in grains} == {-2.0}
    assert {g.pan for g in grains} == {0.3}


# ── Single grains: length, fade, pitch, position ────────────────


def test_grain_length_in_samples():
    cloud = GrainCloud(sine(440))
    assert len(cloud.grain_samples(one_grain(length=50))) == 400  # 50 ms at 8 kHz
    assert len(cloud.grain_samples(one_grain(length=1))) == 8


def test_fade_starts_and_ends_at_silence():
    cloud = GrainCloud(Audio(np.ones(SR), SR), fade=1.0)
    g = cloud.grain_samples(one_grain(length=50))
    assert g[0] == pytest.approx(0.0) and g[-1] == pytest.approx(0.0)
    assert g.max() == pytest.approx(1.0, abs=1e-3)  # full level in the middle


def test_partial_fade_keeps_middle_at_full_level():
    cloud = GrainCloud(Audio(np.ones(SR), SR), fade=0.5)
    g = cloud.grain_samples(one_grain(length=100))  # 800 samples
    assert g[0] == pytest.approx(0.0)
    np.testing.assert_allclose(g[200:600], 1.0)  # middle half untouched


def test_no_fade_leaves_grain_unchanged():
    cloud = GrainCloud(Audio(np.ones(SR), SR), fade=0.0)
    np.testing.assert_allclose(cloud.grain_samples(one_grain(length=20)), 1.0)


@pytest.mark.parametrize("semitones, expected_hz", [(0, 400), (12, 800), (-12, 200), (7, 400 * 2 ** (7 / 12))])
def test_pitch_shift_changes_frequency(semitones, expected_hz):
    cloud = GrainCloud(sine(400, seconds=2.0))
    g = cloud.grain_samples(one_grain(length=500, pitch=semitones))
    # Frequency resolution of a 0.5 s grain is 2 Hz.
    assert dominant_frequency(g, SR) == pytest.approx(expected_hz, abs=4)


def test_position_reads_from_the_right_part_of_the_source():
    # First half silent, second half a constant level of 1.
    src = Audio(np.concatenate([np.zeros(SR), np.ones(SR)]), SR)
    cloud = GrainCloud(src, fade=0.0)
    assert np.all(cloud.grain_samples(one_grain(position=0.1)) == 0)
    assert np.all(cloud.grain_samples(one_grain(position=0.7)) == 1)
    # Whole cloud read only from the silent half stays silent.
    quiet = GrainCloud(src, position=(0.0, 0.4), seed=0).render(1.0, normalize=None)
    assert np.all(quiet.data == 0)


@pytest.mark.parametrize("pitch, position", [
    (-12.3, 0.37), (-1.0, 1.0), (0.0, 0.0), (0.7, 0.37), (5.0, 0.0), (19.0, 1.0),
])
def test_grain_reading_matches_linear_interpolation(pitch, position):
    # Compare against numpy's own linear interpolation over the whole
    # source, which is what the grain reader must reproduce.
    src = np.random.default_rng(0).standard_normal(3000)
    cloud = GrainCloud(Audio(src, SR), fade=0.0)
    grain = one_grain(length=30, pitch=pitch, position=position)
    n = 240
    ratio = 2 ** (pitch / 12)
    span = (n - 1) * ratio
    start = min(position * (len(src) - 1), len(src) - 1 - span)
    expected = np.interp(start + np.arange(n) * ratio, np.arange(len(src)), src)
    np.testing.assert_allclose(cloud.grain_samples(grain), expected, atol=1e-12)


def test_grain_near_end_of_source_is_moved_to_fit():
    cloud = GrainCloud(sine(440, seconds=0.1))
    g = cloud.grain_samples(one_grain(length=50, position=1.0, pitch=12))
    assert len(g) == 400 and np.all(np.isfinite(g))


def test_source_too_short_raises():
    cloud = GrainCloud(sine(440, seconds=0.01))  # 10 ms
    with pytest.raises(ValueError, match="too short"):
        cloud.grain_samples(one_grain(length=50))


@pytest.mark.parametrize("seed", range(10))
def test_short_source_fails_for_every_seed_not_just_unlucky_ones(seed):
    # 60 ms source, grains up to 80 ms: some grains fit and some do not.
    # Before the fix, only the seeds that happened to draw a long grain
    # raised an error.
    cloud = GrainCloud(sine(440, seconds=0.06), grain_length=(10, 80), density=5, seed=seed)
    with pytest.raises(ValueError, match="too short"):
        cloud.render(0.5)


def test_source_just_long_enough_renders():
    # 401 samples hold a 50 ms grain (400 samples) at +0 semitones but
    # not at +1 semitone.
    src = Audio(np.ones(401), SR)
    GrainCloud(src, grain_length=50, seed=0).render(0.2)
    with pytest.raises(ValueError, match="too short"):
        GrainCloud(src, grain_length=50, pitch=(0, 1), seed=0).render(0.2)


# ── Panning and placement in the output ─────────────────────────


def test_pan_hard_left_and_right():
    left = GrainCloud(sine(440), pan=-1.0, seed=0).render(0.5)
    right = GrainCloud(sine(440), pan=1.0, seed=0).render(0.5)
    assert np.max(np.abs(left.data[:, 1])) < 1e-12 < np.max(np.abs(left.data[:, 0]))
    assert np.max(np.abs(right.data[:, 0])) < 1e-12 < np.max(np.abs(right.data[:, 1]))


def test_centre_pan_is_equal_and_constant_power():
    cloud = GrainCloud(sine(440))
    grain = one_grain(onset=0.1, pan=0.0)
    out = cloud.render_grains([grain], 0.5, normalize=None).data
    np.testing.assert_allclose(out[:, 0], out[:, 1])
    mono = cloud.grain_samples(grain)
    # Left² + right² equals the grain's own power at every sample.
    start = int(0.1 * SR)
    seg = out[start : start + len(mono)]
    np.testing.assert_allclose(seg[:, 0] ** 2 + seg[:, 1] ** 2, mono**2, atol=1e-12)


def test_grain_is_placed_at_its_onset_and_cut_at_the_end():
    cloud = GrainCloud(sine(440))
    out = cloud.render_grains(
        [one_grain(onset=0.25, length=20), one_grain(onset=0.49, length=50)],
        0.5,
        normalize=None,
    ).data
    nonzero = np.flatnonzero(np.abs(out[:, 0]) > 0)
    assert nonzero[0] >= int(0.25 * SR)
    assert np.all(out[: int(0.25 * SR)] == 0)
    assert len(out) == int(0.5 * SR)  # the late grain did not lengthen the output


# ── Input checking ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(grain_length=0.5),
        dict(grain_length=(50, 10)),
        dict(position=(0.5, 1.5)),
        dict(pan=2.0),
        dict(density=0),
        dict(fade=1.5),
        dict(timing="sometimes"),
        dict(amplitude=-1),
        dict(pitch=float("nan")),
        dict(grain_length=(10, float("nan"))),
        dict(amplitude=float("inf")),
        dict(density=float("inf")),
        dict(density=float("nan")),
    ],
)
def test_bad_settings_raise(kwargs):
    with pytest.raises(ValueError):
        GrainCloud(sine(440), **kwargs)


@pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf")])
def test_bad_duration_raises(duration):
    with pytest.raises(ValueError, match="duration"):
        GrainCloud(sine(440), seed=0).schedule(duration)


# ── Command-line script ─────────────────────────────────────────


def load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "grain_cloud.py"
    spec = importlib.util.spec_from_file_location("grain_cloud_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_writes_repeatable_grain_cloud(tmp_path):
    script = load_script()
    src = tmp_path / "in.wav"
    sine(440).write(src)
    args = ["--duration", "1.5", "--grain-length", "10", "40", "--pitch", "-12", "12",
            "--density", "80", "--seed", "5"]
    out1 = script.main([str(src), str(tmp_path / "a.wav"), *args])
    out2 = script.main([str(src), str(tmp_path / "b.wav"), *args])
    a, b = Audio.read(out1), Audio.read(out2)
    assert a.channels == 2 and a.sample_rate == SR
    assert len(a) == int(1.5 * SR)
    np.testing.assert_array_equal(a.data, b.data)
    assert 0.85 < np.max(np.abs(a.data)) <= 0.9 + 1e-4  # 16-bit rounding


def test_script_refuses_to_overwrite_its_input(tmp_path):
    script = load_script()
    src = sine(440).write(tmp_path / "in.wav")
    (tmp_path / "sub").mkdir()
    before = src.read_bytes()
    for same in (src, tmp_path / "sub" / ".." / "in.wav"):
        with pytest.raises(SystemExit, match="overwritten"):
            script.main([str(src), str(same), "--duration", "0.5"])
    assert src.read_bytes() == before


def test_script_rejects_three_numbers(tmp_path):
    script = load_script()
    with pytest.raises(SystemExit):
        script.parse_args(["in.wav", "out.wav", "--pitch", "1", "2", "3"])


@pytest.mark.parametrize(
    "make_input, extra, message",
    [
        (lambda p: None, [], "error"),  # input file does not exist
        (lambda p: Audio(np.zeros(20), SR).write(p), [], "too short"),
        (lambda p: sine(440).write(p), ["--pitch", "nan"], "finite"),
        (lambda p: sine(440).write(p), ["--duration", "0"], "duration"),
    ],
)
def test_script_reports_errors_in_one_line(tmp_path, make_input, extra, message):
    script = load_script()
    src = tmp_path / "in.wav"
    make_input(src)
    with pytest.raises(SystemExit) as info:
        script.main([str(src), str(tmp_path / "out.wav"), *extra])
    assert str(info.value).startswith("error:") and message in str(info.value)
