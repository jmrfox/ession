import numpy as np
import pytest

from ession import Audio

from conftest import SR


def ramp(n=100, sr=SR):
    return Audio(np.linspace(-0.5, 0.5, n), sr)


# ── Construction ────────────────────────────────────────────────


def test_mono_array_becomes_one_column():
    a = Audio(np.zeros(10))
    assert a.data.shape == (10, 1)
    assert a.is_mono and not a.is_stereo
    assert a.channels == 1
    assert a.data.dtype == np.float64


def test_stereo_array():
    a = Audio(np.zeros((10, 2)))
    assert a.is_stereo and a.channels == 2


@pytest.mark.parametrize("shape", [(10, 3), (2, 3, 4)])
def test_rejects_other_shapes(shape):
    with pytest.raises(ValueError):
        Audio(np.zeros(shape))


def test_from_array_and_properties():
    a = Audio.from_array(np.zeros(SR), SR, bit_depth=24)
    assert len(a) == SR
    assert a.duration == pytest.approx(1.0)
    assert a.sample_rate == SR
    assert a.bit_depth == 24
    assert repr(a) == f"Audio(1.000s, {SR}Hz, mono, 24-bit)"


def test_silence():
    s = Audio.silence(0.5, channels=2, sample_rate=SR)
    assert s.data.shape == (SR // 2, 2)
    assert not s.data.any()


# ── Reading and writing ─────────────────────────────────────────


@pytest.mark.parametrize("bit_depth, tol", [(16, 1e-4), (24, 1e-6), (32, 1e-7)])
def test_write_then_read_round_trip(tmp_path, bit_depth, tol):
    stereo = np.column_stack([np.linspace(-0.9, 0.9, 500), np.zeros(500)])
    a = Audio(stereo, SR, bit_depth)
    path = a.write(tmp_path / "sub" / "x.wav")  # missing folders are created
    assert path.exists()
    b = Audio.read(path)
    assert b.sample_rate == SR
    assert b.bit_depth == bit_depth
    assert b.data.shape == (500, 2)
    np.testing.assert_allclose(b.data, a.data, atol=tol)


@pytest.mark.parametrize("subtype", ["PCM_32", "DOUBLE"])
def test_read_keeps_high_precision_files_high(tmp_path, subtype):
    """Bug fix: 32-bit whole-number and 64-bit files used to be marked 16-bit,
    so writing them back silently threw away precision."""
    import soundfile as sf

    path = tmp_path / "x.wav"
    data = np.linspace(-0.9, 0.9, 500)
    sf.write(str(path), data, SR, subtype=subtype)
    a = Audio.read(path)
    assert a.bit_depth == 32
    out = a.write(tmp_path / "y.wav")
    np.testing.assert_allclose(Audio.read(out).data[:, 0], data, atol=1e-7)


def test_write_rejects_unknown_bit_depth(tmp_path):
    with pytest.raises(ValueError):
        Audio(np.zeros(10), SR, bit_depth=8).write(tmp_path / "x.wav")


# ── Manipulation ────────────────────────────────────────────────


def test_normalize_scales_peak_and_returns_same_object():
    a = ramp()
    out = a.normalize(0.8)
    assert out is a
    assert np.max(np.abs(a.data)) == pytest.approx(0.8)


def test_normalize_silence_is_unchanged():
    s = Audio.silence(0.01, sample_rate=SR)
    s.normalize()
    assert not s.data.any()


def test_trim():
    a = Audio(np.arange(SR, dtype=float), SR)
    t = a.trim(0.25, 0.5)
    assert len(t) == SR // 4
    assert t.data[0, 0] == SR // 4
    assert len(a.trim(0.5)) == SR // 2  # without an end, trims to the end
    t.data[:] = -1  # the trimmed clip is a copy, not a view of the original
    assert a.data[SR // 4, 0] == SR // 4


def test_concatenate():
    a, b = Audio(np.ones(3), SR), Audio(np.zeros(2), SR)
    c = Audio.concatenate(a, b)
    assert c.data[:, 0].tolist() == [1, 1, 1, 0, 0]


def test_concatenate_errors():
    with pytest.raises(ValueError):
        Audio.concatenate()
    with pytest.raises(ValueError):
        Audio.concatenate(Audio(np.ones(3), SR), Audio(np.ones(3), SR * 2))
    with pytest.raises(ValueError):
        Audio.concatenate(Audio(np.ones(3), SR), Audio(np.ones((3, 2)), SR))


def test_mix_pads_shorter_clips_and_applies_levels():
    a = Audio(np.ones(4), SR)
    b = Audio(np.ones(2), SR)
    m = Audio.mix(a, b, levels=[0.5, 2.0])
    assert m.data[:, 0].tolist() == [2.5, 2.5, 0.5, 0.5]
    assert Audio.mix(a, b).data[:, 0].tolist() == [2, 2, 1, 1]


def test_mix_errors():
    a = Audio(np.ones(4), SR)
    with pytest.raises(ValueError):
        Audio.mix()
    with pytest.raises(ValueError):
        Audio.mix(a, Audio(np.ones(4), SR * 2))
    with pytest.raises(ValueError):
        Audio.mix(a, Audio(np.ones((4, 2)), SR))
    with pytest.raises(ValueError):  # one level for two clips
        Audio.mix(a, a, levels=[1.0])


def test_plot_returns_figure_with_one_line_per_channel():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    out = Audio(np.zeros((10, 2)), SR).plot(ax=ax)
    assert out is fig
    assert len(ax.lines) == 2
    plt.close(fig)
