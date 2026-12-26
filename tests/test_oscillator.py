import numpy as np
import pytest

from ession import Oscillator
from ession.oscillator import sawtooth, sine, square, triangle

from conftest import SR

PHASES = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2])


def test_waveform_shapes_at_quarter_turns():
    np.testing.assert_allclose(sine(PHASES), [0, 1, 0, -1], atol=1e-12)
    np.testing.assert_allclose(square(PHASES[[1, 3]]), [1, -1])
    np.testing.assert_allclose(sawtooth(PHASES), [-1, -0.5, 0, 0.5])
    np.testing.assert_allclose(triangle(PHASES), [1, 0, -1, 0])


@pytest.mark.parametrize("fn", [sine, square, sawtooth, triangle])
def test_waveforms_stay_within_minus_one_and_one(fn):
    y = fn(np.linspace(0, 20 * np.pi, 5000))
    assert y.min() >= -1 and y.max() <= 1


@pytest.mark.parametrize("name", ["sine", "square", "sawtooth", "saw", "triangle", "tri", "SINE"])
def test_known_names(name):
    assert Oscillator(name)._name == name.lower()


def test_unknown_name():
    with pytest.raises(ValueError):
        Oscillator("noise")


def test_custom_waveform_function():
    osc = Oscillator(lambda phase: np.ones_like(phase), attack=0, release=0)
    a = osc.generate(100, 0.1, amplitude=0.3, sample_rate=SR)
    np.testing.assert_allclose(a.data, 0.3)


def test_generate_length_rate_and_peak():
    a = Oscillator("sine", attack=0, release=0).generate(
        440, 0.5, amplitude=0.5, sample_rate=SR
    )
    assert len(a) == SR // 2
    assert a.sample_rate == SR
    assert np.max(np.abs(a.data)) == pytest.approx(0.5, abs=1e-3)


def test_generated_pitch_is_correct():
    """The strongest frequency in a 1-second sine should be the one asked for."""
    a = Oscillator("sine").generate(440, 1.0, sample_rate=SR)
    spectrum = np.abs(np.fft.rfft(a.data[:, 0]))
    freqs = np.fft.rfftfreq(len(a), 1 / SR)
    assert freqs[np.argmax(spectrum)] == pytest.approx(440, abs=1)


def test_envelope_fades_in_and_out():
    osc = Oscillator("square", attack=0.01, release=0.02)
    a = osc.generate(100, 0.2, sample_rate=SR).data[:, 0]
    assert a[0] == 0.0 and a[-1] == 0.0
    attack_n = int(0.01 * SR)
    # Inside the attack the size of the signal grows step by step.
    assert np.all(np.diff(np.abs(a[1:attack_n])) >= 0)
    # In the middle the square wave is at full size.
    assert np.abs(a[len(a) // 2]) == pytest.approx(1.0)


def test_envelope_is_capped_at_half_the_note():
    osc = Oscillator("square", attack=1.0, release=1.0)
    a = osc.generate(100, 0.1, sample_rate=SR)
    assert len(a) == int(0.1 * SR)
    assert np.max(np.abs(a.data)) <= 1.0


def test_zero_frequency_and_zero_duration_give_silence():
    osc = Oscillator()
    rest = osc.generate(0.0, 0.25, sample_rate=SR)
    assert len(rest) == SR // 4 and not rest.data.any()
    assert len(osc.generate(440, 0.0, sample_rate=SR)) == 0


def test_repr():
    assert repr(Oscillator("tri", 0.1, 0.2)) == "Oscillator('tri', attack=0.1, release=0.2)"
