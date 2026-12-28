"""Tests of the circular tools, the imprint methods and the measured resonators."""

import numpy as np
import pytest

from ession import Audio
from ession.circular import (
    add_wrapped, as_loop, convolve_loop, from_spectra, smooth, spectra, without_rumble,
)
from ession.imprint import (
    band_curves, common_spectrum, convolve_hits, evened, rebuild, transfer_envelope, vocode,
)
from ession.resonance import Modes, Strike, find_modes, play, strike

SR = 8000
N = 8000


def loop(data, rate=SR):
    return Audio(np.asarray(data, dtype=float), rate, 32).to_stereo()


def noise(seed=0, n=N):
    return np.random.default_rng(seed).normal(0, 0.1, n)


def tone(frequency, n=N, rate=SR):
    return np.sin(2 * np.pi * frequency * np.arange(n) / rate)


def pulses(n=N, every=2000, decay=200):
    """A loop of short bursts of noise."""
    return noise(5, n) * np.exp(-(np.arange(n) % every) / decay)


def loudness(data, blocks=40):
    return np.sqrt((data.reshape(blocks, -1) ** 2).mean(axis=1))


def share(audio, low, high):
    """The part of the energy between two frequencies."""
    power = np.abs(np.fft.rfft(audio.data[:, 0])) ** 2
    lines = np.fft.rfftfreq(len(audio), 1 / audio.sample_rate)
    return power[(lines >= low) & (lines < high)].sum() / power.sum()


# ── Loops ────────────────────────────────────────────────────────


@pytest.mark.parametrize("rate", [6000, 8000, 11025])
@pytest.mark.parametrize("seconds", [0.7, 2.0, 5.3])
def test_as_loop_has_the_exact_length_and_no_jump(rate, seconds):
    source = Audio(tone(97.3, 3 * rate, rate), rate)
    out = as_loop(source, seconds, SR)
    assert out.data.shape == (round(seconds * SR), 2)
    assert out.sample_rate == SR
    x = out.data[:, 0]
    steepest = 2 * np.pi * 97.3 / SR
    assert abs(x[0] - x[-1]) < 1.6 * steepest


def test_as_loop_fits_a_whole_loop_by_changing_its_speed():
    source = Audio(tone(100, 6000, 6000), 6000)  # 1 second, 100 cycles
    out = as_loop(source, 1.9, SR, whole=True)  # two repetitions in 1.9 seconds
    expected = np.sin(2 * np.pi * 200 / 1.9 * np.arange(round(1.9 * SR)) / SR)
    assert np.allclose(out.data[:, 0], expected, atol=1e-6)


def test_as_loop_refuses_a_start_outside_the_recording():
    with pytest.raises(ValueError, match="outside"):
        as_loop(Audio(noise(), SR), 1, SR, start=5)
    with pytest.raises(ValueError, match="longer than 0"):
        as_loop(Audio(noise(), SR), 0, SR)


@pytest.mark.parametrize("n", [8000, 7919, 5001])
def test_the_short_time_spectrum_can_be_undone(n):
    data = loop(noise(n=n)).data
    assert np.allclose(from_spectra(spectra(data, 512, 128), n, 512, 128), data, atol=1e-6)


def test_convolution_and_adding_wrap_around():
    x = np.zeros((10, 2))
    x[8] = 1
    out = convolve_loop(x, np.array([[1.0, 1], [2, 2], [3, 3]]))
    assert np.allclose(out[:, 0], [3, 0, 0, 0, 0, 0, 0, 0, 1, 2])
    y = np.zeros((4, 1))
    add_wrapped(y, np.ones((10, 1)), 3)  # longer than the loop itself
    assert y[:, 0].tolist() == [3, 2, 2, 3]


def test_removing_rumble_keeps_what_can_be_heard():
    heard = tone(200)
    out = without_rumble(loop(heard - 0.2 + tone(5)))
    assert np.allclose(out.data[:, 0], heard, atol=1e-3)


def test_smoothing_keeps_the_mean():
    x = np.abs(noise())
    assert smooth(x, 50).mean() == pytest.approx(x.mean())
    assert smooth(x, 50).std() < 0.2 * x.std()


# ── Imprint ──────────────────────────────────────────────────────

METHODS = [vocode, transfer_envelope, common_spectrum]


def test_band_curves_add_up_to_one():
    curves = band_curves(np.linspace(0, 4000, 500), 12, 60, 3500)
    assert np.allclose(curves.sum(axis=0), 1)


@pytest.mark.parametrize("method", METHODS)
def test_an_imprint_follows_the_loudness_of_the_modulator(method):
    carrier, modulator = loop(noise(1)), loop(pulses())
    out = method(carrier, modulator)
    found = np.corrcoef(loudness(out.data[:, 0]), loudness(modulator.data[:, 0]))[0, 1]
    before = np.corrcoef(loudness(carrier.data[:, 0]), loudness(modulator.data[:, 0]))[0, 1]
    assert found > 0.8 > 0.5 > before


@pytest.mark.parametrize("method", METHODS)
def test_an_imprint_takes_the_tone_colour_of_the_modulator(method):
    low = loop(tone(300) + 0.01 * noise(2))
    high = loop(tone(2500) + 0.01 * noise(2))
    carrier = loop(noise(1))
    assert share(method(carrier, low), 0, 1000) > 0.8
    assert share(method(carrier, high), 2000, 3000) > 0.8


@pytest.mark.parametrize("method", METHODS)
def test_an_imprint_treats_the_loop_as_a_circle(method):
    """Turning both inputs by the same time only turns the result."""
    a, b, turn = noise(1), pulses(), 2560
    out = method(loop(a), loop(b)).data
    turned = method(loop(np.roll(a, turn)), loop(np.roll(b, turn))).data
    error = np.sqrt(np.mean((np.roll(out, turn, axis=0) - turned) ** 2))
    assert error < 0.1 * np.sqrt(np.mean(out**2))


@pytest.mark.parametrize("method", METHODS)
def test_an_imprint_survives_silence_and_refuses_unequal_loops(method):
    silent = loop(np.zeros(N))
    assert np.isfinite(method(loop(noise()), silent).data).all()
    assert np.isfinite(method(silent, loop(noise())).data).all()
    with pytest.raises(ValueError, match="same length"):
        method(loop(noise()), loop(noise(n=N // 2)))


def test_shifted_bands_let_low_sounds_open_high_ones():
    kick = loop(tone(100))
    assert share(vocode(loop(noise(1)), kick, bands=16, high=3500), 0, 300) > 0.8
    assert share(vocode(loop(noise(1)), kick, bands=16, high=3500, shift=8), 400, 2000) > 0.8


def test_the_settings_of_an_imprint_are_checked():
    a = loop(noise())
    with pytest.raises(ValueError, match="flatten"):
        vocode(a, a, flatten=2)
    with pytest.raises(ValueError, match="balance"):
        common_spectrum(a, a, balance=-1)
    with pytest.raises(ValueError, match="bands"):
        vocode(a, a, bands=1)
    with pytest.raises(ValueError, match="detail"):
        transfer_envelope(a, a, detail=1)


def test_hits_ring_through_their_own_pieces():
    hits = np.zeros(N)
    hits[[1000, 5000]] = 1
    pieces = [Audio(tone(400, 2000), SR), Audio(tone(1500, 2000), SR)]
    out = convolve_hits(loop(hits), [1000, 5000], pieces, decay=0.3, flatten=0)
    first = Audio(out.data[1000:3000], SR)
    second = Audio(out.data[5000:7000], SR)
    assert share(first, 300, 500) > 0.9
    assert share(second, 1400, 1600) > 0.9
    assert np.abs(out.data[:900]).max() < 0.01 * np.abs(out.data).max()


def test_hits_need_pieces_with_the_same_rate():
    with pytest.raises(ValueError, match="sample rate"):
        convolve_hits(loop(noise()), [0], [Audio(noise(), 4000)])
    with pytest.raises(ValueError, match="At least one"):
        convolve_hits(loop(noise()), [0], [])


def test_evening_out_keeps_the_timing_and_the_level():
    dull = np.convolve(pulses(), np.ones(20) / 20, mode="same")
    out = evened(loop(dull))
    assert share(loop(dull), 1500, 4000) < 0.05
    assert share(out, 1500, 4000) > 0.3
    assert np.std(out.data) == pytest.approx(np.std(dull), rel=0.05)
    assert np.corrcoef(loudness(out.data[:, 0]), loudness(dull))[0, 1] > 0.9
    assert np.allclose(evened(loop(dull), 0).data, loop(dull).data)


def test_rebuilding_chooses_the_moments_that_fit():
    target = loop(np.concatenate([tone(300, 4000), tone(1200, 4000)]))
    material = Audio(np.concatenate([tone(1210, 6000), tone(2500, 6000), tone(305, 6000)]), SR)
    out = rebuild(target, material, frame=0.064)
    assert out.data.shape == target.data.shape
    assert share(Audio(out.data[500:3500], SR), 250, 350) > 0.9
    assert share(Audio(out.data[4500:7500], SR), 1100, 1300) > 0.9
    assert share(out, 2300, 2700) < 0.01


# ── Resonance ────────────────────────────────────────────────────


def ringing(modes, seconds=2.0, rate=SR):
    return Audio(modes.response(rate, seconds), rate)


KNOWN = Modes(
    np.array([110.0, 317.0, 325.0, 1210.0, 2777.0]), np.array([3.0, 1.5, 2.0, 0.8, 0.4]),
    np.array([1.0, 0.5, 0.4, 0.3, 0.3], dtype=complex),
)


@pytest.mark.parametrize("rate", [8000, 11025])
def test_known_modes_are_found(rate):
    sound = ringing(KNOWN, rate=rate)
    sound.data += np.random.default_rng(1).normal(0, 1e-4, sound.data.shape)
    found = find_modes(sound, seconds=1.5, count=5)
    assert np.allclose(found.frequencies, KNOWN.frequencies, atol=0.5)
    assert np.allclose(found.decays, KNOWN.decays, rtol=0.1)
    assert np.allclose(np.abs(found.amplitudes), np.abs(KNOWN.amplitudes), rtol=0.15)


def test_a_held_tone_gets_the_longest_fading_time():
    found = find_modes(Audio(tone(440, 16000), SR), count=1, longest=5)
    assert found.frequencies[0] == pytest.approx(440, abs=0.1)
    assert found.decays[0] == pytest.approx(5, rel=0.2)


def test_modes_need_sound():
    with pytest.raises(ValueError, match="silent"):
        find_modes(Audio(np.zeros(SR), SR))
    with pytest.raises(ValueError, match="0.1 seconds"):
        find_modes(Audio(noise(n=100), SR))


def test_tuning_keeps_the_ratios_and_can_make_them_harmonic():
    moved = KNOWN.tuned(55)
    assert KNOWN.root == 110
    assert np.allclose(moved.frequencies, KNOWN.frequencies / 2)
    ratios = KNOWN.tuned(55, harmonic=1).frequencies / 55
    assert np.allclose(ratios, np.round(ratios))
    with pytest.raises(ValueError, match="more than 0"):
        KNOWN.tuned(0)


def test_shaping_changes_length_and_brightness():
    short = KNOWN.shaped(decay=0.5, longest=0.6)
    assert short.decays.max() == 0.6 and short.decays[-1] == pytest.approx(0.2)
    bright = np.abs(KNOWN.shaped(tilt=6.02).amplitudes / KNOWN.amplitudes)
    assert bright[-1] == pytest.approx(2777 / 110)
    assert np.allclose(np.abs(KNOWN.shaped(even=1).amplitudes), 1)


def test_a_struck_bank_rings_at_its_modes_and_after_the_hit():
    hits = np.zeros(N)
    hits[2000] = 1
    out = strike(loop(hits), KNOWN.shaped(longest=0.3))
    assert out.data.shape == (N, 2)
    assert share(out, 80, 140) + share(out, 280, 360) > 0.8
    level = loudness(out.data[:, 0])
    assert level[10] > 20 * level[9]


def test_a_note_may_ring_over_the_end_of_the_loop():
    exciter = Audio(np.r_[1.0, np.zeros(99)], SR)
    out = play([Strike(0.9, 0.3, KNOWN, exciter)], 1.0, SR)
    assert out.data.shape == (SR, 2)
    level = loudness(out.data[:, 0])
    assert level[:8].min() > 0.05  # the first 0.2 seconds
    assert level[12:35].max() < 1e-9
    assert np.abs(out.data[0] - out.data[-1]).max() < 0.5


def test_every_note_has_the_same_level():
    exciter = Audio(noise(n=400), SR)
    out = play([Strike(i * 0.5, 0.45, KNOWN.tuned(f), exciter) for i, f in enumerate([55, 220])],
               1.0, SR, width=0)
    first, second = out.data[:4000], out.data[4000:]
    assert np.std(first) == pytest.approx(np.std(second), rel=0.05)
