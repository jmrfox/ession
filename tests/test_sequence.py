import numpy as np
import pytest

from ession import Note, Oscillator, Sequence, rest

from conftest import SR


def test_beats_are_converted_with_tempo():
    seq = Sequence([Note("A4", 1), Note("C4", 2)], tempo=120)
    assert seq.duration_beats == 3
    assert seq.duration_seconds == pytest.approx(1.5)  # 120 beats per minute = 0.5 s each
    assert len(seq.render(sample_rate=SR)) == int(1.5 * SR)


def test_use_seconds():
    seq = Sequence([Note("A4", 0.25), Note("C4", 0.5)], tempo=60, use_seconds=True)
    assert seq.duration_seconds == pytest.approx(0.75)
    assert len(seq.render(sample_rate=SR)) == int(0.75 * SR)


def test_rest_is_silent_and_notes_are_not():
    seq = Sequence([Note("A4", 1), rest(1)], tempo=60)
    data = seq.render(sample_rate=SR).data[:, 0]
    assert np.abs(data[:SR]).max() > 0.9
    assert not data[SR:].any()


def test_note_amplitude_is_used():
    seq = Sequence([Note("A4", 1, amplitude=0.25)], tempo=60)
    peak = np.abs(seq.render(sample_rate=SR).data).max()
    assert peak == pytest.approx(0.25, abs=1e-3)


def test_repeat():
    seq = Sequence([Note("A4", 0.5), Note("E5", 0.5)], tempo=60)
    once = seq.render(sample_rate=SR)
    thrice = seq.render(repeat=3, sample_rate=SR)
    assert len(thrice) == 3 * len(once)
    np.testing.assert_array_equal(thrice.data[len(once) : 2 * len(once)], once.data)


def test_custom_oscillator_is_used():
    flat = Oscillator(lambda p: np.ones_like(p), attack=0, release=0)
    seq = Sequence([Note(100, 1)], tempo=60, oscillator=flat)
    np.testing.assert_allclose(seq.render(sample_rate=SR).data, 1.0)


def test_empty_sequence_renders_empty_audio():
    assert len(Sequence([]).render(sample_rate=SR)) == 0


def test_repr():
    assert repr(Sequence([Note()], tempo=60)) == "Sequence(1 notes, 60 BPM, 1.00s)"


@pytest.mark.parametrize("tempo", [97, 120, 130, 174.3])
def test_rounding_does_not_add_up(tempo):
    """Each note used to lose up to one sample, so loops ran early."""
    rate = 44100
    flat = Oscillator(lambda p: np.ones_like(p), attack=0, release=0)
    notes = [Note(100, 0.25), rest(0.25)] * 8
    audio = Sequence(notes, tempo=tempo, oscillator=flat).render(30, sample_rate=rate)
    step = 60 / tempo / 4 * rate
    assert abs(len(audio) - 30 * 16 * step) <= 0.5
    starts = np.flatnonzero(np.diff(audio.data[:, 0], prepend=0) > 0)
    exact = np.arange(30 * 8) * 2 * step
    assert len(starts) == len(exact)
    assert np.abs(starts - exact).max() <= 0.5 + 1e-6


def test_layers_with_different_note_lengths_have_equal_length():
    fast = Sequence([Note("A4", 0.25)] * 64, tempo=130).render()
    slow = Sequence([Note("A2", 16)], tempo=130).render()
    assert len(fast) == len(slow)
