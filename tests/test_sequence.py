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
