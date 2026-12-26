import pytest

from ession import Note, rest


def test_defaults():
    n = Note()
    assert (n.pitch, n.duration, n.amplitude) == (440.0, 1.0, 1.0)


def test_frequency_from_name_and_number():
    assert Note("A4").frequency == pytest.approx(440.0)
    assert Note(330).frequency == 330.0


@pytest.mark.parametrize("pitch", [None, 0, 0.0])
def test_rests(pitch):
    n = Note(pitch)
    assert n.is_rest
    assert n.frequency == 0.0
    assert "rest" in repr(n)


def test_rest_helper():
    r = rest(2)
    assert r.is_rest
    assert r.duration == 2


def test_sounding_note_is_not_rest():
    assert not Note("C4").is_rest
    assert repr(Note("C4", 0.5, 0.8)) == "Note(C4, dur=0.5, amp=0.8)"
