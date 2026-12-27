import pytest

from ession.pitch import midi_to_freq, note_to_freq, note_to_midi, parse_pitch


@pytest.mark.parametrize(
    "name, midi",
    [
        ("A4", 69),
        ("C4", 60),
        ("C-1", 0),
        ("G9", 127),
        ("C#4", 61),
        ("Db4", 61),
        ("C♯4", 61),
        ("D♭4", 61),
        ("Cb4", 59),  # C flat is the same key as B3
        ("B#3", 60),  # B sharp is the same key as C4
        ("a4", 69),  # the letter may be lower case
        ("  A4 ", 69),  # surrounding spaces are ignored
        ("bb3", 58),  # lower-case "b" letter followed by a flat sign
    ],
)
def test_note_to_midi(name, midi):
    assert note_to_midi(name) == midi


@pytest.mark.parametrize("bad", ["", "A", "H4", "A#", "Ax", "4A"])
def test_note_to_midi_rejects_bad_names(bad):
    with pytest.raises(ValueError):
        note_to_midi(bad)


def test_midi_to_freq_reference_points():
    assert midi_to_freq(69) == pytest.approx(440.0)
    assert midi_to_freq(81) == pytest.approx(880.0)  # one octave up doubles
    assert midi_to_freq(57) == pytest.approx(220.0)  # one octave down halves
    assert midi_to_freq(60) == pytest.approx(261.6256, abs=1e-4)


def test_each_semitone_multiplies_frequency_by_twelfth_root_of_two():
    ratio = midi_to_freq(61) / midi_to_freq(60)
    assert ratio == pytest.approx(2 ** (1 / 12))


def test_note_to_freq():
    assert note_to_freq("A4") == pytest.approx(440.0)
    assert note_to_freq("A3") == pytest.approx(220.0)


def test_parse_pitch_accepts_numbers_and_names():
    assert parse_pitch(440) == 440.0
    assert isinstance(parse_pitch(440), float)
    assert parse_pitch(0) == 0.0
    assert parse_pitch("A5") == pytest.approx(880.0)


def test_parse_pitch_accepts_none_as_a_rest():
    assert parse_pitch(None) == 0.0
