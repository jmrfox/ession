"""Tests for L-systems (ession/generators/lsystem.py)."""

import pytest

from ession import LSystem
from ession.generators.lsystem import MAJOR_SCALE
from ession.pitch import note_to_freq


def test_expand_algae_example():
    # Lindenmayer's original example: lengths follow the
    # Fibonacci numbers.
    algae = LSystem("A", {"A": "AB", "B": "A"})
    assert algae.expand(0) == "A"
    assert algae.expand(1) == "AB"
    assert algae.expand(2) == "ABA"
    assert algae.expand(3) == "ABAAB"
    assert algae.expand(4) == "ABAABABA"
    assert [len(algae.expand(n)) for n in range(8)] == [
        1, 2, 3, 5, 8, 13, 21, 34
    ]


def test_expand_rewrites_all_characters_at_once():
    # If B were rewritten after A in the same round, the
    # result would be "CC"; at once, it is "BC".
    assert LSystem("AB", {"A": "B", "B": "C"}).expand(1) == "BC"


def test_expand_respects_max_length():
    with pytest.raises(ValueError):
        LSystem("F", {"F": "FF"}).expand(20, max_length=1000)


def test_rule_keys_must_be_single_characters():
    with pytest.raises(ValueError):
        LSystem("F", {"FF": "F"})


def test_pitch_steps_chromatic():
    notes = LSystem("F+F+F--F-F", {}).generate_notes(0, start_pitch="C4")
    expected = ["C4", "C#4", "D4", "C4", "B3"]
    assert [n.frequency for n in notes] == pytest.approx(
        [note_to_freq(p) for p in expected]
    )


def test_pitch_steps_follow_scale_across_octaves():
    # Seven steps up the major scale is one octave higher;
    # one step down from the root is the B below.
    text = "F" + "+F" * 7 + "--------F"
    notes = LSystem(text, {}).generate_notes(
        0, start_pitch="C4", scale=MAJOR_SCALE
    )
    expected = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5", "B3"]
    assert [n.frequency for n in notes] == pytest.approx(
        [note_to_freq(p) for p in expected]
    )


def test_duration_rests_and_brackets():
    notes = LSystem("F*F[+/F.]F", {}).generate_notes(
        0, start_pitch=60, duration=0.5, duration_factor=2.0
    )
    assert [n.duration for n in notes] == [0.5, 1.0, 0.5, 0.5, 1.0]
    assert [n.is_rest for n in notes] == [False, False, False, True, False]
    # After "]" the pitch is back to middle C.
    assert notes[-1].frequency == pytest.approx(note_to_freq("C4"))
    assert notes[2].frequency == pytest.approx(note_to_freq("C#4"))


def test_unmatched_closing_bracket_raises():
    with pytest.raises(ValueError):
        LSystem("F]", {}).generate_notes(0)


def test_other_characters_are_ignored_and_max_notes_caps():
    system = LSystem("X", {"X": "F+X"})
    notes = system.generate_notes(5)
    assert len(notes) == 5  # "F+F+F+F+F+X": five notes
    assert len(system.generate_notes(5, max_notes=3)) == 3


def test_generate_audio_has_expected_length():
    # "FF" with 0.5-beat notes at 60 beats per minute is 1 second.
    audio = LSystem("F", {"F": "FF"}).generate_audio(
        1, duration=0.5, tempo=60, sample_rate=8000
    )
    assert abs(len(audio) - 8000) <= 8
    assert abs(audio.data).max() > 0
