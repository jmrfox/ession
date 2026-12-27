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


def test_pitches_stay_in_range_by_octaves():
    # "F+F" climbs one semitone per "+"; after 8 rounds the
    # last note is 255 semitones above C4, far above hearing.
    notes = LSystem("F", {"F": "F+F"}).generate_notes(8, start_pitch="C4")
    freqs = [n.frequency for n in notes]
    assert min(freqs) >= note_to_freq("A0") - 1e-9
    assert max(freqs) <= note_to_freq("C8") + 1e-9
    # Folding keeps the note name: 255 semitones above C4
    # is a D#, and the folded note is a D# too.
    top = LSystem("F" + "+" * 255 + "F", {}).generate_notes(
        0, start_pitch="C4"
    )[-1]
    assert top.frequency == pytest.approx(note_to_freq("D#7"))
    # With no limit the climb is kept.
    free = LSystem("F" + "+" * 60 + "F", {}).generate_notes(
        0, start_pitch="C4", pitch_range=None
    )[-1]
    assert free.frequency == pytest.approx(note_to_freq("C9"))


def test_durations_stay_in_range():
    notes = LSystem("F" + "/" * 2000 + "F" + "*" * 4000 + "F", {}).generate_notes(
        0, duration=0.5
    )
    assert [n.duration for n in notes] == [0.5, 1 / 32, 16.0]
    with pytest.raises(ValueError):
        LSystem("F", {}).generate_notes(0, pitch_range=(60, 65))
    with pytest.raises(ValueError):
        LSystem("F", {}).generate_notes(0, duration_factor=0)


def test_expand_refuses_before_building_oversized_text():
    import tracemalloc

    system = LSystem("F" * 1000, {"F": "F" * 100_000})
    tracemalloc.start()
    try:
        with pytest.raises(ValueError):
            system.expand(1, max_length=1_000_000)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # Building the text would take about 100 MB.
    assert peak < 10_000_000
    # A text exactly at the limit is allowed.
    assert len(LSystem("F", {"F": "FF"}).expand(3, max_length=8)) == 8


def test_max_notes_does_not_limit_text_growth():
    """As the README and docs/ say: only fewer rounds avoid this error."""
    system = LSystem("F", {"F": "F+F-F"})
    with pytest.raises(ValueError, match="fewer iterations"):
        system.generate_notes(15, max_notes=5)
