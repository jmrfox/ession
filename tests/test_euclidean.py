"""Tests for Euclidean rhythms (ession/generators/euclidean.py)."""

import pytest

from ession import EuclideanRhythm
from ession.generators import bjorklund


def as_text(pattern):
    return "".join("x" if b else "." for b in pattern)


# Known patterns from Toussaint (2005), "The Euclidean
# algorithm generates traditional musical rhythms".
# (Toussaint prints 4 over 7 as "x.xx.x.", a rotation of
# the algorithm's own output, so it is left out here.)
@pytest.mark.parametrize(
    "pulses, steps, expected",
    [
        (1, 4, "x..."),
        (2, 5, "x.x.."),
        (2, 3, "x.x"),
        (3, 4, "x.xx"),
        (5, 6, "x.xxxx"),
        (7, 8, "x.xxxxxx"),
        (5, 7, "x.xx.xx"),
        (7, 12, "x.xx.x.xx.x."),
        (9, 16, "x.xx.x.x.xx.x.x."),
        (13, 24, "x.xx.x.x.x.x.xx.x.x.x.x."),
        (3, 8, "x..x..x."),
        (4, 9, "x.x.x.x.."),
        (5, 8, "x.xx.xx."),
        (5, 12, "x..x.x..x.x."),
        (7, 16, "x..x.x.x..x.x.x."),
        (0, 5, "....."),
        (6, 6, "xxxxxx"),
    ],
)
def test_bjorklund_known_patterns(pulses, steps, expected):
    assert as_text(bjorklund(pulses, steps)) == expected


@pytest.mark.parametrize("steps", range(1, 25))
def test_bjorklund_counts_and_even_spacing(steps):
    for pulses in range(1, steps + 1):
        pattern = bjorklund(pulses, steps)
        assert len(pattern) == steps
        assert sum(pattern) == pulses
        assert pattern[0] is True
        # "As even as possible": the gaps between beats
        # (going round the cycle) differ by at most one step.
        hits = [i for i, b in enumerate(pattern) if b]
        gaps = [
            (hits[(k + 1) % pulses] - hits[k]) % steps or steps
            for k in range(pulses)
        ]
        assert max(gaps) - min(gaps) <= 1


@pytest.mark.parametrize("pulses, steps", [(-1, 4), (5, 4), (0, 0)])
def test_bjorklund_rejects_bad_input(pulses, steps):
    with pytest.raises(ValueError):
        bjorklund(pulses, steps)


def test_rotation_shifts_left():
    assert str(EuclideanRhythm(3, 8)) == "x..x..x."
    assert str(EuclideanRhythm(3, 8, rotation=1)) == "..x..x.x"
    assert str(EuclideanRhythm(3, 8, rotation=-1)) == ".x..x..x"
    assert str(EuclideanRhythm(3, 8, rotation=8)) == "x..x..x."


def test_generate_notes_maps_beats_and_rests():
    notes = EuclideanRhythm(3, 8).generate_notes(
        cycles=2, pitch="A4", step_duration=0.5, amplitude=0.7
    )
    assert len(notes) == 16
    assert all(n.duration == 0.5 for n in notes)
    beats = [not n.is_rest for n in notes]
    assert as_text(beats) == "x..x..x." * 2
    for n in notes:
        if not n.is_rest:
            assert n.frequency == pytest.approx(440.0)
            assert n.amplitude == 0.7


def test_generate_notes_cycles_pitch_list_over_beats():
    notes = EuclideanRhythm(3, 8).generate_notes(
        cycles=2, pitch=["C4", "E4"]
    )
    played = [n.pitch for n in notes if not n.is_rest]
    assert played == ["C4", "E4", "C4", "E4", "C4", "E4"]


def test_generate_audio_has_expected_length():
    # 8 steps of 0.25 beats at 120 beats per minute is 1 second.
    audio = EuclideanRhythm(3, 8).generate_audio(
        tempo=120, sample_rate=8000
    )
    assert audio.sample_rate == 8000
    assert abs(len(audio) - 8000) <= 8
    assert abs(audio.data).max() > 0
