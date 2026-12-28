"""Tests for steady, loose and missing tempos, and for the project tempo.

The sources are made here in code, so the true beats are known.
"""

from functools import lru_cache

import numpy as np
import pytest
from test_looplab import SR, drone, drum_loop

from ession import Audio
from ession.looplab import cli
from ession.looplab.cutting import CutSettings, at_rate, cut, prepare
from ession.looplab.ordering import Grid, source_slots
from ession.looplab.render import step_samples
from ession.looplab.slicer import DEFAULT_TEMPO, SliceSettings, project_tempo, render
from ession.looplab.tempo import judge


def hits_at(moments, seconds, seed=0, sr=SR) -> Audio:
    """The same short drum at each moment (in seconds)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(0.1 * sr)) / sr
    x = np.zeros(int(seconds * sr))
    for moment in moments:
        sound = (np.sin(2 * np.pi * 120 * t) + rng.normal(0, 0.4, len(t))) * np.exp(-t / 0.03)
        a = int(moment * sr)
        x[a : a + len(t)] += 0.5 * sound[: len(x) - a]
    return Audio(x, sr)


@lru_cache
def drifting(first=100.0, last=125.0, beats=40):
    """A player who speeds up: a drum on every beat and every half beat."""
    lengths = 60 / np.linspace(first, last, beats)
    times = 0.2 + np.concatenate([[0], np.cumsum(lengths)])
    halves = (times[1:] + times[:-1]) / 2
    return hits_at(np.sort([*times, *halves]), times[-1] + 0.4), times


@lru_cache
def irregular(count=24, seconds=12.0):
    """Many strong hits at random times."""
    rng = np.random.default_rng(4)
    moments = 0.05 + np.sort(rng.uniform(0, seconds - 1, count)) + 0.02 * np.arange(count)
    return hits_at(moments, seconds)


# ── The judgement ───────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(6))
def test_regular_hits_are_trusted_and_random_hits_are_not(seed):
    rng = np.random.default_rng(seed)
    tempo = rng.uniform(70, 180)
    places = np.sort(rng.choice(np.arange(1, 40), 16, replace=False))
    steady = np.sort(np.append(0, places) * 15 / tempo + rng.normal(0, 0.003, 17))
    assert judge(steady, tempo).timing == "steady"
    assert judge(steady, tempo * 1.29).trusted is False  # a wrong estimate
    assert judge(np.sort(rng.uniform(0, 8, 17)), tempo).timing == "none"


def test_suggestions_for_the_three_kinds_of_source():
    steady = prepare(drum_loop(bpm=117, bars=4), "x.wav")
    assert steady.timing == "steady" and steady.tempo == pytest.approx(117, rel=0.01)
    assert prepare(drifting()[0], "x.wav").timing == "loose"
    none = prepare(irregular(), "x.wav")
    assert none.judgement.hits > 15  # many clear hits, and still no tempo
    assert none.timing == "none" and none.tempo is None
    assert "not fall on a regular grid" in none.tempo_origin
    assert prepare(drone(), "x.wav").judgement is None


def test_the_person_decides_against_the_suggestion():
    assert prepare(drum_loop(), "x 120 bpm.wav", timing="none").tempo is None
    forced = prepare(irregular(), "x.wav", timing="steady")
    assert forced.tempo == forced.judgement.tempo and "uncertain" in forced.tempo_origin
    assert prepare(irregular(), "x.wav", tempo=93).tempo == 93
    assert prepare(drone(), "x.wav", tempo=80, timing="steady").tempo == 80
    for bad in (dict(timing="steady"), dict(timing="loose"), dict(timing="x"), dict(tightness=2)):
        with pytest.raises(ValueError):
            prepare(drone(), "x.wav", **bad)


def test_project_tempo_is_typed_then_from_a_source_then_the_default():
    with_tempo, without = prepare(drum_loop(), "drums.wav", 120), prepare(drone(), "drone.wav")
    assert project_tempo(95, [without, with_tempo]) == (95, "set by hand")
    assert project_tempo(None, [without, with_tempo]) == (120, "from drums.wav")
    tempo, origin = project_tempo(None, [without])
    assert tempo == DEFAULT_TEMPO and "default" in origin


# ── Steady ──────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def late():
    """Hits 15 milliseconds after each beat of 120 BPM."""
    moments = 0.015 + 0.5 * np.arange(16)
    return prepare(hits_at(moments, 8), "late.wav", 120, timing="steady")


def starts(material, **settings):
    return np.array([p.start for p in cut(material, CutSettings(**settings)).pieces])


@pytest.mark.parametrize("division", (16, 4, 2, 1))
def test_cuts_lie_exactly_on_the_source_grid(late, division):
    found = starts(late, method="beats", division=division)
    assert np.allclose(np.diff(found), division * 0.125 * SR, atol=1)


def test_offset_moves_the_grid(late):
    plain = starts(late, method="beats", division=4)
    moved = starts(late, method="beats", division=4, offset=50)
    apart = np.array([np.abs(moved - p).min() for p in plain[1:]])
    assert np.allclose(apart, 0.05 * SR, atol=1)


def test_cuts_move_to_hits_as_far_as_wanted(late):
    line = starts(late, method="beats", division=4)[1:]
    half = starts(late, method="beats", division=4, snap=0.5)[1:]
    full = starts(late, method="beats", division=4, snap=1)[1:]
    near = starts(late, method="beats", division=4, snap=1, snap_reach=3)[1:]
    hits = starts(late, method="hits")
    assert all(np.abs(hits - f).min() <= 1 for f in full)
    assert np.allclose(half - line, (full - line) / 2, atol=1)
    assert np.abs(full - line).mean() > 0.005 * SR
    assert np.array_equal(near, line)  # the hits are out of reach


def test_the_source_tempo_can_be_enforced_on_other_cuts(late):
    lines = late.grid_lines(4)

    def distance(strength):
        found = starts(late, method="hits", division=4, enforce=strength)[1:]
        return np.mean([np.abs(lines - f).min() for f in found])

    free, half, full = distance(0), distance(0.5), distance(1)
    assert free > half > full and full <= 1


def test_a_shorter_loop_does_not_play_its_first_beat_twice():
    """The hits lie a little before the beats, as a cut often does."""
    moments = np.append(0, 0.5 * np.arange(1, 16) - 0.004)
    pieces = cut(prepare(hits_at(moments, 8), "x.wav", 120), CutSettings("hits"))
    for bars, count in ((1, 4), (2, 8), (4, 16), (8, 32)):
        assert len(render(pieces, SliceSettings(bars=bars)).events) == count


# ── Loose ───────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def loose():
    audio, beats = drifting()
    return prepare(audio, "player.wav", timing="loose"), beats * SR


def test_drifting_beats_are_tracked_one_by_one(loose):
    material, beats = loose
    away = np.array([np.abs(material.beats - b).min() for b in beats]) / SR
    assert np.mean(away < 0.02) > 0.9
    # One rigid grid at the best tempo loses the beat.
    rigid = prepare(material.audio, "player.wav", timing="steady").grid_lines(4)
    lost = np.array([np.abs(rigid - b).min() for b in beats]) / SR
    assert np.mean(lost < 0.02) < 0.5


def test_loose_cuts_follow_the_beats_and_their_drift(loose):
    material, beats = loose
    found = starts(material, method="beats", division=4)
    inner = found[(found > beats[2]) & (found < beats[-3])]
    assert np.mean([np.abs(beats - f).min() < 0.02 * SR for f in inner]) > 0.9
    lengths = np.diff(inner)
    assert lengths[:5].mean() > 1.1 * lengths[-5:].mean()  # the player speeds up


def test_tightness_makes_the_beats_more_even():
    # A player whose beats also lie up to about 20 milliseconds off.
    moments = 0.2 + 0.55 * np.arange(30) + np.random.default_rng(2).normal(0, 0.01, 30)
    audio = hits_at(moments, 17)

    def unevenness(tightness):
        beats = prepare(audio, "p.wav", timing="loose", tightness=tightness).beats
        return np.std(np.diff(beats[2:-2]))

    assert unevenness(1.0) < unevenness(0.5) < unevenness(0.0)


def test_drift_can_be_evened_out_or_kept(loose):
    material, _ = loose
    pieces = cut(material, CutSettings("beats", division=4))
    grid = Grid(step_samples(110, SR), 8)
    beat = 4 * grid.step

    def off_grid(even):
        at = np.array([s[0] for s in source_slots(pieces, grid, grid.length, even)])
        return np.abs(at / beat - np.arange(len(at))).mean()

    assert off_grid(1.0) < 0.01
    assert off_grid(0.0) > off_grid(0.5) > off_grid(1.0)
    # The average tempo is matched either way, so nothing runs away.
    assert source_slots(pieces, grid, grid.length, 0.0)[-1][0] > 0.9 * grid.length


def test_beats_survive_another_sample_rate(loose):
    pieces = cut(loose[0], CutSettings("beats", division=4))
    other = at_rate(pieces, 48000)
    ratio = 48000 / SR
    wanted = [p.start * ratio for p in pieces.pieces]
    assert np.allclose([p.start for p in other.pieces], wanted, atol=1)
    assert np.allclose(other.material.beats, loose[0].beats * ratio)


# ── None ────────────────────────────────────────────────────────


@pytest.mark.parametrize("make", (irregular, drum_loop))
def test_without_a_tempo_nothing_assumes_a_beat(make):
    material = prepare(make(), "sound 120 bpm.wav", timing="none")
    asked = cut(material, CutSettings("beats"))
    hits = cut(material, CutSettings("hits"))
    assert [p.start for p in asked.pieces] == [p.start for p in hits.pieces]
    assert "no tempo" in asked.notes[0]
    enforced = cut(material, CutSettings("hits", enforce=1))
    assert [p.start for p in enforced.pieces] == [p.start for p in hits.pieces]
    for method in ("hits", "loudness", "grains"):
        assert len(cut(material, CutSettings(method))) > 4


def test_pieces_without_a_tempo_are_put_on_the_project_grid():
    material = prepare(irregular(), "x.wav", timing="none")
    pieces = cut(material, CutSettings("hits"))
    for tempo in (75, 160):
        settings = SliceSettings(tempo=tempo, bars=4)
        loop = render(pieces, settings)
        step = step_samples(tempo, SR)
        assert all(e.start % step == 0 for e in loop.events)
        assert len({e.start for e in loop.events}) == len(loop.events)
        settings.order.even = 0.0
        free = [e.start for e in render(pieces, settings).events]
        own = [p.start - pieces.pieces[0].start for p in pieces.pieces]
        count = min(len(free), len(own))
        # The recording is neither faster nor slower, whatever the project tempo is.
        assert np.allclose(free[:count], own[:count], atol=1)


def test_command_line_has_the_three_timings(tmp_path, caplog):
    caplog.set_level("INFO")
    source = str(drum_loop().write(tmp_path / "break.wav"))
    for timing, words in (
        ("steady", "steady, "), ("loose", "tracked beats"), ("none", "chosen by hand"),
    ):
        caplog.clear()
        assert cli.main([source, "--timing", timing, "--out", str(tmp_path / timing),
                         "--variations", "1"]) == 0
        assert words in caplog.text and "Project tempo" in caplog.text


def test_listening_page_names_the_project_tempo_and_its_origin(tmp_path):
    file = drum_loop().write(tmp_path / "loop.wav")
    assert cli.main([str(file), "--tempo", "90", "--variations", "1", "--out", str(tmp_path / "o")]) == 0
    assert "90.00 BPM (set by hand)" in (tmp_path / "o" / "index.html").read_text(encoding="utf-8")
