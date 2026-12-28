"""Tests for the slicer: cutting, ordering and treating one recording.

The sources are made here in code, so that the right answers are known.
"""

import json

import numpy as np
import pytest
import soundfile as sf
from test_looplab import SR, drone, drum_loop

from ession import Audio
from ession.looplab import cli
from ession.looplab.cutting import (
    CUTS,
    CutSettings,
    cut,
    find_hits,
    prepare,
    tempo_in_name,
)
from ession.looplab.ordering import (
    ORDERS,
    RHYTHMS,
    Chooser,
    Grid,
    OrderSettings,
    arrange,
    parse_rule,
)
from ession.looplab.pitch_track import find_key, move_in_key, note_name, steady_pitch, track_pitch
from ession.looplab.render import PEAK, step_samples
from ession.looplab.slice_output import write_slices
from ession.looplab.slicer import (
    COMPARE,
    PRESETS,
    SliceSettings,
    cut_for,
    make_slices,
    preset_settings,
    render,
)
from ession.looplab.treatment import EFFECTS, FITS, TreatSettings, draw, treat

NOTES = (33, 36, 40, 33, 38, 45, 40, 36)


def bass_line(notes=NOTES, seconds=0.5, sr=SR) -> Audio:
    """Notes with three overtones, each fading out."""
    t = np.arange(int(seconds * sr)) / sr
    envelope = np.minimum(t / 0.005, 1) * np.exp(-t / 0.4) * np.minimum((seconds - t) / 0.01, 1)
    tones = [
        sum(np.sin(2 * np.pi * k * 440 * 2 ** ((n - 69) / 12) * t) / k for k in (1, 2, 3)) * envelope
        for n in notes
    ]
    return Audio(np.concatenate(tones) * 0.4, sr)


def one_shot(sr=SR) -> Audio:
    t = np.arange(int(0.8 * sr)) / sr
    return Audio(np.tanh(4 * np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.2)) * 0.8, sr)


def noise_bursts(sr=SR) -> Audio:
    rng = np.random.default_rng(3)
    x = np.diff(rng.normal(0, 0.1, 4 * sr + 1))
    return Audio(x * (1 + np.sin(2 * np.pi * 0.5 * np.arange(4 * sr) / sr)), sr)


SOURCES = (drum_loop, bass_line, one_shot, noise_bursts, drone)


@pytest.fixture(scope="module")
def drums():
    return prepare(drum_loop(), "drums.wav", tempo=120)


@pytest.fixture(scope="module")
def bass():
    return prepare(bass_line(), "bass.wav", tempo=120)


# ── Preparing ───────────────────────────────────────────────────


@pytest.mark.parametrize("name, tempo", [
    ("785878__looplicator__100-bpm-industrial-drum-loop.wav", 100),
    ("break 92.5bpm.wav", 92.5), ("BPM_test.wav", None), ("20-bpm.wav", None),
    ("626049__kicks-26.wav", None),
])
def test_tempo_in_name(name, tempo):
    assert tempo_in_name(name) == tempo


def test_prepare_uses_hand_then_name_then_estimate():
    audio = drum_loop()
    assert prepare(audio, "x 100 bpm.wav", 90).tempo == 90
    assert prepare(audio, "x 100 bpm.wav").tempo == 100
    estimate = prepare(audio, "x.wav")
    assert estimate.tempo_origin == "measured"
    assert min(abs(estimate.tempo / 120 - r) for r in (0.5, 1, 2)) < 0.02
    assert prepare(one_shot(), "kick.wav").tempo is None
    assert prepare(drone(), "drone.wav").tempo is None


def test_prepare_takes_a_part_and_explains_bad_input():
    part = prepare(drum_loop(), tempo=120, start=1.0, end=2.0)
    assert len(part.audio) == SR
    for bad in (dict(start=5), dict(start=-1), dict(tempo=20), dict(start=1, end=1.01)):
        with pytest.raises(ValueError):
            prepare(drum_loop(), **bad)
    with pytest.raises(ValueError, match="silent"):
        prepare(Audio(np.zeros(SR), SR))
    with pytest.raises(ValueError, match="damaged"):
        prepare(Audio(np.full(SR, np.nan), SR))


# ── Cutting ─────────────────────────────────────────────────────


def test_every_hit_is_found_once_and_keeps_its_tail(drums):
    hits = find_hits(drums, 0.5, 60)
    expected = np.arange(16) * 0.25 * SR
    assert len(hits) == 16
    # A cut lies just before its hit: at most 10 ms early, never after it.
    early = expected - hits
    assert np.all(early >= 0) and np.all(early < 0.01 * SR)
    pieces = cut(drums, CutSettings("hits")).pieces
    assert [p.end for p in pieces[:-1]] == [p.start for p in pieces[1:]]


def test_a_single_hit_and_a_drone_are_not_cut_at_random():
    assert len(cut(prepare(one_shot()), CutSettings("hits"))) == 1
    held = cut(prepare(drone()), CutSettings("hits"))
    assert len(held) == 1 and "Only one piece" in held.notes[0]


def test_beat_and_equal_cuts(drums):
    beats = cut(drums, CutSettings("beats", division=4))
    assert [p.length for p in beats.pieces] == [SR // 2] * 8
    assert len(cut(drums, CutSettings("equal", count=7))) == 7


def test_equal_energy_cuts_loud_parts_more_finely():
    pieces = cut(prepare(one_shot()), CutSettings("energy", count=6)).pieces
    lengths = [p.length for p in pieces]
    assert len(pieces) == 6
    assert lengths[-1] == max(lengths) and lengths[0] < lengths[-1] / 2
    mono = one_shot().data[:, 0]
    energy = [np.sum(mono[p.start : p.end] ** 2) for p in pieces]
    assert max(energy) / min(energy) < 1.2


def test_loudness_cuts_follow_the_level():
    t = np.arange(SR) / SR
    steps = np.where(t < 0.3, 0.5, np.where(t < 0.6, 0.05, 0.4)) * np.sin(2 * np.pi * 200 * t)
    pieces = cut(prepare(Audio(steps, SR)), CutSettings("loudness")).pieces
    assert [p.start / SR for p in pieces] == pytest.approx([0, 0.3, 0.6], abs=0.02)


def test_grains(drums):
    settings = CutSettings("grains", grain_ms=50, grain_count=20, grain_scatter=1)
    first, again, other = (cut(drums, settings, seed) for seed in (1, 1, 2))
    starts = [[p.start for p in s.pieces] for s in (first, again, other)]
    assert starts[0] == starts[1] != starts[2]
    assert {p.length for p in first.pieces} == {int(0.05 * SR)}


def test_notes_are_cut_at_the_notes(bass):
    pieces = cut(bass, CutSettings("notes", shortest=100))
    assert [round(p.pitch) for p in pieces.pieces] == list(NOTES)
    assert [p.start / SR for p in pieces.pieces] == pytest.approx(np.arange(8) * 0.5, abs=0.02)
    assert pieces.notes == []


def test_pieces_in_order_give_back_the_source(drums):
    for method in ("hits", "beats", "equal"):
        pieces = cut(drums, CutSettings(method))
        edge = pieces.fade
        joined = np.zeros((len(drums.audio) + edge, 2))
        for p in pieces.pieces:
            sound = pieces.sound(p.number)
            joined[p.start : p.start + len(sound)] += sound
        joined = joined[edge:]
        inside = slice(0, len(drums.audio) - edge)
        assert np.allclose(joined[inside], drums.audio.data[inside], atol=1e-12)


def test_whole_sound_is_an_extra_piece():
    pieces = cut(prepare(one_shot()), CutSettings("energy", count=4, whole=True))
    assert len(pieces) == 5
    assert [p.extra for p in pieces.pieces] == [False] * 4 + [True]


# ── Pitch and key ───────────────────────────────────────────────


@pytest.mark.parametrize("midi", (28.0, 33.3, 45.0, 57.5, 69.0, 81.0))
def test_pitch_of_a_tone(midi):
    t = np.arange(SR) / SR
    hz = 440 * 2 ** ((midi - 69) / 12)
    tone = sum(np.sin(2 * np.pi * k * hz * t) / k for k in (1, 2, 3))
    track = track_pitch(tone, SR)
    pitch, clarity = steady_pitch(*track.within(0.1, 0.9))
    assert pitch == pytest.approx(midi, abs=0.1) and clarity > 0.9


def test_noise_has_no_pitch():
    noise = np.random.default_rng(0).normal(0, 0.3, SR)
    pitch, clarity = steady_pitch(*track_pitch(noise, SR).within(0, 1))
    assert pitch is None and clarity < 0.5


def test_failed_pitches_are_reported():
    pieces = cut(prepare(noise_bursts()), CutSettings("notes"))
    assert "No clear pitch was found" in " ".join(pieces.notes)


def test_key_and_moves():
    assert find_key([33, 35, 36, 38, 40, 41, 43, 45], [2, 1, 1, 1, 2, 1, 1, 2]) == (9, "minor")
    assert find_key([33, 40], [1, 1]) is None
    assert note_name(45.2) == "A2"
    assert move_in_key(45.0, 1, 9, "minor") == 2  # A to B
    assert move_in_key(45.0, -1, 9, "minor") == -2  # A to G
    assert move_in_key(46.2, 0, 9, "minor") == pytest.approx(0.8)  # to B


# ── Ordering ────────────────────────────────────────────────────


def ordered(material, order, cutting=None, bars=2, excluded=frozenset(), **more):
    pieces = cut(material, cutting or CutSettings("hits"))
    grid = Grid(step_samples(120, SR), bars)
    return pieces, grid, arrange(pieces, pieces, order, grid, excluded, **more)


def test_no_change_keeps_the_original_order(drums):
    pieces, _, events = ordered(drums, OrderSettings("original"))
    assert [e.piece for e in events] == [p.number for p in pieces.pieces]


def test_more_change_only_adds_changes(drums):
    changed = []
    for change in (0, 0.3, 0.6, 1):
        _, _, events = ordered(drums, OrderSettings("original", change=change), seed=4)
        changed.append({i for i, e in enumerate(events) if e.piece != i})
    assert changed[0] == set() and len(changed[-1]) == 16
    assert all(a <= b for a, b in zip(changed, changed[1:]))


# Every order and every rhythm. Orders with a pattern of their own ignore the rhythm.
@pytest.mark.parametrize("method, rhythm", [
    *((m, "source") for m in ORDERS), *(("shuffle", r) for r in RHYTHMS if r != "source"),
])
def test_every_order_fills_the_loop_and_repeats_with_its_seed(drums, method, rhythm):
    settings = OrderSettings(method, rhythm=rhythm, change=0.3, voices=2, phrase=1, evolve=0.3)
    pieces, grid, events = ordered(drums, settings, bars=3, seed=5)
    assert events == ordered(drums, settings, bars=3, seed=5)[2]
    assert events != ordered(drums, settings, bars=3, seed=6)[2]
    assert len(events) > 5
    for e in events:
        assert 0 <= e.start < grid.length and 0 < e.length <= grid.length - e.start + 1
        assert 0 <= e.piece < len(pieces)


@pytest.mark.parametrize("method", ORDERS)
def test_excluded_pieces_never_play(drums, method):
    excluded = frozenset({0, 3, 4, 9})
    settings = OrderSettings(method, change=0.5, evolve=0.5, phrase=1)
    _, _, events = ordered(drums, settings, bars=4, excluded=excluded)
    assert events and not excluded & {e.piece for e in events}


def test_excluding_everything_is_explained(drums):
    with pytest.raises(ValueError, match="Every piece is excluded"):
        ordered(drums, OrderSettings(), excluded=frozenset(range(16)))


def test_similarity_chooses_the_nearest_piece(drums):
    pieces = cut(drums, CutSettings("hits"))
    chooser = Chooser(pieces, list(range(16)))
    rng = np.random.default_rng(0)
    # Kicks are pieces 0, 4, 8, 12; hats are the odd ones.
    assert chooser.like(0, 1.0, rng) in (4, 8, 12)
    assert chooser.like(1, 1.0, rng) % 2 == 1
    assert len({chooser.like(0, 0.0, rng) for _ in range(300)}) == 15


def test_markov_chain_learns_the_order(drums):
    # In this loop, a kick or a snare is always followed by a hat.
    settings = OrderSettings("markov", groups=3)
    _, _, events = ordered(drums, settings, bars=8, seed=1)
    order = [e.piece % 2 for e in events]
    assert all(a != b for a, b in zip(order, order[1:]))


def test_euclid_pattern_and_phrase():
    material = prepare(one_shot())
    settings = OrderSettings("euclid", pulses=3, cycle=8, step=2)
    _, grid, events = ordered(material, settings, CutSettings("energy", count=4), bars=1)
    assert [round(e.start / grid.step) for e in events] == [0, 6, 12]
    _, grid, events = ordered(
        material, OrderSettings("shuffle", rhythm="even", phrase=1),
        CutSettings("energy", count=4), bars=3,
    )
    bars = [[e.piece for e in events[i * 8 : i * 8 + 8]] for i in range(3)]
    assert bars[0] == bars[1] == bars[2]


def test_palette_rests_and_tightness(drums):
    _, _, events = ordered(drums, OrderSettings("shuffle", palette=3), bars=4)
    assert len({e.piece for e in events}) == 3
    _, _, fewer = ordered(drums, OrderSettings("shuffle", palette=3, rests=0.5), bars=4)
    assert set(fewer) < set(events)
    _, grid, tight = ordered(drums, OrderSettings("original", tightness=1))
    assert all(abs(e.start / grid.step - round(e.start / grid.step)) < 1e-9 for e in tight)


def test_a_sound_shorter_than_half_a_grid_piece_is_one_piece():
    pieces = cut(prepare(one_shot(), tempo=60), CutSettings("beats", division=16))
    assert [(p.start, p.end) for p in pieces.pieces] == [(0, len(pieces.material.audio))]


@pytest.mark.parametrize("method, lead", [
    # A start of more than 20 milliseconds is treated in another way, so every method gets one.
    *((m, 0.03) for m in CUTS if m != "grains"), *(("hits", lead) for lead in (0.0, 0.01, 0.015, 0.1)),
])
def test_the_first_hit_is_played_after_a_silent_start(method, lead):
    data = drum_loop().to_stereo().data
    padded = np.concatenate([np.zeros((int(lead * SR), 2)), data, np.zeros((3000, 2))])
    material = prepare(Audio(padded, SR), tempo=140)
    settings = SliceSettings(cut=CutSettings(method))
    pieces = cut_for(material, settings)
    first = render(pieces, settings).events[0]
    assert first.start == 0
    piece = pieces.pieces[first.piece]
    assert piece.start <= (lead + 0.005) * SR and piece.end > lead * SR


def test_moved_events_still_end_when_the_next_one_starts(drums):
    settings = OrderSettings("original", swing=0.5, rhythm="even", step=1)
    _, grid, events = ordered(drums, settings, bars=1)
    for a, b in zip(events, events[1:]):
        assert a.start + a.length == pytest.approx(b.start)
    assert events[-1].start + events[-1].length == pytest.approx(grid.length)


@pytest.mark.parametrize("rule", ("F", "F=", "F=++", "Q=F", "F=F?"))
def test_bad_rules_are_explained(rule):
    with pytest.raises(ValueError, match="rule|F"):
        parse_rule(rule)


# ── Treatment ───────────────────────────────────────────────────


def test_default_treatment_changes_nothing(drums):
    pieces = cut(drums, CutSettings("hits"))
    settings = TreatSettings()
    assert draw(settings, [0, 0, 0]) == {}
    raw = pieces.raw(3)
    out, _ = treat(raw, SR, settings, {}, 1000, 500, pieces.fade, pieces.fade)
    assert np.array_equal(out, pieces.sound(3))


def test_chances_are_independent_and_only_add():
    def effects(**chance):
        settings = TreatSettings()
        settings.chance.update(chance)
        return [draw(settings, [1, 0, n]) for n in range(200)]

    few, many = effects(reverse=0.2), effects(reverse=0.6, echo=0.5)
    assert 20 < sum("reverse" in e for e in few) < 60
    assert all("reverse" in b for a, b in zip(few, many) if "reverse" in a)


@pytest.mark.parametrize("name", EFFECTS)
def test_each_effect_gives_finite_audible_sound(bass, name):
    pieces = cut(bass, CutSettings("equal", count=8))
    settings = TreatSettings()
    settings.chance[name] = 1.0
    chosen = draw(settings, [3, 1, 4])
    assert list(chosen) == [name]
    out, _ = treat(pieces.raw(1), SR, settings, chosen, 6000, 2700, pieces.fade, pieces.fade)
    assert np.all(np.isfinite(out)) and np.sqrt(np.mean(out**2)) > 0.001
    assert not np.array_equal(out, pieces.sound(1))


@pytest.mark.parametrize("name", EFFECTS)
def test_no_effect_ends_with_a_click(bass, name):
    pieces = cut(bass, CutSettings("beats", division=1))
    for amount in (EFFECTS[name].low, EFFECTS[name].high):
        for u in (0.1, 0.9):
            for number in (0, 3):
                out, _ = treat(
                    pieces.raw(number), SR, TreatSettings(), {name: (amount, u)},
                    5512, 5512, pieces.fade, pieces.fade,
                )
                peak = max(np.abs(out).max(), np.abs(pieces.raw(number)).max())
                assert np.abs(out[[0, -1]]).max() <= 0.03 * peak


def test_reverb_and_ringing_keep_the_level(bass):
    raw = cut(bass, CutSettings("equal", count=8)).raw(1)
    plain, _ = treat(raw, SR, TreatSettings(), {}, 1, 1, 88, 88)
    dry, _ = treat(raw, SR, TreatSettings(), {"reverb": (0.0, 0.5)}, 1, 1, 88, 88)
    assert np.abs(dry).max() == pytest.approx(np.abs(plain).max(), rel=0.02)
    ringing, _ = treat(raw, SR, TreatSettings(), {"ring": (1.0, 0.5)}, 1, 1, 88, 88)
    level = [np.sqrt(np.mean(x[: len(plain)] ** 2)) for x in (plain, ringing)]
    assert level[1] == pytest.approx(level[0], rel=0.05)


def test_very_large_changes_of_pitch_are_possible(bass):
    raw = cut(bass, CutSettings("equal", count=8)).raw(1)
    out, _ = treat(raw, SR, TreatSettings(transpose=48), {}, 1, 1, 88, 88, semitones=48)
    assert np.all(np.isfinite(out))


def test_ringing_does_not_depend_on_earlier_measurements(bass):
    settings = preset_settings("rearrange")
    settings.set("chance.ring", 1)
    fresh, measured = cut_for(bass, settings), cut_for(bass, settings)
    measured.measure_pitches()
    assert np.array_equal(render(fresh, settings).mix, render(measured, settings).mix)


@pytest.mark.parametrize("fit", FITS)
@pytest.mark.parametrize("slot", (3000, 16000))
def test_fits(bass, fit, slot):
    pieces = cut(bass, CutSettings("equal", count=8))
    raw, edge = pieces.raw(2), pieces.fade
    out, _ = treat(raw, SR, TreatSettings(fit=fit), {}, slot, 2700, edge, edge)
    if fit == "whole":
        assert len(out) == len(raw)
    elif fit == "cut":
        assert len(out) == min(len(raw), slot + edge)
    else:
        assert len(out) == slot + edge


@pytest.mark.parametrize("method, factor", (("keep", 1), ("tape", 2)))
def test_transposing(bass, method, factor):
    pieces = cut(bass, CutSettings("equal", count=8))
    settings = TreatSettings(transpose=-12, pitch_method=method)
    # Piece 5 is the A at 110 Hz, so an octave lower is 55 Hz.
    out, _ = treat(pieces.raw(5), SR, settings, {}, 1000, 500, pieces.fade, pieces.fade)
    assert len(out) == pytest.approx(factor * len(pieces.raw(5)), abs=2)
    track = track_pitch(out.mean(axis=1), SR)
    assert steady_pitch(*track.within(0.1, 0.4))[0] == pytest.approx(33, abs=0.3)


# ── Loops ───────────────────────────────────────────────────────


def test_unchanged_settings_return_the_recording():
    """The strongest test that nothing is added: cut, joined again and
    not changed, the loop is the recording at another volume."""
    settings = SliceSettings(tempo=120, bars=2)
    # At this sample rate a sixteenth note at 120 BPM is not a whole number
    # of samples, so a rate is used where it is.
    material = prepare(drum_loop(sr=24000), tempo=120)
    loop = render(cut_for(material, settings), settings)
    source = material.audio.data
    assert len(loop.mix) == len(source)
    scale = PEAK / np.abs(source).max()
    assert np.allclose(loop.mix, source * scale, atol=1e-9)


# Every preset with two kinds of source, and every kind of source at least twice.
@pytest.mark.parametrize("name, make", [
    (name, SOURCES[(i + k) % len(SOURCES)]) for i, name in enumerate(PRESETS) for k in (0, 2)
])
def test_every_preset_works_on_each_kind_of_source(name, make):
    material = prepare(make())
    settings = preset_settings(name)
    settings.variations = 2
    for loop in make_slices(cut_for(material, settings), settings):
        expected = loop.bars * 16 * step_samples(loop.tempo, SR)
        assert len(loop.mix) == expected
        assert np.abs(loop.mix).max() <= PEAK + 1e-9
        assert np.sqrt(np.mean(loop.mix**2)) > 0.003
        if loop.voices:
            assert np.allclose(sum(loop.voices), loop.mix)


def test_loops_join_without_a_click(bass):
    settings = preset_settings("bass")
    settings.set("chance.echo", 1)
    loop = render(cut_for(bass, settings), settings).mix
    steps = np.abs(np.diff(np.concatenate([loop, loop[:1]]), axis=0)).max(axis=1)
    assert steps[-1] <= steps[:-1].max()


def test_a_recording_that_jumps_at_its_ends_gives_no_click():
    t = np.arange(4 * SR) / SR
    material = prepare(Audio(0.8 * np.cos(2 * np.pi * 50.1 * t + 0.3), SR), tempo=60)
    assert material.is_loop and material.abrupt and not material.joins
    settings = SliceSettings(cut=CutSettings("beats", division=4), order=OrderSettings(change=1))
    loop = render(cut_for(material, settings), settings).mix
    steps = np.abs(np.diff(np.concatenate([loop, loop[:1]]), axis=0)).max()
    assert steps < 0.06


def test_nothing_of_the_next_hit_is_carried_along():
    """Clicks exactly on the beat grid stay with their own piece."""
    x = np.zeros(2 * SR)
    x[:: SR // 2] = 0.9
    x += 0.001 * np.sin(np.arange(len(x)) / 9)
    pieces = cut(prepare(Audio(x, SR), tempo=120), CutSettings("beats", division=4))
    # The first click falls on the first sample of the recording, where a
    # sudden start is faded on purpose.
    for p in pieces.pieces[1:]:
        assert np.count_nonzero(np.abs(pieces.sound(p.number)[:, 0]) > 0.1) == 1


def test_moved_notes_stay_in_the_key(bass):
    settings = preset_settings("bass")
    for name, value in (("treat.move_chance", 1), ("treat.key", "A"), ("treat.scale", "minor"),
                        ("order.rhythm", "even"), ("order.step", 4), ("bars", 2)):
        settings.set(name, value)
    loop = render(cut_for(bass, settings), settings)
    track = track_pitch(loop.mix.mean(axis=1), SR)
    found = [
        steady_pitch(*track.within(e.start / SR + 0.08, (e.start + e.length) / SR - 0.08))[0]
        for e in loop.events
    ]
    scale = {9, 11, 0, 2, 4, 5, 7}
    clear = [f for f in found if f is not None]
    assert len(clear) >= 6
    assert all(round(f) % 12 in scale and abs(f - round(f)) < 0.3 for f in clear)


def test_comparisons(drums):
    settings = SliceSettings(variations=7, bars=1)
    pieces = cut_for(drums, settings)
    settings.compare = "order"
    names = {loop.description.split("; ")[1].split(",")[0] for loop in make_slices(pieces, settings)}
    assert names == {text.lower() for text in ORDERS.values()}
    settings.compare = "change"
    loops = make_slices(pieces, settings)
    kept = [sum(a.piece == b.piece for a, b in zip(loops[0].events, l.events)) for l in loops]
    assert kept == sorted(kept, reverse=True) and kept[-1] == 0


def spectrum(x):
    """Average level in 32 bands, without the overall loudness."""
    import librosa

    power = librosa.feature.melspectrogram(y=x.mean(axis=1), sr=SR, n_mels=32).mean(axis=1)
    level = 10 * np.log10(power / power.max() + 1e-6)
    return level - level.mean()


@pytest.mark.parametrize("preset", PRESETS)
def test_the_source_decides_how_the_loop_sounds(preset):
    """Every loop must resemble its own source more than any other source."""
    sources = [m() for m in (drum_loop, bass_line, one_shot, noise_bursts)]
    own = [spectrum(s.to_stereo().data) for s in sources]
    for i, source in enumerate(sources):
        settings = preset_settings(preset)
        loop = spectrum(render(cut_for(prepare(source), settings), settings).mix)
        distances = [np.sqrt(np.mean((loop - o) ** 2)) for o in own]
        assert int(np.argmin(distances)) == i


# ── Settings, files and the command line ────────────────────────


def test_settings_by_name():
    settings = SliceSettings()
    for name, value in settings.values().items():
        settings.set(name, 0 if value is None else value)
    settings.set("cut.whole", "yes")
    settings.set("order.change", "0.5")
    settings.set("chance.pitch", "0.25")
    assert settings.cut.whole is True and settings.order.change == 0.5
    assert settings.treat.chance["pitch"] == 0.25
    for bad in ("order.nothing", "chance.nothing", "treat.chance", "excluded", "nothing.at.all"):
        with pytest.raises(ValueError):
            settings.set(bad, 1)
    assert SliceSettings().treat.chance["pitch"] == 0  # no shared state


@pytest.mark.parametrize("name, value", [
    ("order.change", 2), ("cut.count", 0), ("treat.fit", "x"), ("chance.echo", -1),
    ("amount.pitch", 99), ("tempo", 10), ("variations", 0), ("compare", "x"),
    ("order.pulses", 20), ("treat.key", "H"),
])
def test_bad_values_are_refused(name, value):
    settings = SliceSettings()
    settings.order.method = "euclid"
    with pytest.raises(ValueError):
        settings.set(name, value)
        settings.validate()


@pytest.mark.parametrize("fmt", Audio.FORMATS)
def test_files_have_credit_length_and_voices(tmp_path, fmt):
    audio = one_shot()
    audio.metadata = {"artist": "someone", "comment": "a credit line"}
    settings = preset_settings("oneshot")
    settings.variations, settings.excluded = 1, (1,)
    pieces = cut_for(prepare(audio, "shot.wav"), settings)
    loops = make_slices(pieces, settings)
    summary = write_slices(loops, tmp_path, pieces, settings, fmt, "oneshot")
    entry = summary["variations"][0]
    assert list(entry["files"]) == ["mix", "voice 1", "voice 2", "voice 3"]
    for name in entry["files"].values():
        read = Audio.read(tmp_path / name)
        assert read.metadata["comment"] == "a credit line"
        if fmt != "mp3":
            assert len(read) == entry["samples"] == len(loops[0].mix)
            assert sf.info(tmp_path / name).subtype == "PCM_24"
    saved = json.loads((tmp_path / "loops.json").read_text(encoding="utf-8"))
    assert saved["settings"]["excluded_pieces"] == [2]
    assert not any(piece == 2 for _, piece in entry["order"])
    assert "a credit line" in (tmp_path / "index.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("sr, tempo, volume", (
    (22050, 87, 1.0), (32000, 200, 0.3), (44100, 60, 0.0005), (48000, 113, 0.01), (96000, 174, 1.0),
))
def test_cutting_does_not_depend_on_rate_tempo_or_volume(sr, tempo, volume):
    """Low, bright and noisy hits on every eighth note, at known times."""
    rng = np.random.default_rng(3)
    slot = int(30 / tempo * sr)
    t = np.arange(slot) / sr
    sounds = (
        np.sin(2 * np.pi * 55 * t) * np.exp(-t / 0.1),
        rng.normal(size=slot) * 0.2 * np.exp(-t / 0.02),
        np.sin(2 * np.pi * 440 * t) * np.exp(-t / 0.08),
    )
    data = np.concatenate([sounds[i % 3] for i in range(16)]) * 0.5
    material = prepare(Audio(data * volume, sr), tempo=tempo)
    hits = find_hits(material, 0.5, 60)
    assert len(hits) == 16
    assert np.abs(hits - np.arange(16) * slot).max() < 0.012 * sr
    if volume == 1:
        return  # the same recording twice
    loud = prepare(Audio(data, sr), tempo=tempo)
    for name in PRESETS:
        settings = preset_settings(name)
        # Rounding can move a cut by a few samples, but not change the number.
        starts = [[p.start for p in cut_for(m, settings).pieces] for m in (material, loud)]
        assert len(starts[0]) == len(starts[1])
        assert np.abs(np.subtract(*starts)).max() <= 0.001 * sr


def test_rhythm_and_sounds_can_come_from_two_recordings(drums):
    sounds = cut(prepare(bass_line(sr=48000), tempo=97), CutSettings("notes"))
    rhythm = cut(drums, CutSettings("hits"))
    loop = render(sounds, SliceSettings(order=OrderSettings("shuffle")), rhythm=rhythm)
    assert loop.sample_rate == 48000 and loop.tempo == drums.tempo
    ratio = 48000 / drums.sample_rate
    starts = [p.start * ratio for p in rhythm.pieces]
    assert np.allclose([e.start for e in loop.events][: len(starts)], starts, atol=48)


def test_equal_variations_are_reported(drums, tmp_path):
    settings = SliceSettings(variations=2)  # nothing is random
    pieces = cut_for(drums, settings)
    summary = write_slices(make_slices(pieces, settings), tmp_path, pieces, settings)
    first, second = (v["warnings"] for v in summary["variations"])
    assert first == [] and "same as variation 1" in second[0]


def test_command_line(tmp_path, capsys):
    source = drum_loop().write(tmp_path / "break 120bpm.wav")
    out = tmp_path / "out"
    args = [str(source), "--preset", "hits", "--out", str(out), "--variations", "2"]
    assert cli.main([*args, "--set", "order.method=markov", "--exclude", "1,3"]) == 0
    saved = json.loads((out / "loops.json").read_text(encoding="utf-8"))
    assert saved["source_tempo"] == 120 and len(saved["variations"]) == 2
    assert saved["settings"]["order.method"] == "markov"
    assert cli.main([*args, "--set", "order.nothing=1"]) == 2
    assert cli.main([*args, "--exclude", "99"]) == 2
    assert cli.main([str(tmp_path / "missing.wav")]) == 2
    assert cli.main(["--list-settings", "--preset", "bass"]) == 0
    assert "cut.method=notes" in capsys.readouterr().out


def test_auto_kit_is_a_separate_command(tmp_path):
    source = drum_loop().write(tmp_path / "break.wav")
    out = tmp_path / "out"
    assert cli.main(["--auto-kit", str(source), "--out", str(out), "--style", "techno",
                     "--variations", "1", "--bars", "1"]) == 0
    assert "analysis" in json.loads((out / "loops.json").read_text(encoding="utf-8"))


def test_compare_has_a_text_for_each_choice():
    assert set(COMPARE) == {"chance", "order", "change"} and set(CUTS) >= {"hits", "grains"}
