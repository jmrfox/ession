"""Tests for recordings that act on each other.

The recordings are made here in code. They differ in tempo, length, sample
rate, loudness and kind of sound.
"""

import json

import numpy as np
import pytest
from test_looplab import SR, drone, drum_loop
from test_slicer import bass_line, noise_bursts, one_shot

from ession import Audio
from ession.looplab import cli
from ession.looplab.analysis import without_rumble
from ession.looplab.cutting import CutSettings, at_rate, cut, prepare
from ession.looplab.effects import envelope
from ession.looplab.interaction import (
    PRESETS_BETWEEN,
    ControlSettings,
    InteractionSettings,
    RecordingSettings,
    apply_preset,
    apply_recipe,
    control_amount,
    control_gain,
    make_interactions,
    pairs,
    remarks,
)
from ession.looplab.interaction_output import write_interactions
from ession.looplab.render import PEAK, step_samples
from ession.looplab.slicer import SliceSettings, render


def credited(audio, number):
    audio.metadata = {"artist": f"artist {number}", "comment": f"sound {number} -- License {number}"}
    return audio


@pytest.fixture(scope="module")
def drums():
    return cut(prepare(credited(drum_loop(), 1), "drums.wav", 120), CutSettings("hits"))


@pytest.fixture(scope="module")
def bass():
    """Another tempo, length and sample rate than the drums."""
    return cut(prepare(credited(bass_line(sr=24000), 2), "bass.wav", 97), CutSettings("hits"))


def only(name, **values):
    """Settings with one interaction switched on."""
    settings = InteractionSettings(variations=1, bars=2)
    for group in settings.GROUPS:
        getattr(settings, group).on = group == name
    for key, value in values.items():
        settings.set(f"{name}.{key}", value)
    return settings


def one(sets, settings):
    return make_interactions(list(sets), settings)[0]


def times(events):
    return sorted(round(e.start) for e in events)


# ── The outputs ─────────────────────────────────────────────────


@pytest.mark.parametrize("make_a, tempo_a, make_b, tempo_b, bars", [
    (lambda: drum_loop(bpm=87, sr=44100), 87, lambda: bass_line(sr=48000), 120, 1),
    (one_shot, None, lambda: noise_bursts(sr=32000), None, 1),
    # In shorter loops, the first drum hit rises 0.6 percent more steeply than the others, which is no click.
    (lambda: drone(3.0), None, lambda: drum_loop(bpm=174, bars=1, sr=48000), 174, 4),
    (lambda: Audio(bass_line().data * 0.01, SR), 140, lambda: drum_loop(bars=4), None, 1),
])
def test_tracks_and_mix_fit_together(make_a, tempo_a, make_b, tempo_b, bars):
    sets = [cut(prepare(make_a(), "a.wav", tempo_a)), cut(prepare(make_b(), "b.wav", tempo_b))]
    made = make_interactions(sets, InteractionSettings(compare="interactions", bars=bars))
    rate = max(p.material.sample_rate for p in sets)
    assert len(made) == 8
    peaks = []
    for m in made:
        assert m.sample_rate == rate
        expected = m.bars * 16 * step_samples(m.tempo, rate)
        assert {len(t) for t in m.tracks} == {len(m.mix)} == {expected}
        assert np.allclose(sum(t.astype(float) for t in m.tracks), m.mix)
        peaks += [np.abs(x).max() for x in (m.mix, *m.tracks)]
        # The end leads into the start without a jump.
        for x in m.tracks:
            steps = np.abs(np.diff(np.concatenate([x, x[:1]]), axis=0)).max(axis=1)
            assert steps[-1] <= steps[:-1].max() + 1e-6
    assert max(peaks) == pytest.approx(PEAK, abs=1e-6)


def test_without_interactions_each_track_is_the_recording_alone(drums, bass):
    same = one([drums, bass], only(""))
    alone = render(at_rate(drums, same.sample_rate), SliceSettings(tempo=same.tempo, bars=same.bars))
    a, b = same.tracks[0].astype(float), alone.mix
    assert np.allclose(a / np.abs(a).max(), b / np.abs(b).max(), atol=1e-5)


def test_a_drone_longer_than_the_loop_is_not_laid_over_itself(drums):
    t = np.arange(9 * SR) / SR
    source = Audio(np.linspace(0.1, 0.9, len(t)) * np.sin(2 * np.pi * 110 * t), SR)
    long = cut(prepare(source, "drone", timing="none"))
    assert len(long) == 1
    track = one([drums, long], only("")).tracks[1][:, 0].astype(float)
    assert len(track) < len(t) / 2
    middle = slice(1000, len(track) - 1000)
    heard = track[middle]
    wanted = long.material.audio.data[: len(track), 0][middle]
    assert np.corrcoef(heard, wanted)[0, 1] > 0.9999
    steps = np.abs(np.diff(np.concatenate([track, track[:1]])))
    assert steps[-1] <= steps[:-1].max()


@pytest.mark.parametrize("mode, words", [("duck", "controls nothing"), ("open", "stays 12 decibels lower")])
def test_warning_about_a_leader_without_sound_in_the_band(mode, words):
    t = np.arange(4 * SR) / SR
    low = cut(prepare(Audio(0.5 * np.sin(2 * np.pi * 50 * t), SR), "low", 120))
    settings = only("control", mode=mode, low=9000, high=9500)
    assert words in one([low, low], settings).warnings[0]


def test_a_sweep_is_not_ignored_silently(tmp_path, caplog):
    file = str(drum_loop().write(tmp_path / "d.wav"))
    words = ["--interact", file, file, "--sweep", "rhythm.share", "0", "1", "--compare", "chance"]
    assert cli.main([*words, "--out", str(tmp_path / "out")]) == 2
    assert "leave out --compare" in caplog.text


def test_balance_is_kept_and_volume_changes_it(drums, bass):
    quiet = cut(prepare(Audio(drum_loop().data * 0.1, SR), "q.wav", 120))

    def ratio(sets, name="seed", value=0):
        settings = only("")
        settings.set(name, value)
        a, b = one(sets, settings).tracks
        return 20 * np.log10(np.sqrt(np.mean(a**2)) / np.sqrt(np.mean(b**2)))

    normal = ratio([drums, bass])
    assert ratio([quiet, bass]) == pytest.approx(normal - 20, abs=0.1)
    equal = [ratio([a, bass], "levels", "equal") for a in (drums, quiet)]
    assert equal[0] == pytest.approx(equal[1], abs=0.1)
    assert ratio([drums, bass], "a.volume", -6) == pytest.approx(normal - 6, abs=0.1)


def test_conversion_to_another_rate_keeps_pieces_and_loop_joins():
    t = np.arange(4 * SR) / SR
    source = Audio(0.5 * np.sin(2 * np.pi * 110 * t), SR)
    pieces = cut(prepare(source, tempo=60), CutSettings("equal", count=4))
    assert pieces.material.joins
    other = at_rate(pieces, 48000)
    assert [p.start for p in other.pieces] == [0, 48000, 96000, 144000]
    wanted = 0.5 * np.sin(2 * np.pi * 110 * np.arange(4 * 48000) / 48000)
    wanted = without_rumble(Audio(wanted, 48000)).data[:, 0]  # as every recording is loaded
    assert np.abs(other.material.audio.data[:, 0] - wanted).max() < 0.005  # also at the ends
    assert at_rate(pieces, SR) is pieces


# ── Rhythm ──────────────────────────────────────────────────────


def test_follower_plays_at_the_leaders_times(drums, bass):
    before = one([drums, bass], only(""))
    after = one([drums, bass], only("rhythm"))
    assert times(after.events[1]) == times(before.events[0]) != times(before.events[1])
    assert {e.source for e in after.events[1]} == {1}
    assert after.events[0] == before.events[0]
    back = one([drums, bass], only("rhythm", direction="ba"))
    assert times(back.events[0]) == times(before.events[1])
    both = one([drums, bass], only("rhythm", direction="ab,ba"))
    assert times(both.events[0]) == times(before.events[1])
    assert times(both.events[1]) == times(before.events[0])


@pytest.mark.parametrize("pick", ("loudest", "random"))
def test_share_only_adds_events(drums, bass, pick):
    found = [
        set(times(one([drums, bass], only("rhythm", share=s, pick=pick)).events[1]))
        for s in (0, 0.25, 0.5, 1)
    ]
    assert [len(f) for f in found] == [0, 4, 8, 16]
    assert found[1] < found[2] < found[3]


def test_loudest_events_come_first(drums, bass):
    m = one([drums, bass], only("rhythm", share=0.5))
    beat = 4 * step_samples(m.tempo, m.sample_rate)
    # The hi-hats between the beats are the quietest hits.
    assert all(min(t % beat, beat - t % beat) < 0.05 * beat for t in times(m.events[1]))


def test_follow_copies_the_leaders_loudness(drums, bass):
    def shape(follow):
        m = one([drums, bass], only("rhythm", follow=follow))
        level = envelope(m.tracks[1].astype(float), m.sample_rate, 0.05)
        return np.array([level[t : t + 2000].max() for t in times(m.events[1])])

    # Every second hit of the drums is a quiet hi-hat.
    free, copied = shape(0), shape(1)
    contrast = [x[1::2].mean() / x[::2].mean() for x in (free, copied)]
    assert contrast[1] < 0.7 * contrast[0]


def test_own_events_and_the_choice_of_pieces(drums, bass):
    before = one([drums, bass], only(""))
    stay = one([drums, bass], only("rhythm", own=1.0))
    assert len(stay.events[1]) == len(before.events[0]) + len(before.events[1])
    unchanged = one([drums, bass], only("rhythm", own=1.0, share=0))
    assert np.array_equal(unchanged.tracks[1], before.tracks[1])
    order = [e.piece for e in one([drums, bass], only("rhythm")).events[1]]
    moment = one([drums, bass], only("rhythm", choose="moment")).events[1]
    assert order != [e.piece for e in moment]
    for e in moment:
        playing = [o for o in before.events[1] if o.start <= e.start + 0.006 * before.sample_rate]
        assert e.piece == max(playing, key=lambda o: o.start).piece


# ── Matching ────────────────────────────────────────────────────


def test_the_most_similar_piece_is_found(drums):
    """The drum pieces in another order, louder, and at another sample rate."""
    data = drum_loop(sr=44100).data
    slot = len(data) // 16
    order = np.random.default_rng(1).permutation(16)
    mixed = np.concatenate([data[i * slot : (i + 1) * slot] for i in order]) * 1.2
    pool = cut(prepare(Audio(mixed, 44100), "mixed.wav", 120), CutSettings("equal", count=16))
    grid = cut(drums.material, CutSettings("equal", count=16))
    m = one([grid, pool], only("match", share=1.0))
    assert {e.source for e in m.events[0]} == {1}

    def kind(i):
        return "hat" if i % 2 else ("kick", "snare")[i // 2 % 2]

    found = [kind(order[e.piece]) for e in m.events[0]]
    assert found == [kind(i) for i in range(16)]


def test_matching_keeps_times_and_share_only_adds(drums, bass):
    before = one([drums, bass], only(""))
    replaced = []
    for share in (0, 0.3, 0.7, 1):
        m = one([drums, bass], only("match", share=share))
        assert times(m.events[0]) == times(before.events[0])
        assert m.events[1] == before.events[1]
        replaced.append({round(e.start) for e in m.events[0] if e.source == 1})
    assert replaced[0] == set() and replaced[1] <= replaced[2] <= replaced[3]
    assert 0 < len(replaced[1]) < len(replaced[3]) == 16


def test_similarity_and_repeat_limit(drums, bass):
    def pieces(**values):
        return [e.piece for e in one([drums, bass], only("match", share=1.0, **values)).events[0]]

    strict, loose = pieces(), pieces(similarity=0, same=False)
    assert len(set(loose)) > len(set(strict))
    assert max(map(strict.count, strict)) > 2
    limited = pieces(limit=2)
    assert max(map(limited.count, limited)) == 2


def test_each_weight_decides_what_is_similar():
    """Each piece of the pool agrees with the model in one property only."""
    t = np.arange(int(0.5 * SR)) / SR

    def tone(midi, level, seconds, bright):
        hz = 440 * 2 ** ((midi - 69) / 12)
        x = sum(np.sin(2 * np.pi * k * hz * t) / k ** (1 if bright else 4) for k in range(1, 8))
        x = x / np.abs(x).max() * level * np.minimum(t / 0.004, 1)
        return np.where(t < seconds, x * np.clip((seconds - t) / 0.004, 0, 1), 0)

    def pieces_of(sounds, lengths, name):
        material = prepare(Audio(np.concatenate(sounds), SR), name, timing="none")
        made = cut(material, CutSettings("equal", count=len(sounds)))
        for p, seconds in zip(made.pieces, lengths):
            p.end = p.start + int(seconds * SR)
        return made

    # The second model only makes the first one quieter than the loudest piece.
    a = pieces_of([tone(50, 0.1, 0.4, False), tone(50, 0.8, 0.4, False)], (0.4, 0.4), "a.wav")
    b = pieces_of(
        [tone(50.4, 0.8, 0.1, False), tone(62, 0.1, 0.1, True),
         tone(62, 0.8, 0.4, True), tone(50, 0.8, 0.1, True)],
        (0.1, 0.1, 0.4, 0.1), "b.wav",
    )
    zero = dict(tone=0, loudness=0, length=0, pitch=0)
    chosen = {}
    for name in zero:
        m = one([a, b], only("match", share=1.0, **{**zero, name: 1.0}))
        chosen[name] = m.events[0][0].piece
    assert chosen == {"tone": 0, "loudness": 1, "length": 2, "pitch": 3}
    with pytest.raises(ValueError, match="at least one property"):
        only("match", **zero).validate()


def test_relative_comparison_and_replaced_loudness():
    """All of B is brighter than A. Compared as it is, A finds only the darkest pieces."""
    t = np.arange(SR // 4) / SR

    def tones(level, *all_hz):
        x = np.concatenate([np.sin(2 * np.pi * hz * t) * np.exp(-t / 0.1) for hz in all_hz])
        return cut(prepare(Audio(level * x, SR), "x.wav", 120), CutSettings("equal", count=4))

    a, b = tones(0.5, 60, 90, 130, 200), tones(0.05, 900, 1400, 2200, 3400)

    def pieces(relative):
        settings = only("match", share=1.0, loudness=0, length=0, relative=relative)
        return {e.piece for e in one([a, b], settings).events[0]}

    assert len(pieces(1.0)) > len(pieces(0.0))

    def level(follow):
        m = one([a, b], only("match", share=1.0, follow=follow))
        return np.sqrt(np.mean(m.tracks[0] ** 2)) / np.sqrt(np.mean(m.tracks[1] ** 2))

    assert level(1) == pytest.approx(10 * level(0), rel=0.15)  # A is 20 decibels louder than B


# ── Loudness control ────────────────────────────────────────────


def pulse(seconds=2.0, on=(0.5, 1.0), hz=100, sr=8000):
    t = np.arange(int(seconds * sr)) / sr
    x = np.sin(2 * np.pi * hz * t) * ((t >= on[0]) & (t < on[1]))
    return np.column_stack([x, x])


@pytest.mark.parametrize("depth", (6.0, 24.0))
def test_depth_and_mode(depth):
    x = pulse()
    for mode, during, after in (("duck", -depth, 0), ("open", 0, -depth)):
        s = ControlSettings(mode=mode, depth=depth, attack=1, release=10)
        gain = 20 * np.log10(control_gain(control_amount(x, 8000, s), s))
        assert gain[6000] == pytest.approx(during, abs=0.3)
        assert gain[14000] == pytest.approx(after, abs=0.3)


def test_attack_and_release_are_the_stated_times():
    x = pulse()
    for attack, release in ((5, 50), (100, 300)):
        amount = control_amount(x, 8000, ControlSettings(attack=attack, release=release))
        low, peak = amount[4000 - 100], amount[4000:8000].max()
        rise = np.argmax(amount[4000:] > low + (peak - low) * (1 - np.exp(-1))) / 8
        fall = np.argmax(amount[8000:] < peak * np.exp(-1)) / 8
        assert rise == pytest.approx(attack, abs=12)
        assert fall == pytest.approx(release, abs=0.1 * release + 8)


def test_control_also_joins_at_the_loop_end():
    amount = control_amount(pulse(on=(1.5, 2.0)), 8000, ControlSettings(release=300))
    assert amount[0] == pytest.approx(amount[-1], abs=0.05) and amount[0] > 0.8


def test_band_and_range():
    x = pulse(on=(0.2, 0.6), hz=60) + pulse(on=(1.2, 1.6), hz=2000)
    low = control_amount(x, 8000, ControlSettings(low=20, high=150, release=20))
    high = control_amount(x, 8000, ControlSettings(low=1000, high=3500, release=20))
    assert low[3200] > 0.9 > 0.1 > low[11200] and high[11200] > 0.9 > 0.1 > high[3200]
    quiet = pulse(on=(0.2, 0.6)) + 0.1 * pulse(on=(1.2, 1.6))  # the second is 20 decibels quieter
    narrow, wide = (control_amount(quiet, 8000, ControlSettings(range=r)) for r in (10, 40))
    assert narrow[11200] < 0.1 and wide[11200] == pytest.approx(0.5, abs=0.05)


def test_a_ducks_b_in_the_result(drums, bass):
    before = one([drums, bass], only(""))
    after = one([drums, bass], only("control", depth=30.0))
    scale = np.abs(before.tracks[0]).max() / np.abs(after.tracks[0]).max()
    a, b = (envelope(m.tracks[1].astype(float), m.sample_rate, 0.02) for m in (before, after))
    gain = np.where(a > 0.01, b * scale / np.maximum(a, 1e-9), np.nan)
    leader = envelope(before.tracks[0].astype(float), before.sample_rate, 0.02)
    loud, quiet = leader > 0.5 * leader.max(), leader < 0.02 * leader.max()
    # 30 decibels are a factor of 32. The release still lowers some quiet moments.
    assert np.nanmedian(gain[loud]) < 0.1 and np.nanmedian(gain[quiet]) > 0.3
    assert np.allclose(before.tracks[0], after.tracks[0] * scale, atol=1e-5)


# ── Several recordings, comparing, settings ─────────────────────


def test_directions():
    assert pairs("ab", 2) == [(0, 1)] and pairs("AB, ba", 2) == [(0, 1), (1, 0)]
    assert pairs("ca,cb", 3) == [(2, 0), (2, 1)]
    for bad in ("", "a", "aa", "abc", "a1", "ac"):
        with pytest.raises(ValueError):
            pairs(bad, 2)


def test_three_recordings(drums, bass, tmp_path):
    third = cut(prepare(one_shot(), "shot.wav"), CutSettings("energy", count=4))
    sets = [drums, bass, third]
    settings = InteractionSettings([RecordingSettings() for _ in sets], variations=1, bars=1)
    settings.rhythm.direction = "ab,ac"
    settings.match.direction, settings.match.share = "bc,ba", 1.0
    settings.control.direction = "ca,cb"
    made = make_interactions(sets, settings)
    summary = write_interactions(made, tmp_path, sets, settings)
    assert len(made[0].tracks) == 3
    assert {e.source for e in made[0].events[1]} <= {0, 2}
    assert list(summary["variations"][0]["files"]) == ["mix", "track A", "track B", "track C"]


def test_adding_a_recording_does_not_change_the_choices_of_others(drums, bass):
    def events(sets):
        settings = only("")
        settings.recordings = [RecordingSettings() for _ in sets]
        for r in settings.recordings:
            r.order.method = "shuffle"
        return [[e.piece for e in track] for track in one(sets, settings).events]

    assert events([drums, bass, drums])[:2] == events([drums, bass])


def test_comparing_interactions(drums, bass):
    settings = InteractionSettings(compare="interactions", bars=1)
    styles = [m.style for m in make_interactions([drums, bass], settings)]
    assert len(set(styles)) == 8 and styles[0] == "no interaction"
    settings.match.on = False
    assert len(make_interactions([drums, bass], settings)) == 4


def test_sweeps(drums, bass):
    settings = only("rhythm")
    settings.compare, settings.sweep, settings.variations = "sweep", "rhythm.share", 5
    made = make_interactions([drums, bass], settings)
    assert [m.settings.rhythm.share for m in made] == [0, 0.25, 0.5, 0.75, 1]
    assert [len(m.events[1]) for m in made] == [0, 4, 8, 12, 16]
    assert "silent" in made[0].warnings[0]
    settings.sweep = "rhythm.direction"  # its options, one after the other
    made = make_interactions([drums, bass], settings)
    assert [m.settings.rhythm.direction for m in made] == ["ab", "ba", "ab,ba"]
    settings.sweep, settings.variations = "b.order.change", 2
    first, last = make_interactions([drums, bass], settings)
    assert [e.piece for e in first.events[1]] != [e.piece for e in last.events[1]]
    for name, to in (
        ("match.share", 1), ("a.cut.count", 4), ("seed", 1), ("x.y", 1), ("rhythm.share", 9),
    ):
        settings.sweep, settings.sweep_to = name, to
        with pytest.raises(ValueError):
            settings.validate()


@pytest.mark.parametrize("name", PRESETS_BETWEEN)
def test_presets_work_and_the_seed_repeats_them(name, drums, bass):
    settings = InteractionSettings(variations=2, bars=1)
    apply_preset(settings, name)
    apply_recipe(settings.recordings[0], "hits")
    first, again = (make_interactions([drums, bass], settings) for _ in range(2))
    assert all(np.array_equal(m.mix, n.mix) for m, n in zip(first, again))
    assert not np.array_equal(first[0].mix, first[1].mix)
    settings.seed = 1
    assert not np.array_equal(first[0].mix, make_interactions([drums, bass], settings)[0].mix)


def test_settings_by_name():
    settings = InteractionSettings()
    for name, value in settings.values().items():
        settings.set(name, 0 if value is None else value)
    settings.validate()
    settings.set("b.chance.reverse", "0.3")
    settings.set("rhythm.on", "no")
    settings.set("a.volume", "-3")
    assert settings.recordings[1].treat.chance["reverse"] == 0.3
    assert settings.rhythm.on is False and settings.recordings[0].volume == -3
    for bad in ("c.volume", "rhythm.x", "rhythm", "recordings", "nothing"):
        with pytest.raises(ValueError):
            settings.set(bad, 1)


@pytest.mark.parametrize("name, value", [
    ("rhythm.share", 2), ("match.limit", -1), ("control.depth", 99), ("rate", 100),
    ("control.mode", "x"), ("levels", "x"), ("rhythm.direction", "ac"), ("a.volume", 99),
])
def test_bad_values_are_refused(name, value):
    settings = InteractionSettings()
    settings.set(name, value)
    with pytest.raises(ValueError):
        settings.validate()


def test_a_recording_without_a_tempo_joins_the_project_grid(bass):
    material = prepare(noise_bursts(), "noise.wav", timing="none")
    free = cut(material, CutSettings("equal", count=11))
    settings = only("")
    m = one([free, bass], settings)
    assert m.tempo == 97  # from the only recording with a tempo
    assert all(e.start % step_samples(97, m.sample_rate) == 0 for e in m.events[0])
    text = " ".join(remarks([free, bass], settings))
    assert "97.00 BPM, from bass.wav" in text and "no tempo, chosen by hand" in text


# ── Files and the command line ──────────────────────────────────


@pytest.mark.parametrize("fmt", Audio.FORMATS)
def test_files(tmp_path, fmt, drums, bass):
    settings = InteractionSettings(variations=1, bars=1)
    made = make_interactions([drums, bass], settings)
    summary = write_interactions(made, tmp_path, [drums, bass], settings, fmt, "all")
    entry = summary["variations"][0]
    read = {k: Audio.read(tmp_path / name) for k, name in entry["files"].items()}
    assert list(read) == ["mix", "track A", "track B"]
    for audio in read.values():
        for number in (1, 2):  # every file names all sources
            assert f"sound {number} -- License {number}" in audio.metadata["comment"]
            assert f"artist {number}" in audio.metadata["artist"]
        assert audio.sample_rate == 24000
    if fmt != "mp3":
        assert {len(a) for a in read.values()} == {entry["samples"]}
        both = read["track A"].data + read["track B"].data
        assert np.abs(both - read["mix"].data).max() < 1e-6
    saved = json.loads((tmp_path / "loops.json").read_text(encoding="utf-8"))
    assert saved["project_tempo"]["bpm"] == 120
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "License 1" in page and "License 2" in page


def test_command_line(tmp_path, capsys):
    a = drum_loop().write(tmp_path / "a.wav")
    b = bass_line(sr=24000).write(tmp_path / "b.wav")
    c = one_shot().write(tmp_path / "c.wav")
    out = tmp_path / "out"
    base = ["--interact", str(a), str(b), "--out", str(out), "--bars", "1"]
    assert cli.main([
        *base, "--timing-of", "A=steady", "--tempo-of", "a=120", "--timing-of", "B=none",
        "--preset", "rhythm", "--sweep", "rhythm.share", "0", "1", "--variations", "3",
        "--pieces-of", "A=hits", "--exclude-of", "B=1", "--set", "b.cut.method=equal",
    ]) == 0
    saved = json.loads((out / "loops.json").read_text(encoding="utf-8"))
    assert len(saved["variations"]) == 3 and saved["recordings"][1]["timing"] == "none"
    assert saved["recordings"][1]["excluded_pieces"] == [1]
    assert not any(e[2] == 1 for e in saved["variations"][2]["events"]["B"])
    for bad in (
        ["--tempo-of", "C=100"], ["--set", "x=1"], ["--set", "x"], ["--exclude-of", "A=99"],
        ["--timing-of", "A=x"], ["--sweep", "match.share", "0", "9"],
    ):
        assert cli.main([*base, *bad]) == 2
    assert cli.main(["--interact", str(a), str(b), str(c), "--out", str(out), "--bars", "1"]) == 0
    assert cli.main(["--interact", "--list-settings"]) == 0
    assert "control.depth=12.0" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["--interact", str(a)])
