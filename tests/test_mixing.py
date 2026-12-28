"""Tests for making room, less crowding, harshness and inaudible low energy.

All sounds are made here in code, so that the right answer is known.
"""

import json

import numpy as np
import pytest
from aup_reader import read_project
from test_interaction import credited, one, only
from test_looplab import drum_loop
from test_slicer import bass_line

from ession import Audio
from ession.looplab import cli
from ession.looplab.analysis import analyze, without_rumble
from ession.looplab.cutting import CutSettings, cut, prepare
from ession.looplab.interaction_output import write_interactions
from ession.looplab.interaction import make_interactions
from ession.looplab.mixing import (
    INAUDIBLE,
    audibility,
    in_words,
    loudness,
    make_room,
    set_harshness,
    wanted_audibility,
)
from ession.looplab.ordering import Event, thinned, until_next
from ession.looplab.project import save_project
from ession.looplab.slicer import SliceSettings, make_slices, render
from ession.looplab.treatment import choked

RATE = 44100


def db(value):
    return 20 * np.log10(value)


def stereo(x):
    return np.repeat(np.asarray(x)[:, None], 2, axis=1)


def tone(hz, seconds=2.0, rate=RATE):
    """A tone with a whole number of periods, so that it loops exactly."""
    return stereo(np.sin(2 * np.pi * hz * np.arange(int(seconds * rate)) / rate))


def kicks(seconds=2.0):
    """Four drum hits with a bass, a click and a long noisy tail."""
    t = np.arange(int(seconds * RATE / 4)) / RATE
    noise = np.random.default_rng(1).normal(0, 1, len(t))
    hit = np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.12) + 0.3 * noise * np.exp(-t / 0.15)
    return stereo(np.tile(hit, 4))


def band_level(x, low, high, rate=RATE):
    power = np.sum(np.abs(np.fft.rfft(x, axis=0)) ** 2, axis=1)
    hz = np.fft.rfftfreq(len(x), 1 / rate)
    return 10 * np.log10(power[(hz >= low) & (hz < high)].sum() + 1e-20)


def joins(x):
    """True if the step from the end to the start is an ordinary one."""
    steps = np.abs(np.diff(np.concatenate([x, x[:1]]), axis=0)).max(axis=1)
    return steps[-1] <= np.percentile(steps, 99.9) + 1e-9


# ── Inaudible low energy ────────────────────────────────────────


def test_low_energy_and_offset_are_removed_and_the_rest_stays():
    heard = 0.2 * tone(100) + 0.1 * tone(3000)
    out = without_rumble(Audio(heard + 0.3 + 0.5 * tone(2), RATE)).data
    assert abs(out.mean()) < 1e-9
    assert band_level(out, 1, 10) < band_level(0.5 * tone(2), 1, 10) - 39
    for low, high in ((90, 110), (2000, 4000)):
        assert band_level(out, low, high) == pytest.approx(band_level(heard, low, high), abs=0.01)


def test_nothing_sounds_before_a_hit():
    """A filter that also works backwards would ripple in the silence."""
    x = np.zeros((RATE, 2))
    x[RATE // 2 :] = kicks(2.0)[: RATE // 2]
    out = without_rumble(Audio(x, RATE)).data
    assert np.abs(out[RATE // 4 : RATE // 2]).max() < 1e-3 * np.abs(out).max()


def test_a_bass_that_is_cut_off_at_the_end_leaves_no_trace_at_the_start():
    x = np.zeros((3 * RATE, 2))
    x[RATE:] = 0.8 * tone(45)
    x = x[: -RATE // 100]  # stops in the middle of a period
    for offset in (0, 0.3):
        out = without_rumble(Audio(x + offset, RATE)).data
        assert np.abs(out[: RATE // 2]).max() < 0.005
    material = prepare(Audio(x, RATE), "x", 120)
    assert not material.abrupt and np.abs(material.audio.data[: RATE // 2]).max() < 0.005


def test_a_loop_stays_a_loop_and_audible_bass_keeps_its_level():
    for hz, loss in ((30, 0.78), (40, 0.26), (60, 0.05)):
        x = tone(hz)
        x = np.roll(x, 300, axis=0)  # a loop may start anywhere in a period
        out = without_rumble(Audio(x, RATE)).data
        assert joins(out)
        assert db(np.std(out) / np.std(x)) == pytest.approx(-loss, abs=0.02)


@pytest.mark.parametrize("load", (lambda a: prepare(a, "x", 120), analyze))
def test_every_way_to_load_removes_it_and_says_so(load):
    drums = drum_loop(sr=RATE)
    offset = Audio(drums.data + 0.4, RATE)
    clean, dirty = load(drums), load(offset)
    assert abs(dirty.audio.data.mean()) < 1e-6
    assert np.abs(dirty.audio.data - clean.audio.data).max() < 1e-6
    assert any("too low to be heard" in n for n in dirty.notes)
    assert not any("too low to be heard" in n for n in clean.notes)


def test_a_recording_with_nothing_but_an_offset_is_silent():
    with pytest.raises(ValueError, match="silent"):
        prepare(Audio(np.full((RATE, 2), 0.5), RATE))


# ── Loudness and audibility ─────────────────────────────────────


@pytest.mark.parametrize("rate", (44100, 48000, 96000))
def test_loudness_of_the_reference_tone(rate):
    """BS.1770: a tone of 997 hertz at full scale in one channel is -3.01 LUFS."""
    x = tone(997, rate=rate)
    x[:, 1] = 0
    assert loudness(x, rate) == pytest.approx(-3.01, abs=0.03)
    assert loudness(x / 10, rate) == pytest.approx(-23.01, abs=0.03)


def test_loudness_ignores_pauses():
    x = np.concatenate([tone(997), np.zeros((4 * RATE, 2))])
    assert loudness(x, RATE) == pytest.approx(loudness(tone(997), RATE), abs=0.6)


def test_audibility_knows_what_covers_a_sound():
    noise = stereo(np.random.default_rng(0).normal(0, 0.1, 2 * RATE))
    quiet = 0.01 * tone(1000)
    alone = audibility([quiet, np.zeros_like(quiet)], RATE)
    assert alone == [pytest.approx(1.0), 0.0]
    far, near = (audibility([quiet, tone(hz)], RATE)[0] for hz in (8000, 900))
    assert far > 0.6 > 0.05 > near
    levels = [audibility([v * tone(1000), noise], RATE)[0] for v in (0.001, 0.01, 0.1)]
    assert levels == sorted(levels) and levels[0] < INAUDIBLE < levels[2]
    assert in_words(levels[0]) == "practically inaudible" and in_words(1) == "clearly audible"


# ── Making room ─────────────────────────────────────────────────


@pytest.fixture(scope="module")
def covered():
    """Drums, and a much quieter tone with overtones."""
    layer = sum(tone(hz) / k for k, hz in enumerate((220, 440, 880, 1760), 1))
    return [0.7 * kicks(), 0.002 * layer]


def test_make_room_reaches_the_goal_and_keeps_the_drums(covered):
    before = audibility(covered, RATE)
    after = make_room(covered, RATE, 0.5)
    heard = audibility(after, RATE)
    assert before[1] < INAUDIBLE
    assert heard[1] == pytest.approx(wanted_audibility(0.5, 2), abs=0.03)
    # The bass and the first 20 milliseconds of the drums hardly change.
    assert abs(band_level(after[0], 30, 120) - band_level(covered[0], 30, 120)) < 0.2
    first = int(0.02 * RATE)
    assert abs(db(np.std(after[0][:first]) / np.std(covered[0][:first]))) < 0.5
    assert all(joins(x) for x in after)


def test_more_room_makes_the_covered_layer_more_audible(covered):
    heard = [
        audibility(make_room(covered, RATE, a), RATE)[1]
        for a in (0, 0.4, 0.7, 1)
    ]
    assert heard == sorted(heard) and heard[-1] > heard[0] + 0.05


def test_layers_that_can_be_heard_stay_exactly_as_they_are(covered):
    equal = [0.3 * tone(100), 0.05 * tone(3000)]
    for tracks, amount in ((equal, 0.5), (equal, 1.0), (covered, 0.0)):
        out = make_room(tracks, RATE, amount)
        assert all(np.array_equal(a, b) for a, b in zip(tracks, out))


def test_silent_layers_and_a_single_layer_are_no_problem():
    silent = np.zeros((RATE, 2))
    for tracks in ([silent, silent], [silent, tone(300, 1.0)], [tone(300, 1.0)]):
        out = make_room(tracks, RATE, 1)
        assert all(np.isfinite(x).all() for x in out)
        assert np.array_equal(out[0], tracks[0])


# ── Less crowding ───────────────────────────────────────────────


def test_choke_shortens_only_what_rings_over_the_next_start():
    x = np.ones((1000, 2))
    assert choked(x, 400, 0, 10) is x and choked(x, 1000, 1, 10) is x
    lengths, energy = [], []
    for choke in (0.1, 0.5, 0.75, 1.0):
        out = choked(x, 400, choke, 10)
        assert np.all(out[:400] == 1) and np.all(np.diff(out[400:, 0]) < 0)
        lengths.append(len(out))
        energy.append(out.sum())
    assert lengths == [1000, 1000, 600, 410] and energy == sorted(energy, reverse=True)
    assert np.all(x == 1)


def test_time_until_the_next_start_goes_around_the_loop():
    events = [Event(at, 1, 0) for at in (0, 100, 102, 700)]
    assert until_next(events, 1000, 5) == [100, 600, 598, 300]
    assert until_next(events[:1], 1000, 5) == [1000]


def test_the_weakest_hits_go_first():
    events = [Event(at * 10, 10, 0) for at in range(8)]
    level = [0, -20, -5, -21, -1, -19, -5, -22]
    kept = [thinned(events, level, share, 10) for share in (0, 0.25, 0.5, 1)]
    assert kept == [list(range(8)), [0, 1, 2, 4, 5, 6], [0, 2, 4, 6], [0]]
    assert thinned(events, [0] * 8, 0.5, 10) == [0, 2, 4, 6]  # equal: the beat stays
    assert thinned([], [], 0.5, 10) == []


def test_crowding_controls_in_a_loop_of_one_recording():
    # Hits that ring long, played twice as fast as they were recorded.
    t = np.arange(RATE // 2) / RATE
    hits = np.concatenate([g * np.sin(2 * np.pi * 200 * t) * np.exp(-t / 0.4) for g in (1, 0.3) * 4])
    pieces = cut(prepare(Audio(hits, RATE), "x", 120), CutSettings("hits"))
    settings = SliceSettings(tempo=240, bars=1)
    plain = render(pieces, settings)
    settings.set("order.thin", 0.5)
    settings.set("treat.choke", 1)
    sparse = render(pieces, settings)
    assert len(sparse.events) == (len(plain.events) + 1) // 2
    strongest = {e.piece % 2 for e in sparse.events}
    assert strongest == {0}


def test_a_piece_is_only_stopped_by_its_own_pattern(sets):
    """Each pattern is a track of its own, also in an Audacity project."""
    settings = SliceSettings(bars=1, variations=1, seed=4)
    settings.set("order.method", "euclid")
    settings.set("order.voices", 3)
    long = cut(prepare(bass_line(sr=RATE), "b", 120))
    settings.set("treat.choke", 1)
    made = make_slices(long, settings)[0]
    apart = 0.005 * RATE
    for number, voice in enumerate(made.voices):
        events = [e for e in made.events if e.voice == number]
        for e, gap in zip(events, until_next(events, len(voice), apart)):
            ring = min(gap, long.pieces[e.piece].length) - 0.01 * RATE
            heard = voice[(int(e.start) + np.arange(int(ring) - 400, int(ring))) % len(voice)]
            assert np.abs(heard).max() > 0.01


# ── Harshness ───────────────────────────────────────────────────


@pytest.mark.parametrize("rate", (44100, 96000))
def test_harshness_moves_the_harsh_range_at_equal_loudness(rate):
    x = 0.5 * (tone(100, rate=rate) + 0.3 * tone(700, rate=rate) + 0.1 * tone(3000, rate=rate))
    share = []
    for amount in (-1, -0.5, 0, 0.5, 1):
        y = set_harshness(x, rate, amount)
        assert loudness(y, rate) == pytest.approx(loudness(x, rate), abs=0.05)
        assert joins(y) and np.isfinite(y).all()
        share.append(band_level(y, 2000, 9000, rate) - band_level(y, 20, 20000, rate))
    assert share == sorted(share) and share[-1] - share[2] > 3 and share[2] - share[0] > 6
    assert set_harshness(x, rate, 0) is x


def test_harshness_adds_no_wrong_tones():
    """Overtones of 5000 hertz are at multiples of it. Anything else would be
    an overtone that was folded back at the end of the frequency range."""
    y = set_harshness(tone(5000), RATE, 1.0)
    power = np.abs(np.fft.rfft(y[:, 0])) ** 2
    hz = np.fft.rfftfreq(len(y), 1 / RATE)
    right = np.isclose(hz % 5000, 0, atol=1) | np.isclose(hz % 5000, 5000, atol=1)
    assert 10 * np.log10(power[~right].sum() / power.sum()) < -45


def test_harshness_does_not_depend_on_the_volume():
    x = kicks()
    assert np.allclose(set_harshness(x, RATE, 0.7) * 0.1, set_harshness(x * 0.1, RATE, 0.7), atol=1e-6)


# ── In the loop lab ─────────────────────────────────────────────


@pytest.fixture(scope="module")
def sets():
    drums = credited(drum_loop(sr=RATE), 1)
    bass = bass_line(sr=RATE)
    bass.data = bass.data * 0.001
    return [
        cut(prepare(drums, "drums.wav", 120)),
        cut(prepare(credited(bass, 2), "bass.wav", 120)),
    ]


def test_make_room_helps_the_played_mix_and_never_the_tracks(sets, tmp_path):
    settings = only("")
    plain = one(sets, settings)
    assert "practically inaudible" in plain.warnings[0] and "B practically" in plain.description
    assert np.allclose(sum(t.astype(float) for t in plain.tracks), plain.mix)
    assert "raise Make room" in plain.warnings[0]
    settings.room = 0.8
    helped = one(sets, settings)
    # This bass is so quiet that the largest changes are not enough for the goal.
    assert helped.audible[1] > 1.2 * plain.audible[1]
    assert all(np.array_equal(a, b) for a, b in zip(plain.tracks, helped.tracks))
    assert np.abs(helped.mix - plain.mix).max() > 1e-3 and np.abs(helped.mix).max() < 0.9
    # The files, the listening page and the Audacity project keep the two apart.
    summary = write_interactions([helped], tmp_path, sets, settings)
    files = {k: Audio.read(tmp_path / f).data for k, f in summary["variations"][0]["files"].items()}
    assert np.abs(files["track B"] - plain.tracks[1]).max() < 1e-6
    assert np.abs(files["mix"] - helped.mix).max() < 1e-6
    assert "do not add up" in (tmp_path / "index.html").read_text(encoding="utf-8")
    path = save_project(tmp_path, summary, summary["variations"], mix=True)
    *stems, mix = read_project(path)["tracks"]
    for track, wanted in zip([*stems, mix], [*plain.tracks, plain.mix]):
        assert np.abs(track["clips"][0]["data"] - wanted).max() < 1e-6


def test_the_warning_only_suggests_what_is_still_possible(sets):
    settings = only("")
    settings.recordings[1].volume = -24
    settings.room = 1.0
    (warning,) = one(sets, settings).warnings
    assert "practically inaudible" in warning
    assert "raise Make room" not in warning and "raise its volume" in warning


def test_all_controls_together_keep_the_loop_and_the_sum(sets, tmp_path):
    settings = only("rhythm")
    for name, value in {"a.treat.harshness": 0.6, "b.treat.harshness": -0.6,
                        "a.order.thin": 0.3, "b.treat.choke": 0.8}.items():
        settings.set(name, value)
    made = make_interactions(sets, settings)
    write_interactions(made, tmp_path, sets, settings)
    entry = json.loads((tmp_path / "loops.json").read_text(encoding="utf-8"))["variations"][0]
    assert set(entry["audibility"]) == {"A", "B"} and "Harshness: A +0.6, B -0.6" in entry["description"]
    assert all(joins(x.astype(float)) for x in made[0].tracks)
    # The files themselves add up, apart from the rounding to 24 bits.
    parts = [Audio.read(tmp_path / f).data for k, f in entry["files"].items() if k != "mix"]
    assert np.abs(sum(parts) - Audio.read(tmp_path / entry["files"]["mix"]).data).max() < 1e-6


def test_thinning_one_track_does_not_change_the_other(sets):
    settings = only("rhythm")
    plain = one(sets, settings)
    settings.set("a.order.thin", 0.5)
    sparse = one(sets, settings)
    assert len(sparse.events[0]) < len(plain.events[0]) and sparse.events[1] == plain.events[1]


def test_harshness_of_one_recording_keeps_the_voices(sets):
    settings = SliceSettings(bars=1, variations=1)
    settings.set("order.method", "euclid")
    settings.set("order.voices", 2)
    settings.set("treat.harshness", 0.5)
    made = make_slices(sets[0], settings)[0]
    assert np.allclose(sum(made.voices), made.mix) and "harshness +0.5" in made.description


@pytest.mark.parametrize("name, value", [
    ("room", 1.1), ("a.treat.harshness", -2), ("a.treat.choke", 2),
    ("b.order.thin", -0.1),
])
def test_bad_values_are_refused(sets, name, value):
    settings = only("")
    settings.set(name, value)
    with pytest.raises(ValueError, match=name.rpartition(".")[2]):
        settings.validate()


def test_command_line(tmp_path):
    a = drum_loop(sr=RATE).write(tmp_path / "a.wav")
    b = bass_line(sr=RATE).write(tmp_path / "b.wav")
    words = ["--interact", str(a), str(b), "--bars", "1", "--compare", "chance", "--variations", "1",
             "--set", "room=0.5", "--set", "a.treat.harshness=-0.5", "--out", str(tmp_path / "o")]
    assert cli.main(words) == 0
    done = json.loads((tmp_path / "o" / "loops.json").read_text(encoding="utf-8"))
    assert done["settings"]["room"] == 0.5
