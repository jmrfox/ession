"""Tests for song kits: from a folder of recordings to one Audacity project.

The recordings are synthetic. The tests check numbers such as lengths,
levels and repeats, and not whether a sound is good.
"""

import json
import shutil
from collections import Counter

import numpy as np
import pytest
import soundfile as sf
from aup_reader import read_project
from conftest import save_m4a

from ession.audacity import Track, write_project
from ession.audio import Audio
from ession.kit import GROUPS, SOUNDS, KitSettings, Recipe, build, make_again, make_kit
from ession.kit import listen as hearing
from ession.kit.bench import Bench
from ession.kit.choose import Measured, audible, choose, likeness, measure, quality
from ession.kit.cli import main
from ession.kit.recipes import MIX, Planner, draw_plan, shares, unchanged
from ession.looplab.ordering import Grid, arrange

RATE = 44100


def noise(seconds, seed=0):
    return np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def drums(seconds=8.0, tempo=120, seed=0):
    """Low and bright hits on a steady grid."""
    out, step = np.zeros(int(seconds * RATE)), 15 / tempo
    t = np.arange(int(0.12 * RATE)) / RATE
    low, bright = np.sin(2 * np.pi * 70 * t) * np.exp(-30 * t), noise(0.12, seed) * np.exp(-60 * t) * 0.4
    for k in range(int(seconds / step)):
        sound = low if k % 8 in (0, 5) else bright if k % 4 == 2 else None
        if sound is not None:
            at = int(k * step * RATE)
            out[at : at + len(sound)] += sound[: len(out) - at]
    return out * 0.8


def tone(seconds=5.0, hz=220.0):
    t = np.arange(int(seconds * RATE)) / RATE
    return 0.3 * sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 6))


def hiss(seconds=6.0):
    """A sustained, coloured noise whose colour changes slowly."""
    x = np.cumsum(noise(seconds, 3))
    x = np.diff(x - np.convolve(x, np.ones(80) / 80, "same"), append=0)
    return 0.2 * x / np.abs(x).max() * (1 + np.sin(2 * np.pi * 0.4 * np.arange(len(x)) / RATE)) + tone(seconds, 311) * 0.1


def knock():
    t = np.arange(int(0.9 * RATE)) / RATE
    return 0.9 * np.sin(2 * np.pi * (60 + 90 * np.exp(-30 * t)) * t) * np.exp(-9 * t)


def save(folder, name, data, rate=RATE, **tags):
    audio = Audio(data, rate, 24)
    audio.metadata = tags
    return audio.write(folder / name)


def _sounds(folder):
    save(folder, "beat one.wav", drums(), artist="someone", comment="beat by someone, CC-BY")
    save(folder, "low tone.flac", np.stack([tone(), tone(hz=220.5)], axis=1))
    save(folder, "machine.wav", hiss())
    save(folder, "knock.wav", knock(), rate=RATE)
    (folder / "damaged.wav").write_bytes(b"not sound" * 40)
    (folder / "song.m4a").write_bytes(b"\0" * 100)
    (folder / "notes.txt").write_text("hello")
    return folder


# The projects and the analysed recordings are slow to make. So there are few of them, they are
# small, and all test processes share them. The groups that are missing here are in other kits below.
COUNT = 5
SETTINGS = dict(sounds=COUNT, bars=1, workers=1, versions=0, groups=("drums", "pairs", "hits", "instruments"))


@pytest.fixture(scope="module")
def sounds(shared):
    return shared("sounds", _sounds)


@pytest.fixture(scope="module")
def kit(sounds, shared):
    def make(folder):
        told = []
        made = make_kit([sounds], folder, KitSettings(**SETTINGS, stems=True),
                        lambda share, text: told.append((share, text)), "my kit")
        made.told = told
        return made
    return shared("kit", make)


@pytest.fixture(scope="module")
def heard(sounds, shared):
    return shared("heard", lambda _: build.listen_to([sounds], KitSettings(workers=1))[0])


# ── Listening ───────────────────────────────────────────────────


def test_kinds_are_guessed_from_the_sound(heard):
    kinds = {h.name: h.kind for h in heard}
    assert kinds["beat one.wav"] == "loop"
    assert kinds["low tone.flac"] == "tonal"
    assert kinds["knock.wav"] == "hit"
    beat = next(h for h in heard if h.kind == "loop")
    assert min(abs(np.log2(beat.tempo / 120) - k) for k in (-1, 0, 1)) < 0.02
    low = next(h for h in heard if h.name == "low tone.flac")
    assert low.pitch == pytest.approx(57, abs=0.5)  # the A of 220 hertz
    assert low.roles()["bass"] > 0.6 > low.roles()["rhythm"]


def test_the_name_decides_nothing_but_the_tempo(tmp_path):
    save(tmp_path, "drum loop.wav", tone())
    (heard,), _ = build.listen_to([tmp_path], KitSettings(workers=1))
    assert heard.kind == "tonal"


def test_an_m4a_file_is_used_like_any_other(tmp_path):
    path = save_m4a(tmp_path / "low.m4a", tone(), RATE, artist="someone")
    (heard,), skipped = build.listen_to([tmp_path], KitSettings(workers=1))
    assert not skipped and heard.kind == "tonal"
    assert heard.path == str(path.resolve())
    assert heard.whole == pytest.approx(len(tone()) / RATE, abs=0.03)
    assert heard.credit["artist"] == "someone"
    project = write_project(tmp_path / "x.aup3", [Track("low", path)], 120, RATE)
    data = read_project(project)["tracks"][0]["clips"][0]["data"]
    assert np.abs(data).max() > 0.1


def test_a_kind_can_be_corrected(sounds):
    kinds = {"machine.wav": "changing", "beat one.wav": "texture"}
    heard, _ = build.listen_to([sounds / name for name in kinds], KitSettings(workers=1, kinds=kinds))
    found = {h.name: h for h in heard}
    assert found["machine.wav"].kind == "changing" and found["machine.wav"].corrected
    assert found["beat one.wav"].tempo is None  # a texture has no tempo
    with pytest.raises(ValueError, match="nothing.wav"):
        build.listen_to([sounds], KitSettings(workers=1, kinds={"nothing.wav": "hit"}))


def test_only_a_part_of_a_long_file_is_used(tmp_path):
    long = np.concatenate([np.zeros(60 * RATE), np.tile(tone(5, 330), 24)])
    path = save(tmp_path, "long.wav", long)
    starts = {hearing.choose_start(path, [seed]) for seed in range(6)}
    assert len(starts) > 1 and min(starts) > 20  # another seed, another loud part
    part = hearing.read_part(path, max(starts))
    assert part.duration <= 1.25 * hearing.WINDOW


def test_inaudible_movement_is_removed(tmp_path):
    t = np.arange(4 * RATE) / RATE
    path = save(tmp_path, "rumble.wav", 0.8 * np.sin(2 * np.pi * 3 * t) + 0.1 * tone(4))
    material = hearing.load("rumble.wav", path, 0, RATE)
    power = np.abs(np.fft.rfft(material.mono)) ** 2
    # It was 99 percent of the energy.
    assert power[np.fft.rfftfreq(len(material.mono), 1 / RATE) < 10].sum() < 0.25 * power.sum()


def test_short_names_leave_out_what_many_files_share():
    names = hearing.short_names(["1__a__dusty-drone-99.wav", "2__b__dusty-kick.wav", "3__c__dusty-bell.wav",
                                 "drone.wav", "4__d__general-metal-hall-with-a-warning-alarm.wav",
                                 "fake guitar one shot.wav", "sample 7.wav", "myOldSynth.flac"])
    assert list(names.values()) == ["drone", "kick", "bell", "drone 2", "metal alarm", "guitar", "sample", "Synth"]


def test_the_tempo_fits_most_loops():
    def loop(name, tempo, certainty=1.0):
        return hearing.Heard(name, "", "loop", 0, 8, 8, "auto", tempo, certainty, "", 20, 0, 0, 0, None, 0, 0, 0, 0)
    tempo, origin = hearing.choose_tempo([loop("a", 80), loop("b", 160.5), loop("c", 115)])
    assert tempo in (160, 160.5) and origin.startswith("from")
    assert hearing.choose_tempo([], 99) == (99, "typed")
    assert hearing.choose_tempo([])[0] == 120
    # 160 is played at 160 and 100 at 80, because 160 at 200 would be hectic.
    assert hearing.choose_tempo([loop("a", 100), loop("b", 160)])[0] == 160


# ── The finished project ────────────────────────────────────────


def test_the_project_holds_what_the_list_says(kit):
    project = read_project(kit.project)
    listed = [name for s in kit.summary["sounds"] for name in s["tracks"]]
    assert [t["name"] for t in project["tracks"]] == listed
    assert len(kit.summary["sounds"]) == COUNT
    assert project["tempo"] == pytest.approx(kit.summary["tempo_exact"])
    assert "beat by someone, CC-BY" in project["tags"]["COMMENTS"]
    assert json.loads(kit.listing.read_text(encoding="utf-8")) == kit.summary


def test_every_track_starts_at_zero_is_muted_and_lasts_whole_bars(kit):
    project = read_project(kit.project)
    rate = project["rate"]
    bar = round(rate * 240 / project["tempo"])
    tracks = iter(project["tracks"])
    for entry in kit.summary["sounds"]:
        for _ in entry["tracks"]:
            track = next(tracks)
            (clip,) = track["clips"]
            assert track["mute"] and clip["offset"] == 0
            assert len(clip["data"]) == entry["bars"] * bar
    groups = [s["group"] for s in kit.summary["sounds"]]
    assert groups == sorted(groups, key=list(GROUPS).index)


def test_levels_are_sensible(kit):
    for track in read_project(kit.project)["tracks"]:
        data = track["clips"][0]["data"]
        peak = np.abs(data).max()
        assert 0.02 < peak < 0.8, track["name"]


def test_every_recording_is_used_and_none_dominates(kit):
    used = {r["name"]: r["used"] for r in kit.summary["recordings"]}
    assert len(used) == 4 and min(used.values()) >= 1
    assert max(used.values()) < COUNT
    assert set(kit.summary["skipped"]) == {"damaged.wav", "song.m4a"}
    assert "damaged" in kit.summary["skipped"]["song.m4a"]


def test_stems_are_the_tracks(kit):
    files = sorted(kit.stems.glob("*.wav"))
    tracks = {t["name"]: t["clips"][0]["data"] for t in read_project(kit.project)["tracks"]}
    assert len(files) == len(tracks)
    for file in files[:3]:
        assert np.allclose(Audio.read(file).data, tracks[file.stem], atol=1e-6)


def test_progress_runs_from_start_to_end(kit):
    shares_ = [s for s, _ in kit.told]
    assert shares_ == sorted(shares_) and shares_[-1] == 1


def test_the_same_seed_gives_the_same_set_and_versions_only_add_tracks(kit, sounds, tmp_path, monkeypatch):
    def content(made):
        return {t["name"]: t["clips"][0]["data"] for t in read_project(made.project)["tracks"]}
    assert not any("versions" in s for s in kit.summary["sounds"])  # it was made with 0
    # These short sounds have few weak hits. The limits that they miss are tested in test_versions.py.
    monkeypatch.setattr(build.versions, "_check", lambda *_: None)
    monkeypatch.setattr(build.versions, "_nearest", lambda features, others: np.inf)
    same = make_kit([sounds], tmp_path, KitSettings(**{**SETTINGS, "versions": 2}), name="a")
    new, old = content(same), content(kit)
    assert [name for name in new if name in old] == list(old)
    assert all(np.array_equal(new[name], old[name]) for name in old)
    entry = next(s for s in same.summary["sounds"] if "versions" in s)
    calm, normal, intense = entry["tracks"]  # they stand next to each other
    assert calm.split()[:3] == [*normal.split()[:2], "calm"] and intense.split()[:3] == [*normal.split()[:2], "intense"]
    assert len(new) == len(old) + 2 * sum("versions" in s for s in same.summary["sounds"])
    assert new[calm].shape[0] == new[normal].shape[0] == new[intense].shape[0]
    again = content(make_again(same.listing, [entry["number"]], tmp_path, workers=1))
    assert len(again) == 3 and all(np.array_equal(a, new[name]) for a, name in zip(again.values(), entry["tracks"]))
    plain = make_again(same.listing, [entry["number"]], tmp_path, workers=1, with_versions=False)
    assert len(content(plain)) == 1


def test_another_seed_gives_another_set(sounds, tmp_path):
    # Two small kits that differ only in their seed.
    small = dict(sounds=2, bars=1, workers=1, groups=("hits",))
    one, two = (make_kit([sounds / "knock.wav"], tmp_path, KitSettings(**small, seed=n)).summary for n in (1, 2))
    seeds = [{s["seed"] for s in made["sounds"] + made["dropped"]} for made in (one, two)]
    assert seeds[0] and seeds[1] and not seeds[0] & seeds[1]


def test_a_sound_can_be_made_again_or_varied(kit, tmp_path):
    entry = next(s for s in kit.summary["sounds"] if s["group"] == "drums")
    first = read_project(kit.project)["tracks"]
    old = next(t for t in first if t["name"] == entry["tracks"][0])["clips"][0]["data"]
    again = make_again(kit.listing, [entry["number"]], tmp_path, workers=1)
    assert np.array_equal(read_project(again.project)["tracks"][0]["clips"][0]["data"], old)
    varied = make_again(kit.listing, [entry["number"]], tmp_path, variations=3, workers=1)
    assert varied.project != again.project
    new = [t["clips"][0]["data"] for t in read_project(varied.project)["tracks"]]
    assert np.array_equal(new[0], old) and len(new) == 3
    with pytest.raises(ValueError, match="no sound 99"):
        make_again(kit.listing, [99], tmp_path)


def test_one_failing_sound_does_not_stop_the_rest(sounds, tmp_path, monkeypatch):
    def fail(bench, recipe):
        raise RuntimeError("broken on purpose")
    monkeypatch.setitem(SOUNDS, "bass", SOUNDS["bass"]._replace(make=fail))
    files = [sounds / "beat one.wav", sounds / "low tone.flac"]
    made = make_kit(files, tmp_path, KitSettings(sounds=2, bars=1, workers=1, groups=("bass", "changes")))
    assert any("broken on purpose" in d["reason"] for d in made.summary["dropped"])
    assert made.summary["sounds"] and all(s["maker"] != "bass" for s in made.summary["sounds"])


def test_several_processes_and_a_process_that_dies(monkeypatch):
    repaired = []  # the repair itself is tested in test_compiled.py
    monkeypatch.setattr(build.compiled, "repair", lambda: repaired.append(1))
    crew = build.Crew(2)
    with crew:
        out = dict(crew.run(_work, [3, -1, 4], lambda why: why))
    assert out[0] == 9 and out[2] == 16 and "stopped" in out[1]
    assert repaired == [1]


def _work(number):
    if number < 0:
        import os
        os._exit(1)
    return number**2


def test_places_without_usable_sound(tmp_path):
    with pytest.raises(ValueError, match="no sound file"):
        make_kit([tmp_path], tmp_path / "out")
    sf.write(tmp_path / "silent.wav", np.zeros(RATE), RATE)
    with pytest.raises(ValueError, match="silent"):
        make_kit([tmp_path], tmp_path / "out", KitSettings(workers=1))
    with pytest.raises(ValueError, match="no file or folder"):
        make_kit([tmp_path / "missing"], tmp_path / "out")


@pytest.mark.parametrize("wrong", [
    {"sounds": 1000}, {"bars": 3}, {"wild": 2}, {"tempo": 5}, {"groups": ()}, {"kinds": {"a": "b"}},
])
def test_wrong_settings_are_explained(wrong):
    with pytest.raises(ValueError):
        KitSettings(**wrong).validate()


# ── Kinds of sounds ─────────────────────────────────────────────


@pytest.fixture(scope="module")
def workshop(sounds, heard, shared):
    def prepare(folder):
        for h in heard:
            assert not isinstance(build._hear(build._HearJob(h.name, h.path, str(folder), RATE, [0])), str)
        return folder
    return Bench(shared("workshop", prepare), 120, RATE)


def test_every_kind_of_sound_has_a_place_in_the_mix():
    assert set(MIX) == set(SOUNDS) and {part.group for part in MIX.values()} == set(GROUPS)
    assert {part.role for part in MIX.values()} <= set(hearing.ROLES)


@pytest.mark.parametrize("name", list(SOUNDS))
def test_every_kind_of_sound_lasts_whole_bars(name, workshop, heard):
    planner = Planner(heard, 2, 0.5, 3)
    recipe = SOUNDS[name].plan(planner)
    recipe = Recipe(**json.loads(json.dumps(recipe.as_dict())))  # a recipe survives being saved
    tracks = SOUNDS[name].make(workshop, recipe)
    assert len(tracks) == (2 if recipe.group == "pairs" else 1)
    for data in tracks.values():
        assert data.shape == (recipe.bars * workshop.bar, 2)
        assert np.isfinite(data).all()
    assert any(np.abs(d).max() > 1e-4 for d in tracks.values())


def test_a_loop_breaks_up_in_the_middle_and_returns(workshop):
    values = {"cut.method": "hits", "order.phrase": 1, "order.change": 1.0, "order.alike": 0.0,
              "treat.fit": "cut", "chance.reverse": 1.0}
    sound = workshop.breaking("beat one.wav", values, 8, 1).mean(axis=1).reshape(8, -1)
    alike = [np.corrcoef(sound[0], bar)[0, 1] for bar in sound]
    assert alike[4] < 0.5 and alike[4] < alike[1] and alike[4] < alike[7]


def test_a_hit_starts_at_once_and_ends_in_silence(workshop):
    sound = np.abs(workshop.hit("knock.wav", {"cut.method": "energy", "cut.count": 2, "cut.whole": True}, 0, 1)).max(axis=1)
    assert np.argmax(sound > 0.3 * sound.max()) < 0.02 * RATE
    assert sound[-1] == 0


# ── Choosing ────────────────────────────────────────────────────


def recipe(group="drums", sources=("a",)):
    return Recipe({"drums": "drums", "bass": "bass"}[group], group, "", list(sources), 2, 1)


def test_bad_candidates_are_recognized():
    bar = RATE * 2
    beat = np.stack([drums(4)] * 2, axis=1)
    slow = build.slow_copy(drums(4), RATE)

    def problem(data, sources=None):
        return measure({"": data}, recipe(), RATE, bar, sources or {}).problem
    assert problem(beat) == ""
    assert problem(np.zeros((bar, 2))) == "it is silent"
    assert problem(np.full((bar, 2), np.nan)) == "it is damaged"
    assert "noise" in problem(0.2 * np.stack([noise(2)] * 2, axis=1))
    assert "recording" in problem(0.3 * beat, {"a": slow})  # also at another volume
    once = np.zeros((2 * bar, 2))
    once[: RATE // 4] = beat[: RATE // 4]
    assert "too little" in problem(once)
    t = np.arange(bar) / RATE
    ramp = np.stack([0.6 * np.cos(2 * np.pi * 110 * t) * np.linspace(0, 1, bar)] * 2, axis=1)
    assert problem(ramp) == "its end does not lead into its start"


def test_what_is_too_low_to_be_heard_is_removed():
    t = np.arange(4 * RATE) / RATE

    def wave(hz, gain=0.5):
        return gain * np.stack([np.sin(2 * np.pi * hz * t)] * 2, axis=1)
    beat = np.stack([drums(4)] * 2, axis=1)
    mixed = audible(beat + wave(12), RATE)
    assert np.sum((mixed - audible(beat, RATE)) ** 2) < 0.05 * np.sum(beat**2)
    assert np.std(audible(wave(50), RATE)) > 0.8 * np.std(wave(50))  # a bass stays
    assert not np.any(audible(wave(3), RATE))
    low = {"": audible(wave(25), RATE)}
    assert "too low" in measure(low, recipe(), RATE, 2 * RATE, {}).problem


def test_a_bass_that_is_not_low_is_dropped(tmp_path):
    """Only a few moments of this bright recording have a clear pitch, so moving it down does not make it a bass."""
    bright = np.diff(noise(6), append=0) * 0.2 * (np.sin(2 * np.pi * 2 * np.arange(6 * RATE) / RATE) > 0)
    bright[: 2 * RATE] += tone(2)
    save(tmp_path, "bright.wav", bright)
    name = "bright.wav"
    job = build._HearJob(name, str(tmp_path / name), str(tmp_path), RATE, [0])
    assert not isinstance(build._hear(job), str)
    own = {"cut.method": "equal", "cut.count": 24, "treat.transpose": -12, "treat.fit": "cut", "order.method": "shuffle"}
    bright_bass = Recipe("bass", "bass", "", [name], 2, 1, {"own": own})
    made = build._make(build._MakeJob(0, bright_bass, str(tmp_path), 120.0, RATE))
    assert made.problem == "it is not low enough for a bass" and not made.files
    assert build._make(build._MakeJob(0, bright_bass, str(tmp_path), 120.0, RATE, test=False)).files  # asked for by name
    bright_bass.group = "percussion"
    assert build._make(build._MakeJob(0, bright_bass, str(tmp_path), 120.0, RATE)).files
    assert "Bass" in build._empty({"drums": 2, "bass": 1}, ["drums"])[0]


def test_names_that_differ_only_in_capitals_get_a_number(tmp_path):
    paths = [tmp_path / "a" / "Kick.wav", tmp_path / "b" / "kick.wav", tmp_path / "c" / "kick (2).wav"]
    names = hearing.unique_names(paths)
    assert list(names.values()) == paths
    assert len({n.lower() for n in names}) == 3


def test_a_file_that_breaks_off_is_explained(tmp_path):
    path = save(tmp_path, "tone.flac", tone(3))
    whole = path.read_bytes()
    path.write_bytes(whole[: len(whole) // 2] + bytes(3000))
    assert build._hear(build._HearJob("tone.flac", str(path), str(tmp_path), RATE, [0])) \
        == "it is damaged and cannot be read to its end"


def test_likeness_finds_a_passage():
    x = noise(4, 1).astype(np.float32)
    assert likeness(0.1 * x[20000:40000], x) == pytest.approx(1, abs=0.01)
    assert likeness(noise(1, 2).astype(np.float32), x) < 0.2


def test_the_set_is_varied_and_without_twins():
    def at(*place):
        return Measured("", np.array(place, float), 0.5, 0.5, 0.8, {}, {})
    recipes = [recipe(sources=(s,)) for s in "aaaab"]
    measured = [at(0, 0), at(0, 0.01), at(5, 0), at(0, 5), at(0.5, 0.5)]
    kept, dropped = choose(recipes, measured, {"drums": 3}, ["a", "b"])
    assert len(kept) == 3 and 4 in kept  # the only sound of recording b
    assert not {0, 1} <= set(kept)
    assert set(dropped) == set(range(5)) - set(kept)


def test_no_kind_of_sound_fills_its_group():
    """The fills differ most from each other, but loops that develop get their places."""
    makers = ["fill"] * 6 + ["break-up", "morph", "swell"]
    recipes = [Recipe(m, "changes", "", ["a"], 2, 1) for m in makers]
    measured = [Measured("", np.array([9.0 * i, 0]), 0.5, 0.5, 0.8, {}, {}) for i in range(6)]
    measured += [Measured("", np.array([1.0, i]), 0.5, 0.5, 0.8, {}, {}) for i in range(1, 4)]
    kept, _ = choose(recipes, measured, {"changes": 4}, ["a"])
    assert {recipes[i].maker for i in kept} == {"fill", "break-up", "morph", "swell"}


def test_recordings_that_ring_on_are_recognized(tmp_path):
    def struck(fall):
        t = np.arange(int(2 * RATE)) / RATE
        one = np.sin(2 * np.pi * 330 * t) * np.exp(-fall * t)
        return np.tile(0.7 * one, 3)
    save(tmp_path, "bell.wav", struck(3.0))  # 60 decibels in 2.3 seconds
    save(tmp_path, "block.wav", struck(35.0))  # in 0.2 seconds
    save(tmp_path, "steady.wav", tone(5))
    heard, _ = build.listen_to([tmp_path], KitSettings(workers=1))
    ring = {h.name: h.ring for h in heard}
    assert ring["bell.wav"] == pytest.approx(2.3, rel=0.2)
    assert ring["block.wav"] < 0.4 and ring["steady.wav"] == 0
    roles = {h.name: h.roles()["ringing"] for h in heard}
    assert roles["bell.wav"] > 0.8 and max(roles["block.wav"], roles["steady.wav"]) < 0.1


def test_half_speed_doubles_the_distances(workshop):
    from ession.looplab.slicer import render
    settings = workshop.slice_settings(
        {"cut.method": "hits", "order.method": "original", "treat.fit": "cut"}, 4, 1)
    usual, slow = (render(workshop.pieces("beat one.wav", settings, 1, s), settings).events for s in (1, 2))
    assert len(slow) == pytest.approx(len(usual) / 2, abs=1)


def test_a_loop_without_long_pauses_is_preferred():
    dense, sparse = (Measured("", np.zeros(2), 0.5, 0.5, full, {}, {}) for full in (0.8, 0.27))
    assert quality(recipe(), dense) > 1.5 * quality(recipe(), sparse)


def test_groups_get_their_share_and_missing_recordings_a_place(heard):
    wanted = shares(20, tuple(GROUPS))
    assert sum(wanted.values()) == 20 and min(wanted.values()) >= 1
    names = [h.name for h in heard]
    plan = draw_plan(Planner(heard, 2, 0.5, 0), wanted, names)
    assert all(sum(n in r.sources for r in plan) >= 2 for n in names)


# ── The command ─────────────────────────────────────────────────


def test_command(sounds, tmp_path, caplog):
    caplog.set_level("INFO")
    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("knock.wav", "low tone.flac", "song.m4a"):
        shutil.copy2(sounds / name, folder)
    sounds = folder
    code = main([str(sounds), "--out", str(tmp_path), "--name", "x", "--sounds", "2", "--bars", "1",
                 "--groups", "drums,hits", "--workers", "1"])
    assert code == 0 and (tmp_path / "x_seed1.aup3").is_file()
    assert "song.m4a" in caplog.text
    assert main(["--again", str(tmp_path / "x_seed1.json"), "--sounds", "1", "--workers", "1",
                 "--set", "nonsense=1"]) == 2
    assert main([str(sounds), "--listen", "--workers", "1", "--kind", "knock.wav=tonal"]) == 0
    assert "knock.wav: tonal" in caplog.text
    assert main([str(tmp_path / "nothing")]) == 2


@pytest.mark.parametrize("extra, text", [
    (["--sounds", "abc"], "whole numbers after --sounds, not 'abc'"), (["--sounds", "3,7"], "belong to --again"),
    (["--out", "beat one.wav"], "is a file"), (["--again", "beat one.wav", "--sounds", "1"], "is not the list of a song kit"),
])
def test_wrong_input_is_explained_at_once(sounds, caplog, monkeypatch, extra, text):
    monkeypatch.chdir(sounds)
    monkeypatch.setattr(build, "_hear_places", None)  # nothing may start
    assert main([str(sounds), *extra]) == 2
    assert text in caplog.text


def test_stopping_the_command_gives_a_clear_message(sounds, tmp_path, caplog, monkeypatch):
    def stop(*_):
        raise KeyboardInterrupt
    monkeypatch.setattr(build, "_make_all", stop)
    assert main([str(sounds), "--out", str(tmp_path / "x"), "--workers", "1"]) == 130
    assert "Stopped" in caplog.text and not (tmp_path / "x").exists()


# ── The page ────────────────────────────────────────────────────


def test_the_page_lists_the_files_to_mark(marked, tmp_path):
    from ession.kit import gui
    assert "beat one.wav" in gui.names_of(str(marked), None)
    assert gui.names_of("", None) == gui.names_of(str(marked / "nothing"), None) == []
    settings = KitSettings(sounds=1, bars=1, workers=1, groups=("drums",), structure=("beat one.wav",))
    (tmp_path / "kit" / "recordings").mkdir(parents=True)
    (tmp_path / "kit" / "recordings" / "beat one.wav").write_bytes(b"another file with this name")
    gui.run("", [str(marked / "beat one.wav")], "", settings, lambda *_: None, tmp_path)
    (listing,) = (tmp_path / "kit").glob("*.json")
    assert json.loads(listing.read_text(encoding="utf-8"))["structure"] == ["beat one (2).wav"]


def test_the_page_keeps_dropped_files_beside_the_project(sounds, tmp_path):
    from ession.kit import gui

    dropped = [str(sounds / "knock.wav"), str(sounds / "beat one.wav")]
    settings = KitSettings(sounds=1, bars=1, workers=1, groups=("hits",))
    for _ in range(2):
        text, rows = gui.run("", dropped, "", settings, lambda *_: None, tmp_path)
    assert "kit_seed1_2.aup3" in text and rows
    assert sorted(p.name for p in (tmp_path / "kit" / "recordings").iterdir()) == ["beat one.wav", "knock.wav"]
    with pytest.raises(ValueError, match="Type a folder"):
        gui.run("", None, "", settings, lambda *_: None, tmp_path)
    with pytest.raises(ValueError, match="plain name"):
        gui.run("", dropped, "../x", settings, lambda *_: None, tmp_path)


# ── Structural recordings ───────────────────────────────────────

HITS = (0, 3, 4, 7, 10, 12, 13, 18, 20, 23, 26, 28, 31)
"""Uneven places in sixteenth notes, over two bars."""


def uneven(tempo=120.0, turns=1, places=HITS):
    """A loop of two bars. Each hit has a pitch of its own, so its place in the order can be heard."""
    step = 15 / tempo
    out = np.zeros(round(32 * step * RATE) * turns)
    t = np.arange(int(0.09 * RATE)) / RATE
    for turn in range(turns):
        for i, k in enumerate(places):
            at = round((turn * 32 + k) * step * RATE)
            sound = np.sin(2 * np.pi * (300 + 60 * i) * t) * np.exp(-35 * t) * (1 if k % 4 == 0 else 0.6)
            out[at : at + len(t)] += sound[: len(out) - at]
    return 0.8 * out


def found_hits(sound, tones=None):
    """The start of every hit in seconds and its pitch in hertz."""
    mono = sound.mean(axis=1) if sound.ndim == 2 else sound
    block = RATE // 400
    level = np.abs(mono[: len(mono) // block * block]).reshape(-1, block).max(axis=1)
    level = level / level.max()
    before = np.concatenate([np.full(8, 0.0), level])
    out = []
    for i in range(len(level)):
        rises = level[i] > 0.25 and level[i] > 2.5 * before[i + 2 : i + 7].max()
        if rises and (not out or i * block / RATE - out[-1][0] > 0.05):
            part = mono[i * block : i * block + int(0.06 * RATE)]
            spectrum = np.abs(np.fft.rfft(part * np.hanning(len(part)), 8 * RATE // 10))
            out.append((i * block / RATE, float(np.argmax(spectrum) * 1.25)))
    return out


def _marked(folder):
    save(folder, "uneven 120 bpm.wav", uneven())
    save(folder, "beat one.wav", drums())
    loose = np.zeros(6 * RATE)
    for at in (0.0, 0.61, 1.02, 2.33, 2.71, 4.04, 5.2):
        loose[int(at * RATE) : int(at * RATE) + len(knock())] += knock()[: len(loose) - int(at * RATE)]
    save(folder, "loose.wav", 0.5 * loose)
    save(folder, "low tone.flac", tone())
    save(folder, "machine.wav", hiss())
    return folder


@pytest.fixture(scope="module")
def marked(shared):
    """Two steady loops, a recording without a steady rhythm, and two others."""
    return shared("marked", _marked)


def prepared(folder, work, structural):
    """Analyse all recordings of a folder. ``work`` gets the files that a bench needs."""
    heard = []
    for path in sorted(folder.iterdir()):
        heard.append(build._hear(build._HearJob(path.name, str(path), str(work), RATE, [0], structure=structural)))
        assert not isinstance(heard[-1], str)
    for h, label in zip(heard, hearing.short_names(h.name for h in heard).values()):
        h.label = label
    return heard


@pytest.fixture(scope="module")
def in_order(marked, shared):
    """Gives a bench with the prepared recordings, of which ``names`` are structural."""
    def prepare(folder):
        for part in ("plain", "structural"):
            (folder / part).mkdir()
        return folder, {part: prepared(marked, folder / part, part == "structural") for part in ("plain", "structural")}

    def bench(names, work, tempo=126.0):
        folder, both = shared("in-order", prepare)  # a new copy, which a test may change
        heard = [b if b.name in names else a for a, b in zip(both["plain"], both["structural"], strict=True)]
        for h in heard:
            for file in (folder / ("structural" if h.structure else "plain")).glob(f"{h.name}.*"):
                shutil.copy2(file, work)
        return heard, Bench(work, tempo, RATE)
    return bench


@pytest.mark.parametrize("tempo, tape, slow", [
    (100.0, False, 1), (120.0, True, 1), (150.0, False, 2), (100.0, True, 2), (150.0, True, 1),
])
def test_all_hits_keep_their_order_and_their_proportions(in_order, tmp_path, tempo, tape, slow):
    name = "uneven 120 bpm.wav"
    _, bench = in_order([name], tmp_path, tempo)
    values = unchanged(0.4, tape)
    bars = 2 * slow
    sound = np.pad(bench.track(name, values, bars, 1, slow).mean(axis=1), (441, 0))
    level = np.abs(sound) / np.abs(sound).max()
    pitches = []
    for k in range(32):
        at = k * bench.step * slow  # 10 milliseconds before the place of the hit
        part = level[at : at + 441 * 7]
        if k not in HITS:
            assert part.max() < 0.2
            continue
        assert part.max() > 0.3 and part[:220].max() < 0.3 * part.max()  # no sound before it
        assert np.argmax(part > 0.3 * part.max()) < 441 * 2.2
        spectrum = np.abs(np.fft.rfft(sound[at : at + 441 * 7] * np.hanning(441 * 7), RATE))
        pitches.append(np.argmax(spectrum))
    assert pitches == sorted(pitches) and pitches[-1] > 1.5 * pitches[0]  # the order of the recording


def test_a_short_recording_repeats_whole_and_a_long_one_gives_a_passage(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    # Two bars without the last beat: it is no exact loop, and still repeats after two bars.
    save(folder, "short 120 bpm.wav", uneven()[: int(3.3 * RATE)])
    long = np.concatenate([uneven(places=[0, 4, 8, 12, 16, 20, 24, 28][:n]) for n in (8, 7, 6, 5, 4, 3, 8, 7)])
    save(folder, "long 120 bpm.wav", long)
    prepared(folder, tmp_path, True)
    bench = Bench(tmp_path, 120.0, RATE)
    twice = [t for t, _ in found_hits(bench.track("short 120 bpm.wav", unchanged(0.0), 4, 1))]
    half = len(twice) // 2
    assert np.subtract(twice[half:], twice[:half]) == pytest.approx(np.full(half, 4.0), abs=0.01)
    counts = set()
    for passage in (0.0, 0.3, 0.6, 0.99):
        times = np.array([t for t, _ in found_hits(bench.track("long 120 bpm.wav", unchanged(passage), 4, 1))])
        assert np.abs(times / 0.5 - np.round(times / 0.5)).max() < 0.03 and times[0] < 0.02  # starts on a bar
        counts.add(len(times))
    assert len(counts) > 1
    # At half speed, four bars need two bars of the recording. The last two have seven hits, and those before eight.
    assert len(found_hits(bench.track("long 120 bpm.wav", unchanged(0.99, True), 4, 1, 2))) == 7


FIXED = {"order.change", "order.evolve", "order.phrase", "order.palette", "order.rests", "order.swing",
         "order.tightness", "order.rhythm", "order.step", "order.accent", "treat.move_chance", "treat.fit.stretch"}


def assert_settings(recipe, structure):
    """A structural recording leads, and no setting moves its hits."""
    used = [i for i, name in enumerate(recipe.sources) if name in structure]
    assert used == [0], recipe
    between = recipe.values.get("between", {})
    assert {between.get(f"{g}.direction", "ab") for g in ("rhythm", "match", "control", "imprint")} == {"ab"}
    own = own_values(recipe)
    assert own["order.method"] == "original" and own["cut.method"] == "hits" and not FIXED & set(own)
    assert not {f"chance.{e}" for e in ("stutter", "reverse", "stretch", "echo", "pitch")} & set(own)


def own_values(recipe):
    own = recipe.values["own"]
    return own[0] if isinstance(own, list) else own


def assert_untouched(recipe, bench):
    """The structural recording plays all its hits in order at their own times."""
    own = own_values(recipe)
    slow = recipe.values.get("slow", 1)
    name = recipe.sources[0]
    settings = bench.slice_settings(own, recipe.bars, recipe.seed)
    pieces = bench.pieces(name, settings, recipe.seed, slow, recipe.bars,
                          {k.removeprefix("structure."): v for k, v in own.items() if k.startswith("structure.")})
    events = arrange(pieces, pieces, settings.order, Grid(bench.step, recipe.bars), seed=recipe.seed)
    length = recipe.bars * bench.bar
    assert [e.piece for e in events] == [p.number for p in pieces.pieces]  # all of them, once, in order
    times = length / len(pieces.material.audio)
    assert [e.start for e in events] == pytest.approx([p.start * times for p in pieces.pieces], abs=2)
    tempo = bench.material(name).tempo
    if not own["structure.tape"]:
        assert times == pytest.approx(slow * tempo / bench.exact if tempo else slow, rel=1e-4) or times == 1


@pytest.mark.parametrize("structure", [
    ["uneven 120 bpm.wav", "beat one.wav"], ["loose.wav"],
    ["uneven 120 bpm.wav", "beat one.wav", "loose.wav", "low tone.flac", "machine.wav"],
], ids=["two", "loose", "all"])
def test_no_group_changes_a_structural_recording(in_order, tmp_path, structure):
    heard, bench = in_order(structure, tmp_path)
    led, seen = Counter(), set()
    for seed in (1, 2, 3):
        planner = Planner(heard, 2, 0.8, seed)
        groups = {g for g in GROUPS if any(k.group == g and planner.possible(n) for n, k in SOUNDS.items())}
        assert groups == set(GROUPS) if len(structure) < 5 else groups == {"drums", "percussion", "bass", "changes"}
        plan = draw_plan(planner, dict.fromkeys([g for g in GROUPS if g in groups], 3), [h.name for h in heard])
        for name in structure:
            assert sum(r.maker == "drums-kept" and r.sources == [name] for r in plan) == 2
        for r in plan:
            two = len(r.sources) > 1
            led[two and r.sources[0] in structure, two] += 1
            if set(r.sources) & set(structure):
                assert_settings(r, structure)
                if (r.maker, r.sources[0]) not in seen:  # cutting is slow, so once for each kind and recording
                    assert_untouched(r, bench)
                seen.add((r.maker, r.sources[0]))
            assert r.values.get("between", {}).get("match.direction", "ab") in ("ab", "ab,ba")
    if len(structure) < 5:
        assert 0.5 < led[True, True] / (led[True, True] + led[False, True]) < 0.9  # about 70 percent


# ── Instruments ─────────────────────────────────────────────────

PLAYED = [name for name, part in MIX.items() if part.group == "instruments"]


def test_only_recordings_that_ring_are_played(in_order, tmp_path):
    heard, _ = in_order(["uneven 120 bpm.wav"], tmp_path)
    rings = {h.name for h in heard if any(h.rings.values())}
    assert "low tone.flac" in rings and "beat one.wav" not in rings
    planner = Planner(heard, 2, 0.5, 1)
    for maker in PLAYED:
        assert planner.possible(maker) and planner.possible(maker, "low tone.flac")
        assert not planner.possible(maker, "beat one.wav")
        recipes = [SOUNDS[maker].plan(planner) for _ in range(60)]
        assert {r.sources[-1] for r in recipes} == rings - {"uneven 120 bpm.wav"}
        led = np.mean([r.sources[0] == "uneven 120 bpm.wav" for r in recipes])
        assert 0.5 < led < 0.9  # about 70 percent
        assert all("pattern" in r.values for r in recipes if len(r.sources) == 1 and "share" in r.values)


def test_a_leader_without_clear_hits_is_replaced(in_order, tmp_path):
    heard, bench = in_order(["machine.wav"], tmp_path)
    machine = next(h for h in heard if h.name == "machine.wav")
    machine.clear_hits = 0.0
    planner = Planner(heard, 2, 0.5, 1)
    for maker in ("instrument-drums", "instrument-bass"):
        assert not planner.possible(maker, "machine.wav")
        recipes = [SOUNDS[maker].plan(planner) for _ in range(20)]
        assert not any("machine.wav" in r.sources for r in recipes)
        assert {len(r.sources) for r in recipes} == {1, 2}
    driven = next(r for r in (SOUNDS["instrument-driven"].plan(planner) for _ in range(20)) if r.sources[0] == "machine.wav")
    assert np.abs(SOUNDS["instrument-driven"].make(bench, driven)[""]).max() > 0.01


def test_the_choice_is_spread_over_the_recordings_that_ring(heard):
    planner = Planner(heard, 2, 0.5, 1)
    for h in heard:
        planner.roles[h.name]["ring-bass"] = 0.9 if h is heard[0] else 0.6
    count = Counter(SOUNDS["instrument-bass"].plan(planner).sources[-1] for _ in range(20))
    assert len(count) == len(heard) and max(count.values()) <= 8


def test_a_kit_of_instruments_has_every_kind_and_says_what_it_is(marked, tmp_path):
    settings = KitSettings(sounds=4, bars=1, workers=1, groups=("instruments",), structure=("uneven",))
    files = [marked / name for name in ("uneven 120 bpm.wav", "low tone.flac", "machine.wav")]
    made = make_kit(files, tmp_path, settings).summary
    assert {s["maker"] for s in made["sounds"]} == set(PLAYED)
    assert all(s["tracks"][0].startswith("Instrument 0") for s in made["sounds"])
    assert all(s["low_share"] >= 0.5 for s in made["sounds"] if s["maker"] == "instrument-bass")
    assert max(max(s["peaks"]) for s in made["sounds"]) < 0.8


def test_instruments_come_on_top_and_leave_the_other_sounds_as_they_are(marked, tmp_path, monkeypatch):
    monkeypatch.setattr(KitSettings, "count", lambda self, files: 5)
    files = [marked / "beat one.wav", marked / "low tone.flac"]
    made = [make_kit(files, tmp_path / str(len(groups)), KitSettings(bars=1, workers=1, groups=groups)).summary["sounds"]
            for groups in (("hits",), ("hits", "instruments"))]
    without, with_them = ([{k: v for k, v in s.items() if k != "seconds"} for s in sounds] for sounds in made)
    assert with_them[: len(without)] == without
    assert {s["group"] for s in with_them[len(without) :]} == {"instruments"}


def test_without_a_ringing_recording_the_group_is_left_out(tmp_path):
    save(tmp_path, "beat.wav", drums())
    save(tmp_path, "beat two.wav", drums(seed=1, tempo=100))
    made = make_kit([tmp_path], tmp_path / "out", KitSettings(sounds=1, bars=1, workers=1, groups=("percussion", "instruments")))
    assert {s["group"] for s in made.summary["sounds"]} == {"percussion"}
    assert any("No recording rings clearly" in r for r in made.summary["remarks"])
    with pytest.raises(ValueError, match="No recording rings clearly"):
        make_kit([tmp_path], tmp_path / "out", KitSettings(bars=1, workers=1, groups=("instruments",)))


def test_structural_recordings_decide_the_tempo():
    def loop(name, tempo, structure=False, certainty=1.0, kind="loop"):
        return hearing.Heard(name, "", kind, 0, 8, 8, "auto", tempo, certainty, "", 20, 0, 0, 0, None, 0, 0, 0, 0,
                             structure=structure)
    others = [loop("a", 100), loop("b", 100), loop("c", 101)]
    assert hearing.choose_tempo([*others, loop("d", 133, True)]) == (133, "from d")
    assert hearing.choose_tempo([*others, loop("d", None, True, 0, "texture")])[0] in (100, 101)
    assert hearing.choose_tempo([*others, loop("d", 133, True)], 90) == (90, "typed")


def test_a_part_of_a_name_marks_a_file():
    names = ["1__a__crunchy-breakbeat.wav", "2__b__drum-loop.wav", "3__c__drum-hit.wav", "drum"]
    assert hearing.named(["Breakbeat", "drum-loop"], names) == names[:2]
    assert hearing.named(["drum"], names) == ["drum"]  # a whole name comes first
    with pytest.raises(ValueError, match="several files.*drum-loop.*drum-hit"):
        hearing.named(["drum-"], names)
    with pytest.raises(ValueError, match="not part of any.*breakbeat.*drum-hit"):
        hearing.named(["guitar"], names)


def test_a_suggestion_names_the_clear_rhythms(kit, marked, tmp_path):
    assert any("clearest steady rhythm" in r and "beat one.wav" in r for r in kit.summary["remarks"])
    with pytest.raises(ValueError, match="need another recording"):
        make_kit([marked / "beat one.wav"], tmp_path, KitSettings(workers=1, groups=("hits",), structure=("beat",)))


# ── The change halfway, the names and the number ────────────────


@pytest.fixture(scope="module")
def developed(marked, shared):
    """A kit of loops with four bars, so that each half has two."""
    settings = KitSettings(sounds=5, bars=4, workers=1, structure=("uneven",), stems=True,
                           groups=("drums", "bass", "pairs", "textures"))
    return shared("developed", lambda folder: make_kit([marked], folder, settings))


def _halves(kit):
    """For each track: its measurement, and the outlines of its two halves at one level."""
    from ession.kit.halfway import outline
    out = []
    for entry in kit.summary["sounds"]:
        for title, told in zip(entry["tracks"], entry["halfway"], strict=True):
            data = Audio.read(kit.stems / f"{title}.wav").data
            data = np.repeat(data, 2, axis=1)[:, :2] if data.shape[1] == 1 else data
            data = data / np.sqrt(np.mean(data**2))
            out.append((entry, told, *(outline(x, RATE, len(data) // entry["bars"]) for x in np.split(data, 2))))
    return out


def test_every_loop_changes_a_little_halfway(developed):
    from ession.kit.halfway import CHANGES, LARGEST, LARGEST_NEXT, ORDERED, SMALLEST, difference
    halves = _halves(developed)
    assert len(halves) >= 6  # five sounds, and a pair has two tracks
    for i, (entry, told, first, second) in enumerate(halves):
        own = difference(first, second)
        assert own == pytest.approx(told["decibels"], abs=0.3)
        assert SMALLEST * 0.8 <= own <= (LARGEST_NEXT if told["change"] == "goes on" else LARGEST) * 1.1
        assert told["change"] in ({*ORDERED, "goes on"} if "uneven.wav" in entry["sources"] else CHANGES)
        others = [difference(first, h[2]) for h in halves if h[0] is not entry]
        assert own < 0.6 * np.median(others)


@pytest.mark.parametrize("structure, groups", [
    (("uneven",), None), (("uneven", "loose"), ("drums", "imprints")),
    (("uneven", "beat", "loose", "low", "machine"), ("drums", "hits")),
], ids=["one", "two", "all"])
def test_a_kit_with_structural_recordings(marked, tmp_path, request, structure, groups):
    if groups:
        settings = KitSettings(sounds=len(structure) + 1, bars=1, workers=1, groups=groups, structure=structure)
        files = [marked] if len(structure) == 5 else [next(marked.glob(f"{n}*")) for n in (*structure, "low tone")]
        made = make_kit(files, tmp_path, settings).summary
    else:
        made = request.getfixturevalue("developed").summary
    kept = {s["sources"][0] for s in made["sounds"] if s["maker"] == "drums-kept"}
    assert kept == set(made["structure"]) == {r["name"] for r in made["recordings"] if r["structure"]}
    assert len(kept) == len(structure) and json.loads(json.dumps(made))["settings"]["structure"] == list(structure)
    for s in made["sounds"]:
        assert not set(s["sources"][1:]) & kept
    text = " ".join(made["remarks"])
    assert ("loose.wav has no steady rhythm" in text) == ("loose" in structure)
    assert ("Hit" in text) == (len(structure) == 5)


def test_hits_fills_and_loops_that_break_up_stay_as_they_are(heard):
    planner = Planner(heard, 8, 0.5, 1)
    recipes = draw_plan(planner, shares(60, tuple(GROUPS)), [])
    for recipe in recipes:
        assert ("halfway" in recipe.values) == (recipe.group not in ("hits", "changes"))
    assert {r.bars for r in recipes if r.group not in ("hits", "changes")} == {8}


@pytest.mark.parametrize("pitch, low", [(-24, True), (0, False)])
def test_a_track_is_called_low_only_if_it_is(workshop, heard, tmp_path, pitch, low):
    recipe = SOUNDS["pair-opened"].plan(Planner(heard, 2, 0.5, 1))
    name = recipe.values["heard"][1].removeprefix("low ")
    recipe.sources[1] = "low tone.flac"
    recipe.values["semitones"] = pitch
    recipe.values["start"] = 0.0
    made = build._attempt(build._MakeJob(1, recipe, str(workshop.folder), 120, RATE, test=False))
    assert (made.not_low == []) == low
    summary = {"rate": RATE, "tempo": 120}
    kit = build._write([(recipe, made)], summary, tmp_path, "x", KitSettings(), heard)
    (entry,) = kit.summary["sounds"]
    assert entry["tracks"][1].endswith(f"low {name}") == low and entry["title"].endswith(f"low {name}") == low
    assert entry["tracks"][1].endswith(name)


def test_the_usual_number_of_sounds():
    assert [KitSettings().count(n) for n in (1, 5, 20, 40)] == [40, 40, 52, 60]
    assert KitSettings(sounds=7).count(20) == 7 and KitSettings().bars == 8
    recorded = tuple(g for g in GROUPS if g != "instruments")
    for files, others, instruments in (17, 47, 5), (21, 54, 6), (29, 54, 6), (100, 54, 6):
        wanted = KitSettings().shares(files, tuple(GROUPS))
        assert wanted.pop("instruments") == instruments and sum(wanted.values()) == others
        assert wanted == shares(others, recorded)
    assert sum(KitSettings().shares(29, recorded).values()) == 60
    assert sum(KitSettings(sounds=70).shares(29, tuple(GROUPS)).values()) == 70
