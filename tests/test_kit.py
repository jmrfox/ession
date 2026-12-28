"""Tests for song kits: from a folder of recordings to one Audacity project.

The recordings are synthetic. The tests check numbers such as lengths,
levels and repeats, and not whether a sound is good.
"""

import json

import numpy as np
import pytest
import soundfile as sf
from aup_reader import read_project

from ession.audio import Audio
from ession.kit import GROUPS, SOUNDS, KitSettings, Recipe, build, make_again, make_kit
from ession.kit import listen as hearing
from ession.kit.bench import Bench
from ession.kit.choose import Measured, choose, likeness, measure, quality
from ession.kit.cli import main
from ession.kit.recipes import MIX, Planner, draw_plan, shares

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


@pytest.fixture(scope="module")
def sounds(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sounds")
    save(folder, "beat one.wav", drums(), artist="someone", comment="beat by someone, CC-BY")
    save(folder, "low tone.flac", np.stack([tone(), tone(hz=220.5)], axis=1))
    save(folder, "machine.wav", hiss())
    save(folder, "knock.wav", knock(), rate=RATE)
    (folder / "damaged.wav").write_bytes(b"not sound" * 40)
    (folder / "song.m4a").write_bytes(b"\0" * 100)
    (folder / "notes.txt").write_text("hello")
    return folder


COUNT = 10
SETTINGS = dict(sounds=COUNT, bars=1, workers=1)


@pytest.fixture(scope="module")
def kit(sounds, tmp_path_factory):
    told = []
    made = make_kit([sounds], tmp_path_factory.mktemp("out"), KitSettings(**SETTINGS, stems=True),
                    lambda share, text: told.append((share, text)), "my kit")
    made.told = told
    return made


@pytest.fixture(scope="module")
def heard(sounds):
    return build.listen_to([sounds], KitSettings(workers=1))[0]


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


def test_a_kind_can_be_corrected(sounds):
    kinds = {"machine.wav": "changing", "beat one.wav": "texture"}
    heard, _ = build.listen_to([sounds], KitSettings(workers=1, kinds=kinds))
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
    assert hearing.inaudible(material.audio) < 0.01


def test_short_names_leave_out_what_many_files_share():
    names = hearing.short_names(["1__a__dusty-drone-99.wav", "2__b__dusty-kick.wav", "3__c__dusty-bell.wav",
                                 "drone.wav", "4__d__general-metal-hall-with-a-warning-alarm.wav",
                                 "fake guitar one shot.wav", "sample 7.wav", "myOldSynth.flac"])
    assert list(names.values()) == ["drone", "kick", "bell", "drone 2", "metal alarm", "guitar", "sample", "Synth"]


def test_the_tempo_fits_most_loops():
    def loop(name, tempo, certainty=1.0):
        return hearing.Heard(name, "", "loop", 0, 8, 8, "auto", tempo, certainty, "", 20, 0, 0, 0, None, 0, 0, 0)
    tempo, origin = hearing.choose_tempo([loop("a", 80), loop("b", 160.5), loop("c", 115)])
    assert tempo in (160, 160.5) and origin.startswith("from")
    assert hearing.choose_tempo([], 99) == (99, "typed")
    assert hearing.choose_tempo([])[0] == 120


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
    assert "Convert" in kit.summary["skipped"]["song.m4a"]


def test_stems_are_the_tracks(kit):
    files = sorted(kit.stems.glob("*.wav"))
    tracks = {t["name"]: t["clips"][0]["data"] for t in read_project(kit.project)["tracks"]}
    assert len(files) == len(tracks)
    for file in files[:3]:
        assert np.allclose(Audio.read(file).data, tracks[file.stem], atol=1e-6)


def test_progress_runs_from_start_to_end(kit):
    shares_ = [s for s, _ in kit.told]
    assert shares_ == sorted(shares_) and shares_[-1] == 1


def test_the_same_seed_gives_the_same_set_and_another_seed_another(kit, sounds, tmp_path):
    def content(made):
        return [t["clips"][0]["data"] for t in read_project(made.project)["tracks"]]
    same = make_kit([sounds], tmp_path, KitSettings(**SETTINGS), name="a")
    assert [s["tracks"] for s in same.summary["sounds"]] == [s["tracks"] for s in kit.summary["sounds"]]
    assert all(np.array_equal(a, b) for a, b in zip(content(same), content(kit), strict=True))
    other = make_kit([sounds], tmp_path, KitSettings(sounds=3, bars=1, workers=1, seed=2), name="a")
    seeds = {(s["maker"], s["seed"]) for s in kit.summary["sounds"]}
    assert not seeds & {(s["maker"], s["seed"]) for s in other.summary["sounds"]}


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
    made = make_kit([sounds], tmp_path, KitSettings(sounds=5, bars=1, workers=1, groups=("bass", "hits")))
    assert any("broken on purpose" in d["reason"] for d in made.summary["dropped"])
    assert made.summary["sounds"] and all(s["maker"] != "bass" for s in made.summary["sounds"])


def test_several_processes_and_a_process_that_dies():
    crew = build.Crew(2)
    with crew:
        out = dict(crew.run(_work, [3, -1, 4], lambda why: why))
    assert out[0] == 9 and out[2] == 16 and "stopped" in out[1]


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
def workshop(sounds, heard, tmp_path_factory):
    folder = tmp_path_factory.mktemp("work")
    for h in heard:
        assert not isinstance(build._hear(build._HearJob(h.name, h.path, str(folder), RATE, [0])), str)
    return Bench(folder, 120, RATE)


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
    ramp = np.stack([tone(2, 110.25)] * 2, axis=1) * np.linspace(0, 1, bar)[:, None]
    assert problem(ramp + 0.4 * np.linspace(0, 1, bar)[:, None]) == "its end does not lead into its start"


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
    code = main([str(sounds), "--out", str(tmp_path), "--name", "x", "--sounds", "3", "--bars", "1",
                 "--groups", "drums,hits", "--workers", "1"])
    assert code == 0 and (tmp_path / "x_seed1.aup3").is_file()
    assert "song.m4a" in caplog.text
    assert main(["--again", str(tmp_path / "x_seed1.json"), "--sounds", "1", "--workers", "1",
                 "--set", "nonsense=1"]) == 2
    assert main([str(sounds), "--listen", "--workers", "1", "--kind", "knock.wav=tonal"]) == 0
    assert "knock.wav: tonal" in caplog.text
    assert main([str(tmp_path / "nothing")]) == 2


# ── The page ────────────────────────────────────────────────────


def test_the_page_keeps_dropped_files_beside_the_project(sounds, tmp_path):
    from ession.kit import gui

    dropped = [str(sounds / "knock.wav"), str(sounds / "beat one.wav")]
    settings = KitSettings(sounds=2, bars=1, workers=1, groups=("hits",))
    for _ in range(2):
        text, rows = gui.run("", dropped, "", settings, lambda *_: None, tmp_path)
    assert "kit_seed1_2.aup3" in text and rows
    assert sorted(p.name for p in (tmp_path / "kit" / "recordings").iterdir()) == ["beat one.wav", "knock.wav"]
    with pytest.raises(ValueError, match="Type a folder"):
        gui.run("", None, "", settings, lambda *_: None, tmp_path)
    with pytest.raises(ValueError, match="plain name"):
        gui.run("", dropped, "../x", settings, lambda *_: None, tmp_path)
