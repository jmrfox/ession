"""Tests for the page on which a person plays, changes and writes out the sounds of a kit."""

import json
import shutil

import numpy as np
import pytest
import soundfile as sf
from aup_reader import read_project
from test_kit import developed, kit, marked, sounds  # noqa: F401 (the shared small kits)

from ession.kit import KitSettings, make_again, make_kit
from ession.kit import workbench
from ession.kit.gui_workbench import Desk
from ession.kit.workbench import Workbench, Workers, _marked, another, changed, controls


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    """The tests keep no prepared recordings in the project folder."""
    monkeypatch.setattr(workbench, "STORE", tmp_path / "store")
    return tmp_path / "store"


@pytest.fixture
def copied(kit, tmp_path):  # noqa: F811
    """The list and the project of the small kit, in a folder in which a test may write."""
    for path in (kit.listing, kit.project):
        shutil.copy(path, tmp_path)
    return tmp_path / kit.listing.name


def read(files):
    return [sf.read(f, always_2d=True, dtype="float32")[0] for f in files]


def track_data(track):
    return track["clips"][0]["data"].astype(np.float32)


def test_the_sounds_are_those_of_the_project_also_without_it(copied, tmp_path):
    bench = Workbench(copied, tmp_path / "work", Workers(inside=True))
    tracks = {t["name"]: track_data(t) for t in read_project(bench.project)["tracks"]}
    for number in bench.entries:
        for name, data in zip(bench.names(number), read(bench.original(number)), strict=True):
            assert np.array_equal(data, tracks[name])
    # Without the project, a sound is made again from the list, and is the same.
    bench.project.unlink()
    alone = Workbench(copied, tmp_path / "work2", Workers(inside=True))
    number = next(n for n, r in alone.recipes.items() if r.group == "pairs")
    for name, data in zip(alone.names(number), read(alone.original(number)), strict=True):
        assert np.array_equal(data, tracks[name])


def test_a_changed_sound_is_written_as_it_was_heard(copied, tmp_path):
    before = copied.with_suffix(".aup3").read_bytes()
    bench = Workbench(copied, tmp_path / "work", Workers(inside=True))
    number = next(n for n, r in bench.recipes.items() if r.group == "drums")
    original = read(bench.original(number))
    files, _ = bench.change(number, {"harshness": 0.8, "pitch": -5})
    heard = read(files)
    assert [len(x) for x in heard] == [len(x) for x in original]
    assert not np.array_equal(heard[0], original[0])
    made = bench.write([(number, "changed"), (number, "original")], stems=True)
    tracks = read_project(made.project)["tracks"]
    assert len(tracks) == 2 * len(original) == len({t["name"] for t in tracks})
    assert all(t["mute"] and t["clips"][0]["offset"] == 0 for t in tracks)
    for track, data in zip(tracks, original + heard, strict=True):
        assert np.array_equal(track_data(track), data)
        assert np.array_equal(read([made.stems / f"{track['name']}.wav"])[0], data)
    assert copied.with_suffix(".aup3").read_bytes() == before
    # The new list can be opened again, and the command line makes the same sound from it.
    again = Workbench(made.listing, tmp_path / "work2", Workers(inside=True))
    assert np.array_equal(read(again.original(2))[0], heard[0])
    repeated = make_again(made.listing, [2], tmp_path / "again", workers=1)
    assert np.array_equal(track_data(read_project(repeated.project)["tracks"][0]), heard[0])


def test_a_structural_recording_keeps_the_order_of_its_hits(marked, tmp_path):  # noqa: F811
    made = make_kit([marked], tmp_path, KitSettings(sounds=3, bars=1, workers=1, groups=("drums",), structure=("even",)))
    structure, bench = made.summary["structure"], Workbench(made.listing, tmp_path / "work", Workers(inside=True))
    assert structure
    for recipe in (r for r in bench.recipes.values() if r.sources[0] in structure):
        for seed in range(5):
            new = another(recipe, bench.old["recordings"], bench.old["settings"], bench.tempo, seed)
            assert (new.sources, new.group) == (recipe.sources, recipe.group)
            for density in (-1, 1):
                own = changed(new, {"density": density}).values["own"]
                own = own if isinstance(own, dict) else own[0]
                assert own["order.method"] == "original" and "structure.passage" in own
                assert not {"chance.stutter", "chance.reverse", "chance.stretch", "chance.echo"} & set(own)


def test_only_controls_with_an_effect_are_offered(kit):  # noqa: F811
    from ession.kit import Recipe

    known = Recipe.__dataclass_fields__
    for entry in kit.summary["sounds"]:
        recipe = Recipe(**{k: v for k, v in entry.items() if k in known})
        found = controls(recipe)
        assert {"harshness", "pitch"} <= set(found)
        assert not (recipe.group == "hits" and "density" in found)
        if "density" in found:
            assert changed(recipe, {"density": -1}).values != changed(recipe, {}).values
    assert _marked("Drums 03 beat") == "Drums 03 changed beat"
    assert _marked("Pair 03a changed beat") == "Pair 03a changed 2 beat"


def test_the_page_answers_and_names_a_missing_recording(copied, tmp_path):
    listed = json.loads(copied.read_text(encoding="utf-8"))
    number, name = listed["sounds"][0]["number"], listed["sounds"][0]["sources"][0]
    next(r for r in listed["recordings"] if r["name"] == name)["path"] = str(tmp_path / "gone.wav")
    copied.write_text(json.dumps(listed), encoding="utf-8")
    desk = Desk(tmp_path / "work", Workers(inside=True))
    opened = desk.answer({"what": "open", "path": str(copied)})
    assert opened["missing"] == [name] and len(opened["sounds"]) == len(listed["sounds"])
    asked = {"kit": opened["kit"], "number": number}
    assert desk.answer({"what": "sound", "version": "original", **asked})["files"]  # it can still be played
    assert name in desk.answer({"what": "change", **asked, "values": {"pitch": -5}})["error"]
    assert "Mark" in desk.answer({"what": "write", **asked, "chosen": [], "stems": False})["error"]
    assert "not the list" in desk.answer({"what": "open", "path": str(copied.with_suffix(".aup3"))})["error"]


def test_calm_and_intense_versions_are_played_and_written(developed, tmp_path):  # noqa: F811
    # Whether such a small kit gets versions of its own is left to chance, so one sound is asked for them.
    listed = json.loads(developed.listing.read_text(encoding="utf-8"))
    entry = next(e for e in listed["sounds"] if e["maker"] == "drums-kept")
    entry["values"]["versions"] = {"calm.leave_out": 0.2, "calm.softness": 0.3, "intense.add": 1, "intense.harshness": 0.4}
    wished = tmp_path / "wished.json"
    wished.write_text(json.dumps(listed), encoding="utf-8")
    listing = make_again(wished, [entry["number"]], tmp_path, workers=1).listing
    desk = Desk(tmp_path / "work", Workers(inside=True))
    cards = desk.answer({"what": "open", "path": str(listing)})["sounds"]
    number = next(c["number"] for c in cards if c["version"] == "calm")
    own = [c for c in cards if c["number"] == number]
    assert [c["version"] for c in own] == ["calm", "original", "intense"]
    assert not own[0]["controls"] and own[1]["controls"]
    bench = desk.open[1]
    tracks = {t["name"]: track_data(t) for t in read_project(bench.project)["tracks"]}
    heard = {c["version"]: read(bench.files(number, c["version"]))[0] for c in own}
    assert all(np.array_equal(heard[c["version"]], tracks[c["names"][0]]) for c in own)
    # Written without the normal sound, the version can still be opened and, without the project, made again.
    made = bench.write([(number, "calm")])
    made.project.unlink()
    again = Workbench(made.listing, tmp_path / "work2", Workers(inside=True))
    assert again.names(1) == [] and list(again.extras(1)) == ["calm"]
    assert np.array_equal(read(again.files(1, "calm"))[0], heard["calm"])


def test_prepared_recordings_are_kept_and_the_store_stays_small(copied, tmp_path, store, monkeypatch):
    bench = Workbench(copied, tmp_path / "work", Workers(inside=True))
    recording = next(iter(bench.recordings.values()))
    workbench._prepare(str(bench.folder), bench.rate, recording)
    kept = {p.name: p.read_bytes() for p in store.iterdir()}
    assert len(kept) == 2
    monkeypatch.setattr(workbench.listen, "load", lambda *_: pytest.fail("it was prepared twice"))
    (tmp_path / "work2").mkdir()
    workbench._prepare(str(tmp_path / "work2"), bench.rate, recording)
    assert sorted(p.read_bytes() for p in (tmp_path / "work2").iterdir()) == sorted(kept.values())
    monkeypatch.setattr(workbench, "STORE_BYTES", max(map(len, kept.values())))
    workbench._tidy()
    assert len(list(store.iterdir())) == 1
