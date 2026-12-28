"""Tests for writing Audacity projects.

The files are read back by ``aup_reader``, which is written separately from
the code under test. These tests do not start Audacity. That Audacity 4.0.2
and 3.7.9 open such a file was checked by hand.
"""

import json
import sqlite3

import numpy as np
import pytest
import soundfile as sf
from aup_reader import read_project
from test_looplab import drone, drum_loop

from ession import Audio
from ession.audacity import BLOCK, Track, summarize, write_project
from ession.looplab import cli, session
from ession.looplab.project import save_project
from ession.looplab.session import Favourite

SR = 44100


def noise(samples, channels=1, sr=SR, seed=0):
    return Audio(np.random.default_rng(seed).uniform(-0.9, 0.9, (samples, channels)), sr)


def test_every_setting_and_sample_is_read_back(tmp_path):
    tracks = [
        Track("Drums", noise(5000, 2), 0.5, -1.0, 0.0),
        Track("Bass é 低音 🎵 <&>", noise(2 * BLOCK + 7, 1, 48000, 1), 1.5, 0.25, 1.23456789),
        Track("Mix", noise(1, 2, SR, 2), muted=True),
        Track("Empty", noise(0)),
    ]
    tags = {"title": "Test", "artist": "me", "comment": "by someone -- License", "genre": ""}
    path = write_project(tmp_path / "new" / "a b.aup3", tracks, 133.7, 48000, tags)
    project = read_project(path)
    assert project["header"] == [0x41554459, 0x03070000]
    assert (project["tempo"], project["rate"]) == (133.7, 48000)
    assert project["tags"] == {"TITLE": "Test", "ARTIST": "me", "COMMENTS": "by someone -- License"}
    assert len(project["tracks"]) == 4
    for track, read in zip(tracks, project["tracks"]):
        assert (read["name"], read["gain"], read["pan"]) == (track.name, track.volume, track.pan)
        assert (read["mute"], read["rate"]) == (track.muted, track.audio.sample_rate)
        if len(track.audio):
            (clip,) = read["clips"]
            assert np.array_equal(clip["data"], track.audio.data.astype(np.float32))
            assert abs(clip["offset"] - track.start) <= 0.5 / track.audio.sample_rate
            at = clip["offset"] * track.audio.sample_rate
            assert at == pytest.approx(round(at), abs=1e-6)
            assert clip["rawAudioTempo"] == 133.7 and clip["clipStretchRatio"] == 1
    assert project["tracks"][3]["clips"] == []
    assert [p.name for p in path.parent.iterdir()] == ["a b.aup3"]


@pytest.mark.parametrize("bits", [16, 24])
@pytest.mark.parametrize("fmt", ["wav", "flac"])
def test_a_long_file_is_read_in_parts_without_loss(tmp_path, bits, fmt):
    audio = noise(BLOCK + 1000, 2)
    audio.bit_depth = bits
    file = audio.write(tmp_path / f"long.{fmt}")
    path = write_project(tmp_path / "p.aup3", [Track("Long", file)])
    (clip,) = read_project(path)["tracks"][0]["clips"]
    assert np.array_equal(clip["data"], Audio.read(file).data)


@pytest.mark.parametrize("length", [1, 255, 256, 257, 65536, 65537, 150_000, BLOCK])
def test_summaries_against_a_plain_calculation(length):
    x = noise(length).data[:, 0].astype(np.float32)
    low, high, rms, fine, coarse = summarize(x)
    assert (low, high) == (x.min(), x.max())
    assert rms == pytest.approx(np.sqrt(np.mean(x.astype(float) ** 2)))
    for raw, size in ((fine, 256), (coarse, 65536)):
        rows = np.frombuffer(raw, "<f4").reshape(-1, 3)
        parts = [x[i:i + size] for i in range(0, length, size)]
        assert len(rows) == -(-length // 65536) * (65536 // size)
        expected = [(p.min(), p.max(), np.sqrt(np.mean(p.astype(float) ** 2))) for p in parts]
        assert np.allclose(rows[:len(parts)], expected, rtol=1e-5)
        largest = np.finfo(np.float32).max
        assert (rows[len(parts):] == (largest, -largest, 0)).all()


def test_an_existing_project_is_only_replaced_when_told(tmp_path):
    path = tmp_path / "p.aup3"
    path.write_bytes(b"work of the person")
    with pytest.raises(FileExistsError, match="already exists"):
        write_project(path, [Track("a", noise(10))])
    assert path.read_bytes() == b"work of the person"
    # A replacement that fails leaves the old file as it was.
    broken = Audio(np.array([0.0, np.nan]))
    with pytest.raises(ValueError, match="not finite"):
        write_project(path, [Track("a", noise(10)), Track("b", broken)], overwrite=True)
    assert path.read_bytes() == b"work of the person"
    changes = tmp_path / "p.aup3-wal"
    changes.write_bytes(b"x")
    with pytest.raises(FileExistsError, match="open in Audacity"):
        write_project(path, [Track("a", noise(10))], overwrite=True)
    changes.unlink()
    write_project(path, [Track("a", noise(10))], overwrite=True)
    assert len(read_project(path)["tracks"]) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["p.aup3"]


def test_a_project_that_cannot_be_replaced_is_explained(tmp_path):
    path = tmp_path / "p.aup3"
    path.mkdir()  # like a file that another program holds open, it cannot be replaced
    with pytest.raises(OSError, match="could not be replaced.*open in Audacity"):
        write_project(path, [Track("a", noise(10))], overwrite=True)
    assert [p.name for p in tmp_path.iterdir()] == ["p.aup3"]


def test_a_database_problem_is_reported_as_a_file_problem(tmp_path, monkeypatch):
    def full(*_):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr("ession.audacity._fill", full)
    with pytest.raises(OSError, match="disk is full"):
        write_project(tmp_path / "p.aup3", [Track("a", noise(10))])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("change, words", [
    ({"volume": -1}, "volume"), ({"volume": float("nan")}, "volume"), ({"pan": 1.1}, "position"),
    ({"start": -0.1}, "start"), ({"start": float("inf")}, "start"),
])
def test_bad_tracks_are_refused(tmp_path, change, words):
    with pytest.raises(ValueError, match=words):
        write_project(tmp_path / "p.aup3", [Track("a", noise(10), **change)])


def test_bad_projects_are_refused(tmp_path):
    good = [Track("a", noise(10))]
    for name, tracks, tempo, rate in (
        ("p.aup4", good, 120, SR), ("p.aup3", [], 120, SR), ("p.aup3", good, 0, SR),
        ("p.aup3", good, 120, 0),
    ):
        with pytest.raises(ValueError):
            write_project(tmp_path / name, tracks, tempo, rate)
    sf.write(tmp_path / "six.wav", np.zeros((10, 6)), SR)
    with pytest.raises(ValueError, match="6 channels"):
        write_project(tmp_path / "p.aup3", [Track("a", tmp_path / "six.wav")])
    assert [p.name for p in tmp_path.iterdir()] == ["six.wav"]


# ── Projects from the loop lab ──────────────────────────────────


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    folder = tmp_path_factory.mktemp("in")
    a, b = drum_loop(), drone(3.0)
    a.metadata = {"artist": "one", "comment": "drums by one -- License 1"}
    b.metadata = {"artist": "two", "comment": "drone by two -- License 2"}
    return a.write(folder / "my drums.wav"), b.write(folder / "drone.wav")


@pytest.fixture(scope="module")
def together(recordings, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "pair"
    assert cli.main([
        "--interact", *map(str, recordings), "--tempo-of", "A=120", "--timing-of", "B=none",
        "--bars", "1", "--preset", "rhythm", "--sweep", "rhythm.share", "0", "1",
        "--variations", "3", "--out", str(out),
    ]) == 0
    return out, json.loads((out / "loops.json").read_text(encoding="utf-8"))


def sound(folder, entry, layer):
    return Audio.read(folder / entry["files"][layer]).data


def test_one_named_track_for_each_recording(together, tmp_path):
    folder, summary = together
    entry = summary["variations"][1]
    path = save_project(folder, summary, [entry], tmp_path / "p.aup3")
    project = read_project(path)
    assert [t["name"] for t in project["tracks"]] == ["A my drums", "B drone"]
    assert project["tempo"] == entry["tempo_exact"] and project["rate"] == entry["sample_rate"]
    for track, layer in zip(project["tracks"], ("track A", "track B")):
        assert (track["gain"], track["pan"], track["mute"]) == (1, 0, False)
        assert np.array_equal(track["clips"][0]["data"], sound(folder, entry, layer))
    assert "License 1" in project["tags"]["COMMENTS"] and "License 2" in project["tags"]["COMMENTS"]
    assert project["tags"]["ARTIST"] == "one; two"


def test_the_mix_is_muted_and_only_there_when_asked(together, tmp_path):
    folder, summary = together
    entry = summary["variations"][0]
    project = read_project(save_project(folder, summary, [entry], tmp_path / "p.aup3", mix=True))
    assert [(t["name"], t["mute"]) for t in project["tracks"]] == [
        ("A my drums", False), ("B drone", False), ("mix (muted)", True),
    ]
    heard = sum(t["clips"][0]["data"] for t in project["tracks"] if not t["mute"])
    assert np.abs(heard - project["tracks"][2]["clips"][0]["data"]).max() < 1e-6


def test_command_puts_several_variations_one_after_another(together, tmp_path, caplog):
    folder, summary = together
    out = tmp_path / "both.aup3"
    base = ["--audacity", str(folder), "--choose", "3,1", "--out", str(out)]
    assert cli.main(base) == 0
    tracks = read_project(out)["tracks"]
    assert [t["name"] for t in tracks] == ["v3 A my drums", "v3 B drone", "v1 A my drums", "v1 B drone"]
    entry = summary["variations"][0]
    length = entry["samples"] / entry["sample_rate"]
    assert [t["clips"][0]["offset"] for t in tracks] == pytest.approx([0, 0, length, length])
    assert np.array_equal(tracks[2]["clips"][0]["data"], sound(folder, entry, "track A"))

    before = out.read_bytes()
    assert cli.main(base) == 2 and "--replace" in caplog.text
    assert out.read_bytes() == before
    assert cli.main([*base, "--mix", "--replace"]) == 0
    assert len(read_project(out)["tracks"]) == 6
    for bad in ([], ["--choose", "9"], ["--choose", "1,1"], ["--choose", "x"]):
        assert cli.main(["--audacity", str(folder), *bad]) == 2
    assert cli.main(["--audacity", str(tmp_path)]) == 2
    assert "loops.json" in caplog.text
    assert not list(folder.glob("*.aup3"))


@pytest.mark.parametrize("text, words", [
    ("{oops", "damaged"), ("{}", "expected contents"), ("[]", "expected contents"),
    ('{"variations": [{"variation": 1, "style": "x"}]}', "expected contents"),
])
def test_command_explains_an_unsuitable_list_of_loops(tmp_path, caplog, text, words):
    (tmp_path / "loops.json").write_text(text, encoding="utf-8")
    assert cli.main(["--audacity", str(tmp_path)]) == 2
    assert words in caplog.text and "loops.json" in caplog.text


def test_loops_from_one_recording(recordings, tmp_path):
    base = [str(recordings[0]), "--tempo", "120", "--bars", "1", "--variations", "1"]
    plain, voices = tmp_path / "plain", tmp_path / "voices"
    assert cli.main([*base, "--preset", "hits", "--out", str(plain)]) == 0
    assert cli.main(["--audacity", str(plain)]) == 0
    (track,) = read_project(plain / "plain_v1.aup3")["tracks"]
    assert track["name"] == "my drums" and not track["mute"]  # the mix is the only voice

    assert cli.main([*base, "--preset", "oneshot", "--out", str(voices)]) == 0
    entry = json.loads((voices / "loops.json").read_text(encoding="utf-8"))["variations"][0]
    assert len(entry["files"]) > 2
    assert cli.main(["--audacity", str(voices), "--choose", "1"]) == 0
    project = read_project(voices / "voices_v1.aup3")
    assert [t["name"] for t in project["tracks"]] == [f"my drums {k}" for k in entry["files"] if k != "mix"]
    assert "License 1" in project["tags"]["COMMENTS"]


def test_auto_kit_styles_with_different_tempos(recordings, tmp_path, caplog):
    out = tmp_path / "kit"
    assert cli.main(["--auto-kit", str(recordings[0]), "--bars", "1", "--variations", "1", "--out", str(out)]) == 0
    entries = json.loads((out / "loops.json").read_text(encoding="utf-8"))["variations"]
    assert [e["style"] for e in entries] == ["breakbeat", "techno"]
    assert cli.main(["--audacity", str(out), "--choose", "1"]) == 2 and "not clear" in caplog.text
    assert cli.main(["--audacity", str(out), "--choose", "techno 1"]) == 0
    assert cli.main(["--audacity", str(out), "--choose", "breakbeat 1, techno 1"]) == 2
    assert "different tempos" in caplog.text


def test_page_saves_a_project_with_a_favourite(together, tmp_path):
    folder, summary = together
    favourite = Favourite(session.LoopSet(1, folder, summary), summary["variations"][1])
    plain = session.save_favourite(favourite, tmp_path)
    assert not list(plain.glob("*.aup3"))
    saved, left, problem = session.save_favourites({"x": favourite}, ["x"], tmp_path, True, True)
    assert not left and not problem
    (path,) = saved[0].glob("*.aup3")
    assert len(read_project(path)["tracks"]) == 3
    # If the project cannot be written, no half folder stays behind.
    before = set(tmp_path.iterdir())
    broken = {**summary["variations"][1], "tempo_exact": 0}
    with pytest.raises(ValueError):
        session.save_favourite(Favourite(favourite.loops, broken), tmp_path, True)
    assert set(tmp_path.iterdir()) == before
