"""Tests for the logic behind the loop lab's browser page.

They also start the real page once, on this computer only, to check that
it answers and that it hands out only its own files.
"""

import json
from dataclasses import replace

import httpx
import numpy as np
import pytest
import soundfile as sf
from conftest import save_m4a
from test_looplab import SR, drone, drum_loop

from ession import Audio
from ession.looplab import LAYERS, session
from ession.looplab.imprinting import USES
from ession.looplab.interaction import InteractionSettings
from ession.looplab.session import Favourite
from ession.looplab.slicer import PRESETS, SliceSettings

CREDIT = "crunchy by someone -- https://freesound.org/s/1/ -- License: Attribution 4.0"


@pytest.fixture(scope="module")
def gui():
    """The page's module. Importing gradio takes seconds, so only the processes that need it do so."""
    from ession.looplab import gui
    return gui


@pytest.fixture(scope="module")
def drum_file(tmp_path_factory):
    audio = drum_loop()
    audio.metadata = {"artist": "someone", "comment": CREDIT}
    return audio.write(tmp_path_factory.mktemp("in") / "my break.wav")


@pytest.fixture(scope="module")
def source(drum_file):
    return session.load_source(drum_file)


def settings(**changes):
    values = dict(
        style="techno", variations=1, bars="1", loop_tempo=None,
        density=0.5, destruction=0.3, drift=0, seed=0,
    )
    return session.loop_settings(**{**values, **changes})


@pytest.fixture(scope="module")
def loops(source, tmp_path_factory):
    return session.make_set(source, settings(), "wav", tmp_path_factory.mktemp("work"))


def test_typed_path_accepts_quotes_and_short_paths(tmp_path):
    assert session.typed_path(f' "{tmp_path}" ') == tmp_path
    assert session.typed_path("audio/x.wav") == session.PROJECT / "audio" / "x.wav"
    with pytest.raises(ValueError):
        session.typed_path('  ""')


def test_load_source_explains_bad_files(tmp_path):
    with pytest.raises(ValueError, match="no file"):
        session.load_source(tmp_path / "missing.wav")
    other = tmp_path / "notes.txt"
    other.write_text("hello")
    with pytest.raises(ValueError, match="Use a sound file"):
        session.load_source(other)


def test_load_source_reads_m4a(tmp_path):
    path = save_m4a(tmp_path / "phone.m4a", np.sin(np.arange(SR) / 5), SR)
    assert session.load_source(path).audio.sample_rate == SR


def test_load_source_explains_damaged_and_surround_files(tmp_path):
    damaged = tmp_path / "damaged.wav"
    damaged.write_bytes(b"this is not sound" * 50)
    with pytest.raises(ValueError, match="damaged.wav could not be read as sound"):
        session.load_source(damaged)
    surround = tmp_path / "surround.wav"
    sf.write(surround, np.zeros((SR, 6)), SR)
    with pytest.raises(ValueError, match="surround.wav has 6 channels"):
        session.load_source(surround)


def test_tempo_as_shown_keeps_the_estimate(source):
    estimate = source.analysis.tempo
    assert session.corrected(source, None) is source.analysis
    assert session.corrected(source, 0) is source.analysis
    assert session.corrected(source, round(estimate, 2)) is source.analysis


def test_corrected_tempo_moves_the_beats(source):
    fixed = session.corrected(source, 90)
    assert fixed.tempo == 90
    assert np.allclose(np.diff(fixed.beat_starts), 60 / 90 * SR, atol=1)
    assert source.analysis.tempo != 90  # the original is unchanged
    with pytest.raises(ValueError, match="between 40 and 300"):
        session.corrected(source, 20)


def test_tempo_can_be_given_to_a_source_without_hits(tmp_path):
    source = session.load_source(drone().write(tmp_path / "drone.wav"))
    assert source.analysis.tempo is None
    fixed = session.corrected(source, 100)
    assert fixed.beat_starts[0] == 0
    made = session.make_set(source, settings(style="breakbeat"), "wav", tmp_path, 75)
    assert made.summary["variations"][0]["tempo"] == 150


def test_loop_settings_from_the_controls():
    assert settings(style="both").styles == ("breakbeat", "techno")
    assert settings(style="techno").styles == ("techno",)
    assert settings(bars="auto", drift=0.5).resolved_bars() == 8
    assert settings(seed=None).seed == 0
    assert settings(loop_tempo=0).tempo is None
    with pytest.raises(ValueError, match="8 or 16"):
        settings(bars="4", drift=0.5)
    with pytest.raises(ValueError, match="seed"):
        settings(seed=-1)


def test_each_set_has_its_own_folder(source, tmp_path):
    first = session.make_set(source, settings(), "wav", tmp_path)
    second = session.make_set(source, settings(), "wav", tmp_path)
    assert (first.number, second.number) == (1, 2)
    assert first.folder != second.folder


def test_mp3_of_an_unusual_sample_rate_keeps_the_tempo(source, tmp_path):
    odd = drum_loop(sr=30000).write(tmp_path / "odd.wav")
    odd = session.load_source(odd)
    made = session.make_set(odd, settings(), "mp3", tmp_path / "work")
    entry = made.summary["variations"][0]
    assert Audio.read(made.folder / entry["files"]["mix"]).sample_rate == 44100
    assert made.summary["analysis"]["tempo_estimate"] == round(odd.analysis.tempo, 2)


@pytest.mark.parametrize("fmt", Audio.FORMATS)
def test_saved_favourite_has_every_layer_and_the_credit(source, tmp_path, fmt):
    made = session.make_set(source, settings(variations=2), fmt, tmp_path / "work")
    entry = made.summary["variations"][1]
    folder = session.save_favourite(Favourite(made, entry), tmp_path / "keep")
    assert set(entry["files"]) == {"mix", *LAYERS}
    expected = {*entry["files"].values(), "loops.json", "index.html"}
    assert {p.name for p in folder.iterdir()} == expected
    for name in entry["files"].values():
        assert (folder / name).read_bytes() == (made.folder / name).read_bytes()
        tags = Audio.read(folder / name).metadata
        assert tags["comment"] == CREDIT
        assert tags["artist"] == "someone"
    saved = json.loads((folder / "loops.json").read_text(encoding="utf-8"))
    assert saved["variations"] == [entry]


def test_saving_never_overwrites(loops, tmp_path):
    favourite = Favourite(loops, loops.summary["variations"][0])
    first = session.save_favourite(favourite, tmp_path)
    mix = first / favourite.entry["files"]["mix"]
    mix.write_bytes(b"changed by the person")
    second = session.save_favourite(favourite, tmp_path)
    assert second != first
    assert mix.read_bytes() == b"changed by the person"


def test_failed_save_leaves_no_half_folder(loops, tmp_path):
    entry = loops.summary["variations"][0]
    broken = replace(loops, folder=tmp_path / "gone")
    with pytest.raises(OSError):
        session.save_favourite(Favourite(broken, entry), tmp_path / "keep")
    assert list((tmp_path / "keep").iterdir()) == []


def test_a_save_that_stops_halfway_does_not_save_twice(loops, tmp_path):
    entry = loops.summary["variations"][0]
    broken = replace(loops, folder=tmp_path / "gone")
    marks = {
        "good": Favourite(loops, entry),
        "broken": Favourite(broken, entry),
        "not ticked": Favourite(loops, entry),
    }
    saved, left, problem = session.save_favourites(marks, ["good", "broken"], tmp_path / "keep")
    assert [p for p in (tmp_path / "keep").iterdir()] == saved
    assert len(saved) == 1
    assert list(left) == ["broken", "not ticked"]
    assert problem.startswith("broken could not be saved")
    assert len(marks) == 3  # the caller's own list is unchanged


def test_favourites_folder(tmp_path):
    assert session.favourites_folder(" ") == session.DEFAULT_FAVOURITES
    assert session.favourites_folder(str(tmp_path)) == tmp_path
    file = tmp_path / "file"
    file.write_text("x")
    with pytest.raises(ValueError, match="not a folder"):
        session.favourites_folder(str(file))


def test_description_and_drawing(source):
    text = session.describe(source, 90, None)
    assert CREDIT in text and "set by hand to 90 BPM" in text
    assert "techno at 135 BPM" not in text  # 90 doubles to 180, or stays: never 135
    waveform, rows = session.draw_source(source.analysis).axes
    drawn = sum(len(c.get_segments()) for c in rows.collections)
    assert drawn == len(source.analysis.hits)


def test_card_shows_the_exact_tempo_and_repeating_players(loops):
    from ession.looplab.gui_parts import card

    entry = loops.summary["variations"][0]
    text = card(loops, entry)
    assert f"{entry['tempo_exact']:.4f} BPM" in text
    assert text.count("<audio controls loop") == 4


def test_page_is_private_and_serves_only_its_work_folder(gui, loops, drum_file):
    page = gui.build_page(loops.folder.parent)
    assert page.analytics_enabled is False
    _, address, public = page.launch(
        **gui.LAUNCH, prevent_thread_lock=True, quiet=True,
        allowed_paths=[str(loops.folder.parent)],
    )
    try:
        assert address.startswith("http://127.0.0.1:")
        assert public is None
        assert page.server_name == "127.0.0.1"
        mix = loops.folder / loops.summary["variations"][0]["files"]["mix"]
        files = f"{address}gradio_api/file="
        assert httpx.get(address).status_code == 200
        # Gradio's list of earlier uses must be off.
        assert page.run_history is False
        assert httpx.get(files + mix.as_posix()).content == mix.read_bytes()
        assert httpx.get(files + drum_file.as_posix()).status_code == 403
    finally:
        page.close()


@pytest.fixture(scope="module")
def page(gui, tmp_path_factory):
    """One page for all tests that need no work folder of their own, because building it is slow."""
    return gui.build_page(tmp_path_factory.mktemp("page"))


def page_steps(page):
    """The Python functions behind the page, by name, and the default
    values of the slicer's controls."""
    # Both tabs have steps with the same names. The first tab comes first.
    steps = {f.name: f for f in reversed(page.fns.values())}
    values = [c.value for c in steps["recut"].inputs[1:]]
    return {name: f.fn for name, f in steps.items()}, values


def test_a_file_that_cannot_be_opened_closes_the_earlier_one(page, drum_file, tmp_path):
    steps, values = page_steps(page)
    *_, opened = steps["open_typed"](str(drum_file), "auto", 0, 0.5, 0, 0, *values)
    assert opened[0].name == drum_file.name
    assert len(opened[1].pieces) > 4 and CREDIT in opened[3]
    done = list(steps["open_typed"](str(tmp_path / "missing.wav"), "auto", 0, 0.5, 0, 0, *values))
    assert all(step[0] is None and step[1] is None and step[4] == "" for step in done)
    assert "could not be opened" in done[-1][3]
    assert "no file" in done[-1][3]


def test_page_cuts_excludes_and_makes(gui, page, drum_file, tmp_path):
    steps, values = page_steps(page)
    names = [c.label for c in page.fns[next(k for k, f in page.fns.items() if f.name == "recut")].inputs[1:]]
    *_, (_, opened, excluded, _, view) = steps["open_typed"](str(drum_file), "auto", 120, 0.5, 0, 0, *values)
    assert excluded == []
    data = json.loads(view)
    assert len(data["pieces"]) == len(opened.pieces) == 16
    played = Audio.read(data["file"])
    assert played.duration == pytest.approx(data["seconds"])

    # Nothing is cut again while the settings for cutting stay the same.
    assert steps["recut"](opened, *values)[0] == gui.gr.skip()
    values[names.index("Where to cut")] = "hits"
    values[names.index("Variations")] = 2
    with pytest.raises(gui.gr.Error, match="do not match"):
        list(steps["make"](opened, [], "hits", "wav", "auto", 120, 0.5, 0, 0, *values))
    opened, excluded, text, view = steps["recut"](opened, *values)
    assert "16 pieces" in text and json.loads(view)["id"] == opened.number

    event = gui.gr.SelectData(None, {"index": opened.number, "value": [0, 5, 99], "selected": True})
    assert steps["exclude"](opened, event) == [0, 5]
    old = gui.gr.SelectData(None, {"index": opened.number - 1, "value": [1], "selected": True})
    assert steps["exclude"](opened, old) == gui.gr.skip()

    *_, (loops, status) = steps["make"](opened, [0, 5], "hits", "wav", "auto", 120, 0.5, 0, 0, *values)
    assert status == "" and len(loops.summary["variations"]) == 2
    assert loops.summary["settings"]["excluded_pieces"] == [1, 6]
    played = {piece for v in loops.summary["variations"] for _, piece in v["order"]}
    assert not played & {1, 6}

    with pytest.raises(gui.gr.Error, match="not in use"):
        list(steps["make"](opened, [], "hits", "wav", "auto", 120, 0.5, 500, 0, *values))

    entry = loops.summary["variations"][0]
    folder = session.save_favourite(Favourite(loops, entry), tmp_path / "keep")
    saved = json.loads((folder / "loops.json").read_text(encoding="utf-8"))
    assert saved["variations"] == [entry] and saved["source_credit"]["comment"] == CREDIT
    assert (folder / "index.html").is_file()


def test_presets_fill_in_the_controls_and_hide_the_rest(page):
    steps, values = page_steps(page)
    labels = [c.label for c in next(f for f in page.fns.values() if f.name == "recut").inputs[1:]]
    help_text, *updates = steps["use_preset"]("oneshot")
    assert help_text == PRESETS["oneshot"].help
    by_label = dict(zip(labels, updates))
    assert by_label["Where to cut"]["value"] == "energy"
    assert by_label["Number of pieces"]["visible"] is True
    assert by_label["Grain length (milliseconds)"]["visible"] is False
    assert "value" not in by_label["Seed"]
    # Every setting of the slicer has a control on the page.
    assert len(labels) >= len(SliceSettings().values()) - 1  # reversing has no amount


def test_auto_kit_is_closed_by_default(gui, page):
    kit = next(
        b for b in page.blocks.values()
        if isinstance(b, gui.gr.Accordion) and "Auto kit" in b.label
    )
    assert kit.open is False and "in development" in kit.label


def test_favourite_steps_wait_for_each_other(gui, page):
    queues = {f.name: (f.concurrency_id, f.concurrency_limit) for f in page.fns.values()}
    assert queues["save"] == queues["tick"] == ("favourites", 1)
    assert queues["open_file"] == queues["open_typed"] == queues["exclude"] == queues["recut"] == ("source", 1)
    ticks = next(b for b in page.blocks.values() if isinstance(b, gui.gr.CheckboxGroup))
    assert ticks.interactive is True  # otherwise nothing can be unticked


# ── The tab with two recordings ─────────────────────────────────


@pytest.fixture
def two(page):
    """The page, the step that makes the variations, and those that open A and B."""
    fns = list(page.fns.values())
    make = next(f for f in fns if f.name == "make_interaction")
    return page, make, [f for f in fns if f.name == "open_typed"][1:]


def test_two_recordings_act_on_each_other(gui, two, drum_file, tmp_path):
    from ession.looplab.gui_parts import card

    _, make, openers = two
    other = drone(3.0, sr=32000)
    other.metadata = {"comment": "a second credit"}
    other = other.write(tmp_path / "drone.wav")
    states = {}
    for opener, path, timing in zip(openers, (drum_file, other), ("steady", "none")):
        fields = opener.inputs[1:]
        values = [timing if c.label == "Timing" else c.value for c in fields]
        *_, (_, opened, excluded, text, view) = opener.fn(str(path), *values)
        states[opener.outputs[1]._id], states[opener.outputs[2]._id] = opened, excluded
        states[fields[0]._id] = timing
        assert json.loads(view)["pieces"] and ("no tempo" in text) == (timing == "none")
    inputs = [states.get(c._id, c.value) for c in make.inputs]
    *_, (loops, status) = make.fn(*inputs)
    assert status == "" and len(loops.summary["variations"]) == 8
    entry = loops.summary["variations"][-1]
    assert card(loops, entry).count("<audio controls loop") == 3
    folder = session.save_favourite(Favourite(loops, entry), tmp_path / "keep")
    expected = {*entry["files"].values(), "loops.json", "index.html"}
    assert {p.name for p in folder.iterdir()} == expected
    text = (folder / "index.html").read_text(encoding="utf-8")
    assert CREDIT in text and "a second credit" in text
    with pytest.raises(gui.gr.Error, match="for A"):
        list(make.fn(*[c.value for c in make.inputs]))


def test_every_interaction_setting_has_a_control(two):
    from ession.looplab.gui_interaction import SWEEPS

    _, make, _ = two
    settings = InteractionSettings()
    shared = [n for n in settings.values() if not n.startswith(("a.", "b."))]
    components = make.inputs[2 : 2 + len(shared)]
    assert all(c.label for c in components)
    settings.compare, settings.imprint.on = "sweep", True
    for name, (_, low, high) in SWEEPS.items():
        settings.sweep = name
        control = name.partition("imprint.")[2]
        settings.imprint.sound = "passage" if control in ("find", "position", "length") else "track"
        settings.imprint.find = control != "position"
        settings.imprint.method = next((m for m, used in USES.items() if control in used), "tone")
        settings.sweep_from, settings.sweep_to = low or 0, high or 1
        settings.validate()


def test_each_tab_has_its_own_favourites(two):
    saves = [f for f in two[0].fns.values() if f.name == "save"]
    assert len(saves) == 2 and saves[0].inputs[0]._id != saves[1].inputs[0]._id


def test_the_page_offers_an_audacity_project(two):
    for save in (f for f in two[0].fns.values() if f.name == "save"):
        project, mix = save.inputs[-2:]
        assert "Audacity project" in project.label and project.value is False
        assert "muted" in mix.label and mix.value is False


def test_tightness_is_shown_and_used_however_it_is_changed(two):
    """Automatic timing can be loose, and arrow keys send no "release" event."""
    page = two[0]
    sliders = [b for b in page.blocks.values() if getattr(b, "label", "") == "Tightness of the beats"]
    assert len(sliders) == 3 and all(s.visible for s in sliders)
    targets = {t for f in page.fns.values() if f.name == "change_part" for t in f.targets}
    assert all((s._id, "change") in targets for s in sliders)
