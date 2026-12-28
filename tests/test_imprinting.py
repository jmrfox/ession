"""Tests of the imprint as an interaction between recordings, with synthetic sounds."""

import numpy as np
import pytest
from test_interaction import one, only
from test_looplab import SR, drum_loop

from ession import Audio
from ession.circular import Memo, filter_loop
from ession.imprint import fill_missing, vocode
from ession.looplab import cli
from ession.looplab.cutting import CutSettings, cut, prepare
from ession.looplab.imprinting import (
    IMPRINT_PRESETS,
    METHODS,
    USES,
    ImprintSettings,
    _strikes,
    densest,
    passage,
    without_excluded,
)
from ession.looplab.interaction import (
    InteractionSettings,
    apply_preset,
    make_interactions,
    prepare_recordings,
)
from ession.looplab.interaction_output import write_interactions
from ession.looplab.project import save_project


def machine(seconds=6.0, sr=SR, hz=(330, 660, 1230)):
    """A steady sound of a few tones and some noise."""
    t = np.arange(int(seconds * sr)) / sr
    data = sum(np.sin(2 * np.pi * f * t + f) for f in hz) * 0.1
    return Audio(data + np.random.default_rng(3).normal(0, 0.02, len(t)), sr)


@pytest.fixture(scope="module")
def drums():
    return cut(prepare(drum_loop(), "drums.wav", 120), CutSettings("hits"))


@pytest.fixture(scope="module")
def tones():
    """Another sample rate than the drums, and no tempo."""
    return cut(prepare(machine(sr=24000), "machine.wav", timing="none"), CutSettings("hits"))


@pytest.fixture(scope="module")
def bursts():
    """An uneven rhythm of noise bursts, which contain every frequency."""
    data = np.zeros(4 * SR)
    for i, step in enumerate((0, 3, 4, 7, 10, 11, 14)):
        count, start = SR // 5, step * SR // 4
        data[start : start + count] = np.random.default_rng(i).normal(0, 0.2, count) * np.exp(
            -np.arange(count) / (0.05 * SR))
    return cut(prepare(Audio(data, SR), "bursts.wav", 120), CutSettings("hits"))


def loudness(x, blocks=64):
    x = np.asarray(x, dtype=float)
    return np.sqrt((x[: len(x) // blocks * blocks] ** 2).reshape(blocks, -1).mean(axis=1))


def match(x, y):
    return np.corrcoef(loudness(x), loudness(y))[0, 1]


@pytest.mark.parametrize("sound", ("track", "passage"))
@pytest.mark.parametrize("method", METHODS)
def test_the_follower_takes_on_the_rhythm_of_the_leader(method, sound, bursts, tones):
    before = one([bursts, tones], only(""))
    m = one([bursts, tones], only("imprint", method=method, sound=sound, decay=0.2))
    a, b = before.tracks
    assert not m.tracks[0].any()
    assert match(m.tracks[1], a) > 0.6
    assert match(m.tracks[1], a) > match(b, a) + 0.2
    assert np.array_equal(m.mix, m.tracks[1])
    assert m.style == "imprint" and "own track of A is muted" in m.description
    assert not m.warnings
    # The end leads into the start without a jump.
    steps = np.abs(np.diff(np.concatenate([m.mix, m.mix[:1]]), axis=0)).max(axis=1)
    assert steps[-1] <= steps[:-1].max() + 1e-6


@pytest.mark.parametrize("method", METHODS)
def test_the_sound_comes_from_the_follower(method, drums):
    """Another follower gives another result, with the frequencies of that follower."""
    def share(hz):
        other = cut(prepare(machine(hz=(hz,)), "m", timing="none"), CutSettings("hits"))
        x = one([drums, other], only("imprint", method=method, sound="passage")).mix[:, 0]
        power = np.abs(np.fft.rfft(x)) ** 2
        lines = np.fft.rfftfreq(len(x), 1 / SR)
        near = [power[abs(lines - f) < 15].sum() / power.sum() for f in (700, 1700)]
        return near[0] / (near[1] + 1e-12)

    assert share(700) > 3 * share(1700)


def test_keeping_the_leader_and_the_amount(drums, tones):
    plain = one([drums, tones], only(""))
    none = one([drums, tones], only("imprint", amount=0, keep=True))
    for x, y in zip(plain.tracks, none.tracks):
        assert np.allclose(x, y, atol=1e-6)
    kept = one([drums, tones], only("imprint", keep=True))
    a, b = (t.astype(float) for t in kept.tracks)
    assert match(a, plain.tracks[0]) > 0.999
    assert np.allclose(a + b, kept.mix)
    # The imprint has the typical level of its leader.
    assert np.sqrt(np.mean(b**2)) == pytest.approx(np.sqrt(np.mean(a**2)), rel=0.05)


def test_directions_and_three_recordings(drums, tones):
    both = one([drums, tones], only("imprint", direction="ab,ba"))
    assert all(t.any() for t in both.tracks) and "muted" not in both.description
    three = InteractionSettings(recordings=[*InteractionSettings().recordings,
                                            InteractionSettings().recordings[0]],
                                variations=1, bars=1)
    for group in three.GROUPS:
        getattr(three, group).on = group == "imprint"
    three.set("imprint.direction", "ac,bc")
    a, b, c = make_interactions([drums, tones, tones], three)[0].tracks
    assert not a.any() and not b.any() and c.any()


def test_a_muted_leader_still_controls_loudness(drums, tones):
    settings = only("imprint", evened=1.0)
    free = one([drums, tones], settings)
    settings.control.on = True
    settings.set("control.depth", 40)
    ducked = one([drums, tones], settings)
    assert not ducked.tracks[0].any()
    assert match(ducked.tracks[1], free.tracks[1]) < 0.95


def test_a_passage_says_which_interaction_it_hides(drums, tones):
    settings = only("imprint", sound="passage")
    settings.rhythm.on = True
    m = one([drums, tones], settings)
    assert "rhythm of B cannot be heard" in m.warnings[0]
    assert m.events[1] == [] and m.events[0]
    settings.imprint.sound = "track"
    assert not one([drums, tones], settings).warnings


def test_silence_gives_a_warning_and_no_error(drums):
    silent = np.zeros(4 * SR)
    silent[:200] = 1e-3
    quiet = cut(prepare(Audio(silent, SR), "quiet", timing="none"), CutSettings("hits"))
    for method in METHODS:
        for sets in ([drums, quiet], [quiet, drums]):
            m = one(sets, only("imprint", method=method))
            assert np.isfinite(m.mix).all()


def test_passages_and_excluded_pieces(drums):
    data = np.zeros((10 * SR, 2))
    data[6 * SR : 8 * SR] = 0.2
    data[SR] = 1.0  # one loud click does not decide
    assert densest(data, SR, 2 * SR) == pytest.approx(6 * SR, abs=0.05 * SR)
    chosen = passage(data, SR, ImprintSettings(find=False, position=1.0, length=1.0), 5 * SR)
    assert len(chosen) == SR
    left = without_excluded(drums, (0,))
    assert len(left) == len(drums.material.audio) - drums.pieces[0].length
    assert without_excluded(drums, ()) is drums.material.audio.data


def test_only_what_is_missing_is_added():
    t = np.arange(2 * SR) / SR
    low, high = np.sin(2 * np.pi * 100 * t), np.sin(2 * np.pi * 1500 * t)
    middle = np.sin(2 * np.pi * 500 * t)
    result = Audio(np.stack([middle + high] * 2, 1), SR)
    leader = Audio(np.stack([low + middle + high] * 2, 1), SR)
    filled = fill_missing(result, leader).data[:, 0]
    assert np.dot(filled, low) / np.dot(low, low) == pytest.approx(1, abs=0.1)
    assert np.dot(filled, middle) / np.dot(middle, middle) == pytest.approx(1, abs=0.1)
    assert fill_missing(result, leader, 0) is result


def test_a_filter_on_an_awkward_length_treats_the_loop_as_a_circle():
    x = np.random.default_rng(1).normal(size=(7919, 2))
    def low(hz):
        return 1 / (1 + (hz / 300) ** 4)
    out = filter_loop(x, SR, low, 0.2)
    exact = np.fft.irfft(np.fft.rfft(x, axis=0) * low(np.fft.rfftfreq(7919, 1 / SR))[:, None], 7919, axis=0)
    assert np.allclose(out, exact, atol=1e-3)


def test_the_store_keeps_results_and_its_limit():
    memo, calls = Memo(limit=2000), []

    def make(value):
        calls.append(value)
        return np.full(100, value)  # 800 bytes

    x = np.arange(5.0)
    for value, sound in ((1, x), (1, x.copy()), (1, x + 1), (2, x), (3, x), (1, x)):
        memo.get(lambda: make(value), "name", sound, value)
    assert calls == [1, 1, 2, 3, 1]  # the same content is found, and the oldest was dropped
    assert memo.size <= memo.limit


def test_a_sweep_computes_the_imprint_once(drums, tones, monkeypatch):
    from ession.looplab import imprinting

    calls = []
    real = imprinting.transfer_envelope
    monkeypatch.setattr(imprinting, "transfer_envelope", lambda *a, **k: calls.append(1) or real(*a, **k))
    settings = only("imprint")
    settings.compare, settings.sweep, settings.variations = "sweep", "imprint.amount", 4
    made = make_interactions([drums, tones], settings)
    assert len(calls) == 1
    assert len({m.mix.tobytes() for m in made}) == 4


def test_every_control_changes_the_result(drums, tones):
    """Every special control works with its methods and leaves the others alone."""
    other = {"evened": 0.2, "bands": 12, "shift": 5, "smoothing": 80.0, "decay": 0.2, "detail": 10,
             "balance": 0.8, "together": 1}
    def made(**values):
        settings = only("imprint", **values)
        settings.bars = 1
        return one([drums, tones], settings).mix

    for method, used in USES.items():
        base = made(method=method)
        for name in (*used, next(n for n in other if n not in used)):
            changed = made(method=method, **{name: other[name]})
            assert np.array_equal(base, changed) == (name not in used), (method, name)


@pytest.mark.parametrize("name, value", [
    ("amount", 2), ("bands", 1), ("shift", 45), ("length", 0.01), ("method", "x"), ("direction", "ac"),
])
def test_bad_values_are_refused(name, value):
    settings = InteractionSettings()
    settings.set(f"imprint.{name}", value)
    with pytest.raises(ValueError):
        settings.validate()


def test_the_older_presets_do_not_imprint():
    for name in ("all", "rhythm", "exchange"):
        settings = InteractionSettings()
        apply_preset(settings, "imprint-tone")
        apply_preset(settings, name)
        assert "imprint" not in settings.active()
    assert {IMPRINT_PRESETS[p]["imprint.method"] for p in IMPRINT_PRESETS} == set(METHODS)


def test_files_and_the_audacity_project_add_up(drums, tones, tmp_path):
    from aup_reader import read_project

    settings = only("imprint", keep=True)
    summary = write_interactions(make_interactions([drums, tones], settings), tmp_path, [drums, tones], settings)
    entry = summary["variations"][0]
    project = read_project(save_project(tmp_path, summary, [entry]))
    mix = Audio.read(tmp_path / entry["files"]["mix"]).data
    assert np.allclose(sum(t["clips"][0]["data"] for t in project["tracks"]), mix, atol=1e-6)


def test_command_line(tmp_path):
    files = [str(drum_loop().write(tmp_path / "a.wav")), str(machine().write(tmp_path / "b.wav"))]
    words = ["--interact", *files, "--bars", "1", "--out", str(tmp_path / "out")]
    sweep = ["--preset", "imprint-bands", "--sweep", "imprint.shift", "0", "6", "--variations", "3"]
    assert cli.main([*words, *sweep]) == 0
    assert len(list((tmp_path / "out").glob("*_mix.wav"))) == 3


def test_many_narrow_bands_treat_the_loop_as_a_circle():
    """Starting both loops at another place only moves the result."""
    t = np.arange(2 * SR) / SR
    tone = np.sin(2 * np.pi * 63 * t) + 0.3 * np.sin(2 * np.pi * 440 * t)
    hits = np.random.default_rng(1).normal(0, 0.3, len(t)) * np.exp(-(t % 0.5) / 0.05)
    move = len(t) // 2 + 11

    def made(shift, smoothing):
        carrier, leader = (Audio(np.roll(np.stack([x, x], 1), shift, axis=0), SR) for x in (tone, hits))
        return np.roll(vocode(carrier, leader, 100, smoothing).data, -shift, axis=0)

    here, there = made(0, 0.004), made(move, 0.004)
    assert np.abs(here - there).max() < 0.1 * np.sqrt(np.mean(here**2))


@pytest.mark.parametrize("method", METHODS)
def test_a_constant_passage_is_silent_and_not_amplified(method, drums):
    flat = cut(prepare(Audio(np.full(2 * SR, 0.3), SR), "flat", timing="none"), CutSettings("hits"))
    m = one([drums, flat], only("imprint", method=method, sound="passage"))
    assert not m.tracks[1].any()
    assert any("silent" in w for w in m.warnings)


@pytest.mark.parametrize("method", METHODS)
def test_no_energy_that_is_too_low_to_hear_is_made(method, drums, tones):
    x = one([drums, tones], only("imprint", method=method, sound="passage", bands=100)).mix[:, 0]
    power, lines = np.abs(np.fft.rfft(x)) ** 2, np.fft.rfftfreq(len(x), 1 / SR)
    assert power[lines < 15].sum() < 1e-3 * power.sum()


def test_strikes_of_a_passage_ring_on_and_do_not_repeat_each_other():
    """Two hits 0.2 seconds apart count as one strike, which rings over the second."""
    data = np.zeros(4 * SR)
    for start in (0.5, 0.7, 2.0, 3.0):
        i = int(start * SR)
        data[i:] += np.random.default_rng(i).normal(0, 0.3, len(data) - i) * np.exp(
            -np.arange(len(data) - i) / (0.06 * SR))
    metal = cut(prepare(Audio(data, SR), "metal", timing="none"), CutSettings("hits"))
    settings = only("imprint", method="hits", sound="passage", decay=0.8)
    recording = prepare_recordings([metal, metal], settings)[1]
    rings = _strikes(recording, [], settings.imprint, Memo())
    starts = [p.start / SR for p in metal.pieces]
    assert sum(abs(s - 0.5) < 0.03 or abs(s - 0.7) < 0.03 for s in starts) == 2
    assert max(len(r) for r in rings) == round(0.8 * SR)
    assert len(rings) == 3
    # It stops where an excluded piece begins.
    recording.settings.excluded = (next(i for i, s in enumerate(starts) if abs(s - 0.7) < 0.03),)
    recording.allowed = [i for i in recording.allowed if i not in recording.settings.excluded]
    first = _strikes(recording, [], settings.imprint, Memo())[0]
    assert len(first) == pytest.approx(0.2 * SR, abs=0.03 * SR)


def test_only_controls_with_an_effect_can_change_in_steps():
    settings = InteractionSettings()
    apply_preset(settings, "imprint-bands")
    settings.compare, settings.variations = "sweep", 2
    for name, works in (("shift", True), ("length", True), ("decay", False), ("position", False)):
        settings.sweep = f"imprint.{name}"
        if works:
            settings.validate()
        else:
            with pytest.raises(ValueError, match="no effect"):
                settings.validate()
    settings.imprint.find = False
    settings.sweep = "imprint.position"
    settings.validate()
