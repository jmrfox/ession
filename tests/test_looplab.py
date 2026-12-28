"""Tests for the loop lab (ession.looplab).

The sources are made here in code: a drum loop with known kick, snare
and hat positions at 120 BPM, and a drone with no hits. A sample rate
of 22,050 samples per second keeps the tests fast while leaving room
for hi-hat frequencies.
"""

import json

import numpy as np
import pedalboard as pb
import pytest
import soundfile as sf

from ession import Audio
from ession.looplab import (
    LAYERS,
    LoopSettings,
    analyze,
    exact_tempo,
    loop_length,
    make_loops,
    step_samples,
    style_tempo,
    write_loops,
)
from ession.looplab.analysis import classify
from ession.looplab.autokit_cli import main
from ession.looplab.effects import place, process_loop
from ession.looplab.patterns import plan_pattern
from ession.looplab.render import FLATNESS_WARNING, PEAK, spectral_flatness

SR = 22050


def drum_loop(bpm: float = 120.0, bars: int = 2, sr: int = SR) -> Audio:
    """Kick on beats 1 and 3, snare on 2 and 4, hats on every eighth."""
    rng = np.random.default_rng(0)
    beat = 60.0 / bpm
    n = int(bars * 4 * beat * sr)
    out = np.zeros(n)

    def add(x, t):
        i = int(t * sr)
        out[i : i + len(x)] += x[: n - i]

    t = np.arange(int(0.3 * sr)) / sr
    kick = np.sin(2 * np.pi * np.cumsum(50 + 150 * np.exp(-t / 0.02)) / sr) * np.exp(-t / 0.08)
    ts = np.arange(int(0.2 * sr)) / sr
    snare_noise = rng.normal(0, 1, len(ts))
    snare_noise = np.convolve(snare_noise, np.ones(4) / 4, mode="same")  # soften the top
    snare = (0.5 * snare_noise + np.sin(2 * np.pi * 200 * ts)) * np.exp(-ts / 0.05) * 0.6
    th = np.arange(int(0.04 * sr)) / sr
    hat = np.diff(rng.normal(0, 1, len(th) + 1)) * np.exp(-th / 0.01) * 0.3
    for b in range(bars * 4):
        if b % 2 == 0:
            add(kick, b * beat)
        else:
            add(snare, b * beat)
        add(hat, b * beat + beat / 2)
    return Audio(np.column_stack([out, out]), sr)


def drone(seconds: float = 6.0, sr: int = SR) -> Audio:
    t = np.arange(int(seconds * sr)) / sr
    x = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((55, 110, 165, 220), 1))
    x *= 0.3 * (1 + 0.3 * np.sin(2 * np.pi * 0.2 * t))
    return Audio(x, sr)


@pytest.fixture(scope="module")
def drums():
    return analyze(drum_loop())


@pytest.fixture(scope="module")
def drone_analysis():
    return analyze(drone())


SMALL = dict(variations=1, bars=1, density=0.6, destruction=0.4, seed=1)


@pytest.fixture(scope="module")
def drum_loops(drums):
    return make_loops(drums, LoopSettings(**{**SMALL, "variations": 2}))


# ── Analysis ────────────────────────────────────────────────────


def test_drum_loop_hits_are_found_and_sorted(drums):
    assert drums.has_clear_hits
    counts = drums.summary()["hits"]
    assert counts["low"] >= 3 and counts["mid"] >= 3 and counts["high"] >= 3
    beat = 0.5 * SR
    for hit in drums.by_band("low"):
        # Kicks are on beats 1 and 3 of each bar (every second beat).
        assert round(hit.start / beat) % 2 == 0


def test_tempo_estimate_is_120_or_a_factor_of_two(drums):
    assert drums.tempo is not None
    ratio = drums.tempo / 120.0
    assert min(abs(ratio - r) for r in (0.5, 1.0, 2.0)) < 0.02


def test_drone_has_no_clear_hits(drone_analysis):
    assert not drone_analysis.has_clear_hits
    assert drone_analysis.tempo is None
    assert drone_analysis.hits == []
    assert drone_analysis.notes  # it says why
    # The strongest low frequency is the drone's 55 Hz.
    assert drone_analysis.root_hz == pytest.approx(55, abs=3)


@pytest.mark.parametrize(
    "low, high, band", [(0.8, 0.0, "low"), (0.1, 0.6, "high"), (0.1, 0.1, "mid")]
)
def test_classify(low, high, band):
    assert classify(low, high) == band


# ── Tempo choice ────────────────────────────────────────────────


def test_style_tempo_folds_into_range():
    assert style_tempo(80.4, "breakbeat", None) == pytest.approx(160.8)
    assert style_tempo(72.5, "techno", None) == pytest.approx(145.0)
    assert style_tempo(None, "techno", None) == 145.0
    assert style_tempo(80.4, "techno", 133.0) == 133.0  # the override wins
    # 100 and 200 both miss 130-160, so the nearest end is used.
    assert style_tempo(100.0, "techno", None) == 130.0


# ── Lengths, alignment, levels ──────────────────────────────────


def test_every_file_is_a_whole_number_of_bars(drum_loops):
    for var in drum_loops:
        n = loop_length(var.bars, var.tempo, SR)
        assert len(var.mix) == n
        for layer in LAYERS:
            assert var.layers[layer].shape == (n, 2)
        assert n == var.bars * 16 * step_samples(var.tempo, SR)
        # The real tempo is within 0.05% of the named one.
        assert abs(exact_tempo(var.tempo, SR) / var.tempo - 1) < 5e-4


def test_mix_is_the_sum_of_the_layers(drum_loops):
    for var in drum_loops:
        total = sum(var.layers[name] for name in LAYERS)
        np.testing.assert_allclose(var.mix, total, atol=1e-12)


def test_nothing_clips(drum_loops):
    for var in drum_loops:
        for data in [var.mix, *var.layers.values()]:
            assert np.max(np.abs(data)) <= PEAK + 1e-12
        # The loudest file of the variation is at the limit (usually the
        # mix; a layer can be louder when layers partly cancel out).
        loudest = max(np.max(np.abs(d)) for d in [var.mix, *var.layers.values()])
        assert loudest == pytest.approx(PEAK)


def test_layers_are_aligned(drums):
    # The kick on step 0 must be at the start of the low layer.
    (var,) = make_loops(drums, LoopSettings(**{**SMALL, "styles": ("techno",)}))
    low = np.abs(var.layers["low"].mean(axis=1))
    first_beat = int(round(len(low) / 4))
    assert np.argmax(low[:first_beat]) < 0.02 * SR


def test_both_styles_and_all_variations_are_made(drum_loops):
    assert [(v.style, v.index) for v in drum_loops] == [
        ("breakbeat", 1), ("breakbeat", 2), ("techno", 1), ("techno", 2)
    ]
    # Variations of a style use different templates.
    assert drum_loops[0].description != drum_loops[1].description


def test_techno_kick_is_synthesized(drum_loops):
    techno = [v for v in drum_loops if v.style == "techno"][0]
    assert techno.origin["kick"].startswith("synthesized")


# ── Repeatability and drift ─────────────────────────────────────


def test_same_seed_same_result_other_seed_differs(drums):
    settings = LoopSettings(**{**SMALL, "styles": ("breakbeat",)})
    a = make_loops(drums, settings)[0]
    b = make_loops(drums, settings)[0]
    np.testing.assert_array_equal(a.mix, b.mix)
    c = make_loops(drums, LoopSettings(**{**SMALL, "styles": ("breakbeat",), "seed": 2}))[0]
    assert not np.array_equal(a.mix, c.mix)


@pytest.mark.parametrize("destruction", [0.0, 0.3, 1.0])
def test_without_drift_every_bar_of_drums_is_the_same(drums, destruction):
    # 133 BPM does not divide 22050 Hz evenly, so rounding is tested.
    settings = LoopSettings(
        styles=("breakbeat",), variations=1, bars=4, tempo=133.0,
        destruction=destruction, drift=0.0, density=0.7, seed=4,
    )
    (var,) = make_loops(drums, settings)
    bars = var.layers["perc"].reshape(4, -1, 2)
    for b in range(1, 4):
        # The effects calculate with 32 bits, and the bars start with other tails.
        np.testing.assert_allclose(bars[b], bars[0], atol=1e-6)


def test_drift_changes_bars(drums):
    settings = LoopSettings(
        styles=("breakbeat",), variations=1, bars=8, tempo=126.0,
        destruction=0.2, drift=1.0, density=0.5, seed=4,
    )
    (var,) = make_loops(drums, settings)
    bars = var.layers["perc"].reshape(8, -1, 2)
    assert any(not np.allclose(bars[b], bars[0], atol=1e-3) for b in range(1, 8))


@pytest.mark.parametrize("tempo, sr", [
    (120.0, 44100), (133.0, 22050), (140.0, 48000), (145.0, 44100), (160.8, 22050), (174.3, 48000),
])
def test_hits_land_exactly_and_never_drift(tempo, sr):
    # Every step is a whole number of samples, so step k of a loop of
    # any length is at exactly k steps, and loops of 4, 8 and 16 bars at
    # one tempo stay in line however often they repeat.
    step = step_samples(tempo, sr)
    lengths = {bars: loop_length(bars, tempo, sr) for bars in (1, 4, 8, 16)}
    for bars, n in lengths.items():
        assert n == bars * lengths[1]
    from ession.looplab.render import _Grid

    grid = _Grid(16, tempo, sr)
    positions = [grid.position(k) for k in range(16 * 16)]
    assert positions == [k * step for k in range(16 * 16)]
    # After 1000 repeats of a 4-bar loop the error against the real
    # tempo is still zero samples: the loop is exactly 64 real steps.
    assert 1000 * lengths[4] == 1000 * 64 * 15 * sr / exact_tempo(tempo, sr)


def test_kicks_in_the_rendered_file_are_on_exact_steps(drums):
    # Techno kicks fall on every beat; find them in the low layer.
    settings = LoopSettings(
        styles=("techno",), variations=1, bars=4, tempo=133.0,
        destruction=0.0, density=0.0, seed=2,
    )
    (var,) = make_loops(drums, settings)
    beat = 4 * step_samples(133.0, SR)
    low = var.layers["low"].mean(axis=1)
    for b in range(16):
        window = low[b * beat : b * beat + beat // 8]
        # The kick's attack rises within its first 2 ms.
        rise = np.argmax(np.abs(window) > 0.3 * np.max(np.abs(window)))
        assert rise < 0.002 * SR


def test_drift_needs_8_or_16_bars():
    with pytest.raises(ValueError):
        LoopSettings(drift=0.5, bars=4).validate()
    assert LoopSettings(drift=0.5).resolved_bars() == 8
    assert LoopSettings().resolved_bars() == 4


def test_density_only_adds_hits():
    def events(density):
        rng = np.random.default_rng(9)
        plan = plan_pattern("breakbeat", 1, density, 0.0, rng, template="amen")
        return {(e.step, e.role) for e in plan.events}

    sparse, busy = events(0.2), events(0.9)
    assert sparse < busy


# ── Seamless loops ──────────────────────────────────────────────


def test_place_wraps_past_the_end():
    buf = np.zeros((10, 1))
    place(buf, np.ones((4, 1)), 8)
    assert buf[:, 0].tolist() == [1, 1, 0, 0, 0, 0, 0, 0, 1, 1]


def test_effect_tail_wraps_to_the_start():
    loop = np.zeros((1000, 1))
    loop[900] = 1.0
    board = pb.Pedalboard([pb.Delay(delay_seconds=200 / SR, feedback=0.0, mix=0.5)])
    out = process_loop(loop, SR, board)
    # The echo 200 samples after sample 900 lands at sample 100.
    assert abs(out[100, 0]) > 0.1


# ── Sources without hits ────────────────────────────────────────


def test_drone_source_gives_loops(drone_analysis):
    (var,) = make_loops(drone_analysis, LoopSettings(**{**SMALL, "styles": ("techno",)}))
    assert var.tempo == 145.0
    assert "loudest moments" in var.origin["snare"]
    assert np.max(np.abs(var.mix)) <= PEAK + 1e-12


def test_flatness_tells_noise_from_tone():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.3, SR)
    tone = np.sin(2 * np.pi * 220 * np.arange(SR) / SR)
    assert spectral_flatness(noise, SR) > FLATNESS_WARNING
    assert spectral_flatness(tone, SR) < 0.01


# ── Files ───────────────────────────────────────────────────────


@pytest.mark.parametrize("fmt", ["wav", "flac", "mp3"])
def test_write_loops_formats(tmp_path, drums, drum_loops, fmt):
    var = drum_loops[0]
    summary = write_loops([var], tmp_path, drums, LoopSettings(**SMALL), fmt=fmt)
    files = summary["variations"][0]["files"]
    assert set(files) == {"mix", *LAYERS}
    for layer, name in files.items():
        assert f"{var.tempo:g}bpm" in name and name.endswith("." + fmt)
        data, sr = sf.read(tmp_path / name)
        assert sr == SR and data.shape[1] == 2
        if fmt == "mp3":
            # MP3 pads the edges, so only the length's size is checked.
            assert abs(len(data) - len(var.mix)) < 0.1 * SR
        else:
            assert len(data) == len(var.mix)
            assert np.max(np.abs(data)) <= PEAK + 1e-4
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert all(name in page for name in files.values())
    exact = summary["variations"][0]["tempo_exact"]
    assert exact == exact_tempo(var.tempo, SR)
    assert f"{exact:.4f}" in page
    if fmt == "mp3":
        assert "MP3" in " ".join(summary["notes"])


def test_command_line_does_it_all(tmp_path):
    src = tmp_path / "drums.flac"
    drum_loop().write(src)
    out = tmp_path / "out"
    code = main([str(src), "--out", str(out), "--variations", "1", "--bars", "1", "--seed", "7"])
    assert code == 0
    summary = json.loads((out / "loops.json").read_text(encoding="utf-8"))
    assert len(summary["variations"]) == 2  # one per style
    for v in summary["variations"]:
        for name in v["files"].values():
            assert (out / name).exists()
    assert (out / "index.html").exists()


def test_command_line_rejects_bad_settings(tmp_path):
    src = tmp_path / "drums.wav"
    drum_loop().write(src)
    assert main([str(src), "--out", str(tmp_path / "o"), "--drift", "0.5", "--bars", "4"]) == 2


# ── Credit tags ─────────────────────────────────────────────────


@pytest.mark.parametrize("fmt", ["wav", "flac", "mp3"])
def test_source_credit_is_copied_into_every_file(tmp_path, fmt):
    src = drum_loop()
    src.metadata = {
        "title": "crunchy breakbeat.wav",
        "artist": "Someone",
        "comment": "crunchy breakbeat.wav by Someone -- https://freesound.org/s/1/",
    }
    path = src.write(tmp_path / "source.flac")
    analysis = analyze(Audio.read(path))
    variations = make_loops(analysis, LoopSettings(**{**SMALL, "styles": ("techno",)}))
    out = tmp_path / "out"
    summary = write_loops(variations, out, analysis, LoopSettings(**SMALL), fmt=fmt)
    for name in summary["variations"][0]["files"].values():
        tags = Audio.read(out / name).metadata
        assert tags["artist"] == "Someone"
        assert tags["comment"] == src.metadata["comment"]
        assert tags["title"] == name.rsplit(".", 1)[0]
    assert "freesound.org/s/1/" in (out / "index.html").read_text(encoding="utf-8")


def test_source_without_tags_still_works(tmp_path, drums, drum_loops):
    summary = write_loops(drum_loops[:1], tmp_path, drums, LoopSettings(**SMALL))
    assert summary["source_credit"] == {}
    name = summary["variations"][0]["files"]["mix"]
    assert "artist" not in Audio.read(tmp_path / name).metadata


def test_bar_by_bar_effects_keep_the_exact_length():
    # Resample holds samples back when it is fed bar by bar; with many
    # uneven bars the output must still be exactly as long as the input.
    from ession.looplab.effects import Destruction

    rng = np.random.default_rng(0)
    loop = rng.normal(0, 0.1, (16 * 4111, 2))
    starts = [b * 4111 for b in range(16)]
    amounts = np.linspace(0.2, 1.0, 16)
    out = Destruction(amounts, SR, 110.0)(loop, starts)
    assert out.shape == loop.shape


# ── Findings of the review ──────────────────────────────────────


def test_techno_low_layer_does_not_click_at_the_kicks(drums):
    settings = LoopSettings(styles=("techno",), variations=3, bars=1, destruction=0.3)
    for var in make_loops(drums, settings):
        low = var.layers["low"]
        beat = 4 * step_samples(var.tempo, SR)
        for b in range(4):  # beat 0 is the seam of the loop
            assert np.max(np.abs(low[b * beat] - low[b * beat - 1])) < 0.01


def test_full_destruction_keeps_the_rhythm(drums):
    from ession.looplab.effects import envelope

    settings = LoopSettings(
        styles=("breakbeat",), variations=1, bars=2, density=0.5, destruction=1.0
    )
    (var,) = make_loops(drums, settings)
    level = 20 * np.log10(envelope(var.layers["perc"], SR, 0.02) + 1e-9)
    assert np.percentile(level, 95) - np.percentile(level, 10) > 15


def test_variations_do_not_share_layers(drums):
    # The source is short, so there are few places to take texture from.
    settings = LoopSettings(variations=4, bars=2, destruction=0.0)
    loops = make_loops(drums, settings)
    for style, names in (("breakbeat", ["texture"]), ("techno", ["low", "texture"])):
        for name in names:
            layers = [v.layers[name].mean(axis=1) for v in loops if v.style == style]
            close = np.corrcoef(layers) > 0.999
            assert not close[~np.eye(4, dtype=bool)].any()


def test_silent_parts_of_the_source_are_not_used():
    src = drum_loop(bars=1)
    long = Audio(np.concatenate([src.data, np.zeros((SR * 10, 2))]), SR)
    once = np.zeros((SR * 4, 2))
    once[: SR // 5] = src.data[: SR // 5]
    for audio in (long, Audio(once, SR)):
        for var in make_loops(analyze(audio), LoopSettings(variations=3, bars=2)):
            for name in LAYERS:
                assert np.max(np.abs(var.layers[name])) > 0.01, (var.style, name)


@pytest.mark.parametrize(
    "data, message",
    [
        (np.zeros((0, 2)), "seconds are needed"),
        (np.array([0.5]), "seconds are needed"),
        (np.zeros((SR, 2)), "silent"),
        (np.full((SR, 2), np.nan), "damaged"),
    ],
)
def test_unusable_sources_are_refused(data, message):
    with pytest.raises(ValueError, match=message):
        analyze(Audio(data, SR))


def test_low_sample_rate_is_converted():
    analysis = analyze(drum_loop(sr=8000))
    assert analysis.sample_rate == 44100
    (var,) = make_loops(analysis, LoopSettings(**{**SMALL, "styles": ("techno",)}))
    assert np.all(np.isfinite(var.mix))


def test_command_line_explains_unusable_files(tmp_path):
    out = ["--out", str(tmp_path / "o")]
    assert main([str(tmp_path / "missing.wav"), *out]) == 2
    (tmp_path / "text.wav").write_text("not sound")
    sf.write(tmp_path / "silent.wav", np.zeros((SR, 2)), SR)
    sf.write(tmp_path / "six.wav", np.ones((SR, 6)) * 0.1, SR)
    for name in ("text.wav", "silent.wav", "six.wav"):
        assert main([str(tmp_path / name), *out]) == 2
    assert not (tmp_path / "o").exists()


def test_mp3_output_from_a_high_sample_rate(tmp_path):
    src = drum_loop(sr=96000).write(tmp_path / "high.wav")
    out = tmp_path / "o"
    args = ["--format", "mp3", "--variations", "1", "--bars", "1", "--style", "techno"]
    assert main([str(src), "--out", str(out), *args]) == 0
    assert all(sf.info(f).samplerate == 48000 for f in out.glob("*.mp3"))


def test_noise_is_reported():
    rng = np.random.default_rng(0)
    analysis = analyze(Audio(rng.normal(0, 0.2, (SR * 3, 2)), SR))
    assert any("mostly noise" in note for note in analysis.notes)
    (var,) = make_loops(analysis, LoopSettings(**{**SMALL, "styles": ("techno",), "destruction": 0.0}))
    assert var.warnings
