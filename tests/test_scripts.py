"""Tests of the example and command-line scripts in ``scripts/``."""

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

from ession import Audio

ROOT = Path(__file__).resolve().parents[1]
RATE = 22050


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audible_share(audio: Audio) -> float:
    """The part of the sound's power above 20 Hz, the lowest pitch people hear."""
    x = audio.data * np.hanning(len(audio))[:, None]
    power = (np.abs(np.fft.rfft(x, axis=0)) ** 2).sum(axis=1)
    freqs = np.fft.rfftfreq(len(audio), 1 / audio.sample_rate)
    return float(power[freqs > 20].sum() / power.sum())


def tone(seconds: float = 0.5, bit_depth: int = 24) -> Audio:
    t = np.arange(int(seconds * RATE)) / RATE
    return Audio(0.5 * np.sin(2 * np.pi * 441 * t), RATE, bit_depth)


# ── Lorenz examples ──────────────────────────────────────────────


def test_example_script_makes_an_audible_lorenz_sound(tmp_path, monkeypatch):
    """The old time step moved at about 1.3 Hz, which nobody can hear."""
    monkeypatch.chdir(tmp_path)
    load("example_generators")
    assert audible_share(Audio.read("audio/gen_lorenz.wav")) > 0.5
    # The spectral example must be continuous as well.
    x = Audio.read("audio/gen_ca_spectral.wav").data
    assert np.mean(np.abs(x) < 0.01) < 0.2


def test_readme_lorenz_example_is_audible(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```", text, re.DOTALL | re.MULTILINE)
    code = next(b for b in blocks if "LorenzAttractor" in b)
    exec(code, {})
    assert audible_share(Audio.read("audio/lorenz.wav")) > 0.5


# ── generate_from_sample.py ──────────────────────────────────────


@pytest.fixture(scope="module")
def script():
    return load("generate_from_sample")


@pytest.mark.parametrize("name, bit_depth", [  # 16 bits are the usual depth, so another one shows a loss
    ("poisson", 24), ("brownian", 32), ("lorenz", 24), ("ca", 32), ("logistic", 24), ("ou", 32), ("ou", 16),
])
def test_methods_keep_bit_depth_and_length(script, name, bit_depth):
    _, method = script.GENERATOR_MAP[name]
    out = method(tone(bit_depth=bit_depth), 1.0, 1)
    assert out.bit_depth == bit_depth
    assert out.sample_rate == RATE and len(out) == RATE
    assert np.max(np.abs(out.data)) == pytest.approx(0.95)


def test_brownian_volume_does_not_stick(script):
    flat = Audio(np.ones(4 * RATE), RATE)
    for seed in range(5):
        volume = script.gen_brownian(flat, 4.0, seed).data[:, 0] / 0.95
        assert np.mean((volume < 0.01) | (volume > 0.99)) < 0.25


@pytest.mark.parametrize("n", [1, 100, 109, 110, 111, 500])
def test_ca_keeps_very_short_lengths(script, n):
    """The smoothing is 110 samples long at this rate."""
    out = script.gen_ca(Audio(np.ones(RATE), RATE), (n + 0.5) / RATE, 1)
    assert len(out) == n


def test_ca_gate_switches_without_clicks(script):
    gate = script.gen_ca(Audio(np.ones(RATE), RATE), 4.0, 1).data[:, 0]
    assert np.abs(np.diff(gate)).max() < 0.02  # a hard switch would be 0.95


@pytest.mark.parametrize("tempo", [120, 150])
def test_ca_gate_switches_whole_steps_on_and_off(script, tempo):
    flat = Audio(np.ones(RATE), RATE)
    bars = 4
    step = 15 / tempo * RATE
    for seed in range(5):
        gate = script.gen_ca(flat, bars * 240 / tempo, seed, tempo=tempo).data[:, 0] / 0.95
        middles = gate[((np.arange(bars * 16) + 0.5) * step).astype(int)]
        on = middles > 0.5
        # The middle of every step is fully on or fully off.
        np.testing.assert_allclose(middles, on, atol=1e-6)
        assert on[0] and 0.2 < on.mean() < 0.8


def test_logistic_changes_speed_in_steps_and_adds_no_noise(script):
    source = tone(1.0)  # 441 Hz, a whole number of periods
    out = script.gen_logistic(source, 2.0, 3)
    step = RATE // 8  # a sixteenth note at 120 beats per minute
    pitches = []
    for i in range(16):
        x = out.data[i * step : (i + 1) * step, 0] * np.hanning(step)
        power = np.abs(np.fft.rfft(x, 16 * step)) ** 2
        freqs = np.fft.rfftfreq(16 * step, 1 / RATE)
        peak = freqs[np.argmax(power)]
        # One clean tone: nearly all power is close to its peak.
        assert power[np.abs(freqs - peak) < 40].sum() / power.sum() > 0.99
        pitches.append(12 * np.log2(peak / 441))
    pitches = np.array(pitches)
    assert np.abs(pitches).max() < 12.5  # half to double speed
    np.testing.assert_allclose(pitches, np.round(pitches), atol=0.2)  # whole semitones
    assert len(set(np.round(pitches))) > 4


def test_logistic_reads_between_samples(script):
    """Rounding the reading position to whole samples would add noise."""
    ramp = Audio(np.linspace(0, 1, 4 * RATE), RATE)  # longer than is ever read
    out = script.gen_logistic(ramp, 1.0, 3).data[:, 0]
    step = RATE / 8
    slopes = set()
    for i in range(8):
        moves = np.diff(out[int(i * step) + 2 : int((i + 1) * step) - 2])
        np.testing.assert_allclose(moves, moves[0], rtol=1e-6)
        slopes.add(round(moves[0] * 1e9))
    assert len(slopes) > 2  # the speed did change


def test_seeds_give_different_speeds_from_the_start(script):
    a, b = (script.gen_logistic(tone(), 0.5, s).data for s in (1, 2))
    assert not np.allclose(a, b)


def test_command_writes_files_with_the_source_bit_depth(script, tmp_path):
    source = tone().write(tmp_path / "in.wav")
    script.main([str(source), "-g", "ca", "logistic", "-o", str(tmp_path / "out"), "-t", "140"])
    written = sorted((tmp_path / "out").iterdir())
    assert [p.name for p in written] == ["in_ca_gate.wav", "in_logistic_speed.wav"]
    assert all(Audio.read(p).bit_depth == 24 for p in written)
    # The tempo on the command line reaches both methods.
    for path, method in zip(written, (script.gen_ca, script.gen_logistic)):
        expected = method(Audio.read(source), 0.5, 42, tempo=140).data
        np.testing.assert_allclose(Audio.read(path).data, expected, atol=1e-6)


def test_empty_files_are_explained(script, tmp_path, monkeypatch):
    empty = Audio(np.zeros(0), RATE).write(tmp_path / "empty.wav")
    with pytest.raises(SystemExit, match="no sound"):
        script.main([str(empty), "-o", str(tmp_path)])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["chop_audio.py", str(empty), "4"])
    with pytest.raises(SystemExit, match="too few"):
        load("chop_audio").main()
