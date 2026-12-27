"""Tests of the neural control source. None of them uses the network."""

import http.server
import importlib.util
import threading
from pathlib import Path

import numpy as np
import pytest

from ession import Audio
from ession.looplab import CutSettings, cut, prepare
from ession.neuro.mapping import rate_loop, render, sequence_loop, trajectory_loop
from ession.neuro.remote import Budget, BudgetExceeded, RangeFile
from ession.neuro.snippets import Trials, collect, theta_cycles
from ession.neuro.statistics import along_track, fit_components, overlap, rates, shuffled

STEP = 2000


@pytest.fixture(scope="module")
def trials():
    """60 neurons that each peak at their own moment, in two kinds of trial.
    In kind "b" half of them peak at another moment."""
    rng = np.random.default_rng(0)
    neurons, count = 60, 60
    labels = np.array(["a", "b"])[np.arange(count) % 2]
    rows = []
    for t in range(count):
        for n in range(neurons):
            centre = ((n if labels[t] == "a" or n % 2 else (n + 24) % neurons) + 0.5) / neurons
            peak = rng.normal(centre, 0.06, rng.poisson(12))
            phase = np.r_[peak[(peak >= 0) & (peak < 1)], rng.random(rng.poisson(2))]
            rows.append(np.c_[np.full(len(phase), n), np.full(len(phase), t), phase])
    table = np.concatenate(rows)
    return Trials(table[:, 0].astype(int), table[:, 1].astype(int), table[:, 2], labels,
                  neurons, np.full(count, 2.0))


@pytest.fixture(scope="module")
def pieces():
    rng = np.random.default_rng(1)
    sr = 44100
    x = np.zeros(4 * sr)
    for k in range(32):  # 32 noise bursts of different loudness and length
        size = 1500 + 90 * k
        x[k * sr // 8 :][:size] += (0.2 + 0.02 * k) * rng.normal(size=size) * np.linspace(1, 0, size)
    material = prepare(Audio(0.3 * x, sr), "120-bpm.wav")
    return cut(material, CutSettings(method="beats", division=1))


# ── Shuffling ───────────────────────────────────────────────────


def test_shuffle_zero_changes_nothing(trials):
    assert np.array_equal(shuffled(trials, 0.0).phase, trials.phase)


def test_shuffle_keeps_every_spike_count(trials):
    before = rates(trials, 16).sum(axis=1)
    after = rates(shuffled(trials, 1.0, seed=3), 16).sum(axis=1)
    assert np.allclose(before, after)


def test_shuffle_moves_the_asked_share_and_is_nested(trials):
    half, more = (shuffled(trials, a, seed=2).phase != trials.phase for a in (0.5, 0.8))
    assert half.mean() == pytest.approx(0.5, abs=0.02)
    assert np.all(more[half])


def test_shuffle_removes_the_timing(trials):
    kind = trials.labels == "a"
    real = rates(trials, 16)[kind].mean(axis=0)
    flat = rates(shuffled(trials, 1.0), 16)[kind].mean(axis=0)
    assert flat.std(axis=0).mean() < 0.4 * real.std(axis=0).mean()


@pytest.mark.parametrize("amount", [-0.1, 1.1])
def test_shuffle_refuses_other_amounts(trials, amount):
    with pytest.raises(ValueError, match="between 0 and 1"):
        shuffled(trials, amount)


# ── Statistics ──────────────────────────────────────────────────


def test_rates_are_spikes_per_second():
    t = Trials(np.array([0, 0, 1]), np.array([0, 0, 1]), np.array([0.1, 0.2, 0.9]),
               np.array(["a", "a"]), 2, np.array([2.0, 4.0]))
    r = rates(t, 2)
    assert r.shape == (2, 2, 2)
    assert r[0, 0, 0] == 2.0  # two spikes in one second
    assert r[1, 1, 1] == 0.5  # one spike in two seconds
    assert r.sum() == 2.5


def test_collect_finds_the_trial_and_phase():
    t = collect([np.array([0.5, 1.5, 3.0]), np.array([2.25])],
                np.array([1.0, 2.0]), np.array([2.0, 3.0]), np.array(["x", "y"]))
    assert t.neuron.tolist() == [0, 1]
    assert t.trial.tolist() == [0, 1]
    assert t.phase == pytest.approx([0.5, 0.25])


def test_collect_refuses_overlapping_trials():
    with pytest.raises(ValueError, match="overlap"):
        collect([np.array([1.0])], np.array([0.0, 1.0]), np.array([1.5, 2.0]), np.array(["x", "y"]))


def test_components_explain_the_variance_in_order(trials):
    real = rates(trials, 16, 1.0)
    parts = fit_components(np.stack([real[trials.labels == k].mean(axis=0) for k in "ab"]))
    assert np.all(np.diff(parts.explained) <= 0)
    assert 0 < parts.explained.sum() <= 1.0


def test_theta_cycles_start_at_the_troughs():
    rate = 1250.0
    time = np.arange(int(4 * rate)) / rate
    noise = np.random.default_rng(0).normal(0, 0.3, len(time))
    _, starts = theta_cycles(np.cos(2 * np.pi * 8 * time) + noise, rate)
    inner = starts[(starts > rate) & (starts < 3 * rate)]
    assert np.diff(inner).mean() / rate == pytest.approx(1 / 8, rel=0.02)
    assert np.cos(2 * np.pi * 8 * time[inner]).mean() < -0.9


def test_along_track_uses_distance_and_drops_slow_runs():
    # The first rat stands still for half of the time.
    position = np.array([np.r_[np.zeros(25), np.linspace(0, 1, 25)], np.linspace(1, 0, 50),
                         np.linspace(0, 1, 50)])
    t = Trials(np.zeros(4, int), np.array([0, 0, 1, 2]), np.array([0.25, 0.75, 0.5, 0.5]),
               np.array(["a", "b", "a"]), 1, np.array([2.0, 2.0, 9.0]), {"position": position})
    out = along_track(t)
    assert len(out) == 2
    assert out.trial.tolist() == [0, 0, 1]
    assert out.phase == pytest.approx([0.0, 0.5, 0.5], abs=0.03)


def test_overlap_of_equal_and_disjoint_bars():
    hits = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1]], bool)
    labels = np.array(["A", "A", "B"])
    assert overlap(hits, labels) == 1.0
    assert overlap(hits, labels, same=False) == 0.0


# ── Mappings ────────────────────────────────────────────────────


@pytest.mark.parametrize("make", [
    lambda t, p, s: rate_loop(t, p, STEP, "AAABAAAB", s),
    lambda t, p, s: sequence_loop(t, p, STEP, "AAABAAAB", s),
])
def test_real_data_repeats_and_shuffled_data_does_not(trials, pieces, make):
    real, random = make(trials, pieces, 0.0), make(trials, pieces, 1.0)
    assert overlap(real.hits, real.labels) > 0.5
    assert overlap(random.hits, random.labels) < 0.3
    assert len(real.events) == len(random.events)
    assert overlap(real.hits, real.labels) > overlap(real.hits, real.labels, same=False) + 0.2


def test_luck_makes_equal_trials_less_alike(trials, pieces):
    strict, loose = (rate_loop(trials, pieces, STEP, luck=x, form="AAAAAAAA") for x in (0, 5.0))
    assert overlap(strict.hits, strict.labels) > overlap(loose.hits, loose.labels) + 0.2


def test_sequence_is_in_order(trials, pieces):
    plan = sequence_loop(trials, pieces, STEP, form="A", sounds=8, hits=16)
    stage = plan.hits[0].argmax(axis=0)
    assert np.corrcoef(stage, np.arange(16))[0, 1] > 0.95


def test_shuffled_sequence_has_no_order_but_uses_many_pieces(trials, pieces):
    orders, used = [], []
    for seed in range(6):
        plan = sequence_loop(trials, pieces, STEP, form="A", hits=16, shuffle=1.0, seed=seed)
        stage = plan.hits[0].argmax(axis=0)
        orders.append(np.corrcoef(stage, np.arange(16))[0, 1])
        used.append(len(set(stage)))
    assert abs(np.mean(orders)) < 0.35
    assert np.mean(used) >= 4


def test_trajectory_is_flatter_when_shuffled(trials, pieces):
    real, random = (trajectory_loop(trials, pieces, STEP, bars=2, shuffle=s) for s in (0.0, 1.0))
    assert np.ptp(random.destruction) < 0.5 * np.ptp(real.destruction)
    assert real.destruction.min() >= 0 and real.destruction.max() <= 0.8
    assert real.density.min() >= 0.25 and real.density.max() <= 1.0


def test_played_trials_are_not_learned_from(trials, pieces):
    with pytest.raises(ValueError, match="shorter form"):
        rate_loop(trials, pieces, STEP, form="A" * 16)
    with pytest.raises(ValueError, match="letters"):
        rate_loop(trials, pieces, STEP, form="AZ")


def test_render_has_the_exact_length_and_repeats(trials, pieces):
    plan = trajectory_loop(trials, pieces, STEP, bars=2)
    sound = render(plan, pieces)
    assert sound.shape == (2 * 16 * STEP, 2)
    assert np.all(np.isfinite(sound))
    assert np.abs(sound).max() == pytest.approx(10 ** (-1 / 20), rel=0.01)
    assert np.array_equal(sound, render(trajectory_loop(trials, pieces, STEP, bars=2), pieces))


def test_trials_survive_saving(trials, tmp_path):
    trials.source = {"citation": "György"}
    trials.save(tmp_path / "t.npz")
    again = Trials.load(tmp_path / "t.npz")
    assert np.array_equal(again.phase, trials.phase)
    assert again.source == trials.source and again.neurons == trials.neurons


# ── Partial reading, from a server on this computer ─────────────


@pytest.fixture
def server():
    content = np.random.default_rng(0).bytes(300_000)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            wanted = self.headers.get("Range")
            if wanted and self.path == "/ranges":
                start, end = (int(v) for v in wanted.removeprefix("bytes=").split("-"))
                body = content[start : end + 1]
                self.send_response(206)
            else:
                body = content
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except ConnectionError:
                pass  # the reader hung up, as it should

        def log_message(self, *args):
            pass

    running = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_port}", content
    running.shutdown()
    running.server_close()


def test_range_file_reads_only_what_is_needed(server, tmp_path):
    url, content = server
    budget = Budget(tmp_path / "ledger.jsonl")
    file = RangeFile(url + "/ranges", len(content), budget, "x", block=1000)
    file.seek(150_500)
    assert file.read(1000) == content[150_500:151_500]
    assert file.received == 2000 and file.requests == 1
    file.seek(150_000)
    file.read(2000)
    assert file.received == 2000  # these blocks were already here
    file.seek(-10, 2)
    assert file.read() == content[-10:]
    assert Budget(tmp_path / "ledger.jsonl").total == file.received


def test_budget_stops_before_the_request(server):
    url, content = server
    file = RangeFile(url + "/ranges", len(content), Budget(limit=5000), "x", block=1000)
    file.read(4000)
    with pytest.raises(BudgetExceeded):
        file.read(4000)
    assert file.received == 4000


def test_two_budgets_share_one_ledger(tmp_path):
    a, b = (Budget(tmp_path / "l.jsonl", limit=100) for _ in range(2))
    a.add("x", 60)
    b.add("y", 30)
    assert a.total == b.total == 90
    with pytest.raises(BudgetExceeded):
        a.check(20)


def test_server_that_ignores_ranges_is_refused(server):
    url, content = server
    file = RangeFile(url + "/whole", len(content), Budget(), "x")
    with pytest.raises(OSError, match="parts of files"):
        file.read(10)


def test_script_writes_loops_without_network(trials, tmp_path):
    trials.save(tmp_path / "motor_reaches.npz")
    rng = np.random.default_rng(2)
    x = np.zeros(4 * 44100)
    for k in range(16):
        x[k * 11025 :][:4000] = 0.4 * rng.normal(size=4000) * np.linspace(1, 0, 4000) ** 2
    source = Audio(np.clip(x, -1, 1), 44100).write(tmp_path / "120-bpm.wav")
    path = Path(__file__).resolve().parents[1] / "scripts" / "neuro_loops.py"
    spec = importlib.util.spec_from_file_location("neuro_loops", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    common = [str(source), "--data", str(tmp_path), "--out", str(tmp_path / "out")]
    # The made-up data has kinds A and B only, so the mapping without a form is used.
    assert script.main([*common, "--mapping", "trajectory", "--shuffle", "0", "1"]) == 0
    files = sorted((tmp_path / "out").glob("*.wav"))
    assert len(files) == 2
    assert len(Audio.read(files[0])) == len(Audio.read(files[1]))
    assert script.main([*common, "--mapping", "theta"]) == 1  # no theta data is stored
