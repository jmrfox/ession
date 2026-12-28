"""Draw every figure used by the documentation in ``docs/``.

Run it from the project folder with:

    uv run scripts/make_doc_figures.py

It writes PNG images into ``docs/figures/``. Give one or more figure
names to draw only those, for example:

    uv run scripts/make_doc_figures.py euclidean lorenz

The figures are drawn from the real output of the library, not from
separate formulas, unless a figure's label says "theory". All random
seeds are fixed, so the same version of the library gives the same
pictures.
"""

import argparse
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from ession import (
    Audio,
    BrownianMotion,
    CellularAutomaton,
    EuclideanRhythm,
    GrainCloud,
    LogisticMap,
    LorenzAttractor,
    LSystem,
    MarkovChain,
    Oscillator,
    OrnsteinUhlenbeck,
    PoissonProcess,
    ToneGraph,
)
from ession.generators.lsystem import PENTATONIC_SCALE
from ession.looplab import CutSettings, OrderSettings, cut, prepare
from ession.looplab.interaction import (
    ControlSettings,
    InteractionSettings,
    apply_preset,
    control_amount,
    control_gain,
    make_interactions,
)
from ession.looplab.ordering import Grid, arrange
from ession.looplab.patterns import drift_curve, plan_pattern
from ession.looplab.render import _duck, _Grid, _rumble_gate, step_samples

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"
SR = Audio.DEFAULT_SAMPLE_RATE

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", BLUE])
CELLS = ListedColormap(["#ffffff", INK])

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "figure.constrained_layout.use": True,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": "#bbbbbb",
        "axes.titlesize": 10.5,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        # Draw every point, so that narrow spectrum peaks keep their height.
        "path.simplify": False,
    }
)


def save(fig, name: str) -> None:
    path = OUT / f"{name}.png"
    # Leave out the version stamp, so unchanged figures stay unchanged.
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    print(f"Wrote {path.relative_to(OUT.parent.parent)}")


# ── Core ─────────────────────────────────────────────────────────


def clipping() -> None:
    """A wave above full scale, before and after a 16-bit file."""
    t = np.arange(int(0.01 * SR)) / SR
    loud = Audio(1.6 * np.sin(2 * np.pi * 200 * t))
    with tempfile.TemporaryDirectory() as folder:
        clipped = Audio.read(loud.write(Path(folder) / "loud.wav"))
    scaled = Audio(loud.data.copy()).normalize(0.95)
    fig, ax = plt.subplots(figsize=(7.5, 3))
    ax.plot(t * 1000, loud.data[:, 0], color=BLUE, label="in memory, peak 1.6")
    ax.plot(t * 1000, clipped.data[:, 0], color=ORANGE, label="read back from a 16-bit file")
    ax.plot(t * 1000, scaled.data[:, 0], color=AQUA, label="after normalize(0.95)")
    ax.set(xlabel="Time (ms)", ylabel="Sample value", xlim=(0, 10))
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "clipping")


def waveforms() -> None:
    """Two periods of each built-in waveform, and the envelope."""
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.4), sharey=True)
    raw = dict(attack=0.0, release=0.0)
    for ax, name in zip(axes, ["sine", "triangle", "sawtooth", "square"]):
        y = Oscillator(name, **raw).generate(100, 0.02).data[:, 0]
        ax.plot(np.arange(len(y)) / SR * 100, y, color=BLUE)
        ax.set(title=name, xlabel="Periods", ylim=(-1.15, 1.15))
    axes[0].set_ylabel("Sample value")
    y = Oscillator("sine", attack=0.01, release=0.03).generate(400, 0.06).data[:, 0]
    axes[4].plot(np.arange(len(y)) / SR * 1000, y, color=BLUE, linewidth=0.9)
    axes[4].set(title="fades: 10 ms, 30 ms", xlabel="Time (ms)")
    save(fig, "waveforms")


def aliasing() -> None:
    """Spectrum of the sawtooth against its true harmonics."""
    f0 = 3010
    y = Oscillator("sawtooth", attack=0, release=0).generate(f0, 1.0).data[:, 0]
    window = np.hanning(len(y))
    mag = np.abs(np.fft.rfft(y * window)) / window.sum() * 2
    freqs = np.fft.rfftfreq(len(y), 1 / SR)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(freqs / 1000, 20 * np.log10(mag + 1e-9), color=BLUE, linewidth=0.9,
            label="ession sawtooth, 3010 Hz")
    k = np.arange(1, int(SR / 2 / f0) + 1)
    ax.plot(k * f0 / 1000, 20 * np.log10(2 / (np.pi * k)), "o", color=ORANGE,
            markersize=8, markeredgecolor="white", label="true harmonics (theory)")
    ax.set(xlabel="Frequency (kHz)", ylabel="Level (dB)", ylim=(-70, 3), xlim=(0, SR / 2000))
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "aliasing")


# ── Rhythm and melody ────────────────────────────────────────────


def euclidean() -> None:
    """Patterns over 16 steps, and one pattern on a circle."""
    fig, (ax, circle) = plt.subplots(
        1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [2.2, 1]}
    )
    pulses = [3, 4, 5, 6, 7, 9, 11, 13]
    for row, k in enumerate(pulses):
        for step, hit in enumerate(EuclideanRhythm(k, 16).pattern):
            ax.add_patch(plt.Rectangle((step + 0.06, row + 0.1), 0.88, 0.8,
                                       color=BLUE if hit else "#eeeeee"))
    ax.set(xlim=(0, 16), ylim=(len(pulses), 0), xlabel="Step (sixteenth notes in one bar)",
           title="Pulses spread over 16 steps")
    ax.set_yticks(np.arange(len(pulses)) + 0.5, [f"{k} pulses" for k in pulses])
    ax.set_xticks(np.arange(0, 16, 4) + 0.5, ["1", "5", "9", "13"])
    ax.grid(False)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)

    pattern = EuclideanRhythm(5, 16).pattern
    angle = np.pi / 2 - 2 * np.pi * np.arange(16) / 16
    x, y = np.cos(angle), np.sin(angle)
    hits = [i for i, hit in enumerate(pattern) if hit]
    loop = hits + hits[:1]
    circle.plot(x[loop], y[loop], color=BLUE)
    circle.plot(x, y, "o", color="#cccccc", markersize=6)
    circle.plot(x[hits], y[hits], "o", color=BLUE, markersize=11, markeredgecolor="white")
    for a, b in zip(hits, hits[1:] + [hits[0] + 16]):
        mid = np.pi / 2 - 2 * np.pi * (a + b) / 32
        circle.text(0.55 * np.cos(mid), 0.55 * np.sin(mid), str(b - a),
                    ha="center", va="center")
    circle.text(0, 1.13, "step 1", ha="center", color=MUTED, fontsize=9)
    circle.set(aspect="equal", xlim=(-1.2, 1.2), ylim=(-1.2, 1.3),
               title="5 over 16: gaps in steps")
    circle.axis("off")
    save(fig, "euclidean")


def markov_chain() -> MarkovChain:
    """The chain used in the README and on the Markov page."""
    return MarkovChain(
        states=["C3", "E3", "G3", None],
        transition_matrix=[
            [0.1, 0.5, 0.3, 0.1],
            [0.4, 0.1, 0.4, 0.1],
            [0.5, 0.3, 0.1, 0.1],
            [0.5, 0.2, 0.3, 0.0],
        ],
    )


def entropy_rate(matrix: np.ndarray) -> float:
    """Entropy rate of a chain, in bits per step."""
    values, vectors = np.linalg.eig(matrix.T)
    pi = np.real(vectors[:, np.argmin(abs(values - 1))])
    pi = pi / pi.sum()
    logs = np.log2(np.where(matrix > 0, matrix, 1.0))
    return float(-(pi[:, None] * matrix * logs).sum())


def markov() -> None:
    """Transition matrix, and entropy rate against temperature."""
    chain = markov_chain()
    fig, (ax, curve) = plt.subplots(1, 2, figsize=(8.5, 3.3))
    ax.imshow(chain.matrix, cmap=BLUES, vmin=0, vmax=0.8)
    names = ["C3", "E3", "G3", "rest"]
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{chain.matrix[i, j]:.1f}", ha="center", va="center")
    ax.set_xticks(range(4), names)
    ax.set_yticks(range(4), names)
    ax.set(xlabel="Next state", ylabel="Current state", title="Transition matrix")
    ax.grid(False)
    temps = np.geomspace(0.05, 20, 160)
    rates = []
    for temp in temps:
        sharpened = (chain.matrix / chain.matrix.max(axis=1, keepdims=True)) ** (1 / temp)
        rates.append(entropy_rate(MarkovChain(chain.states, sharpened).matrix))
    curve.semilogx(temps, rates, color=BLUE)
    own = entropy_rate(chain.matrix)
    curve.plot([1], [own], "o", color=BLUE, markersize=9, markeredgecolor="white")
    curve.annotate(f"original matrix: {own:.2f} bits", (1, own), (0.055, 1.85))
    curve.set(xlabel="Temperature (log scale)", ylabel="Entropy rate (bits per step)",
              title="From fixed pattern to free choice", ylim=(0, 2.1))
    save(fig, "markov")


def tone_graph() -> None:
    """The example graph, with the two kinds of route."""
    graph = ToneGraph([
        ("E2", "G2", 6), ("G2", "Bb2", 6), ("Bb2", "E3", 6),
        ("E2", "E3", 1), ("E2", "F2", 5), ("F2", "E2", 3),
        ("E3", "E2", 2), ("G2", "E2", 1),
    ])
    where = {"E2": (0, 0), "F2": (-1.3, 0), "G2": (0.7, 1), "Bb2": (2.1, 1), "E3": (2.8, 0)}
    shortest = graph.shortest_path("E2", "E3")
    likely = graph.most_likely_path("E2", "E3")
    routes = {(a, b): ORANGE for a, b in zip(shortest, shortest[1:])}
    routes |= {(a, b): BLUE for a, b in zip(likely, likely[1:])}
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for a in graph.nodes:
        for b, weight in graph.successors(a).items():
            (x0, y0), (x1, y1) = where[a], where[b]
            colour = routes.get((a, b), "#aaaaaa")
            bend = 0.22
            ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(
                arrowstyle="-|>", color=colour, linewidth=2 if (a, b) in routes else 1.2,
                shrinkA=17, shrinkB=17, connectionstyle=f"arc3,rad={bend}"))
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            ax.text(mx + bend / 2 * (y1 - y0), my - bend / 2 * (x1 - x0), f"{weight:g}",
                    ha="center", va="center", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    for name, (x, y) in where.items():
        ax.plot(x, y, "o", color="white", markersize=28, markeredgecolor=INK)
        ax.text(x, y, name, ha="center", va="center")
    ax.plot([], [], color=ORANGE, label="fewest steps")
    ax.plot([], [], color=BLUE, label="most likely route")
    ax.plot([], [], color="#aaaaaa", label="other arrows")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax.set(xlim=(-1.7, 3.2), ylim=(-0.65, 1.4))
    ax.axis("off")
    save(fig, "tone_graph")


def lsystem() -> None:
    """The same L-system after 2, 3 and 4 rounds, as piano rolls."""
    system = LSystem("X", {"X": "F[+X][-/X]*F", "F": "F+"})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for ax, rounds in zip(axes, [2, 3, 4]):
        time = 0.0
        for note in system.generate_notes(rounds, "C4", PENTATONIC_SCALE):
            midi = 69 + 12 * np.log2(note.frequency / 440)
            ax.plot([time, time + note.duration], [midi, midi], color=BLUE,
                    linewidth=3, solid_capstyle="butt")
            time += note.duration
        ax.set(title=f"{rounds} rounds, {len(system.expand(rounds))} characters",
               xlabel="Time (beats)")
    axes[0].set_ylabel("Pitch (MIDI note number)")
    save(fig, "lsystem")


# ── Texture ──────────────────────────────────────────────────────


def grain_cloud() -> None:
    """Grain windows, and a schedule drawn as a cloud."""
    t = np.arange(SR * 2) / SR
    source = Audio(np.sin(2 * np.pi * 220 * t))
    fig, (ax, plan) = plt.subplots(
        1, 2, figsize=(9.5, 3.2), gridspec_kw={"width_ratios": [1, 1.7]}
    )
    flat = Audio(np.ones(SR))
    for fade, colour in [(1.0, BLUE), (0.5, ORANGE), (0.1, AQUA)]:
        cloud = GrainCloud(flat, grain_length=50, fade=fade, seed=0)
        shape = cloud.grain_samples(cloud.schedule(0.1)[0])
        ax.plot(np.linspace(0, 50, len(shape)), shape, color=colour, label=f"fade {fade}")
    ax.set(title="Grain window", xlabel="Time in grain (ms)", ylabel="Level", ylim=(0, 1.5))
    ax.legend(loc="upper center", ncols=3, fontsize=8.5, columnspacing=1, handlelength=1.2)
    settings = dict(grain_length=(20, 80), density=40, seed=4)
    for position, colour, label in [((0.55, 0.95), "#aaaaaa", "position (0.55, 0.95)"),
                                    ((0.2, 0.25), BLUE, "position (0.2, 0.25)")]:
        for i, g in enumerate(GrainCloud(source, position=position, **settings).schedule(2)):
            plan.plot([g.onset, g.onset + g.length / 1000], [g.position] * 2, color=colour,
                      linewidth=3, solid_capstyle="butt", label=label if i == 0 else None)
    plan.set(title="Two grain schedules, 40 grains per second", xlabel="Time in output (s)",
             ylabel="Position in source", ylim=(0, 1), xlim=(0, 2.1))
    plan.legend(loc="lower right", fontsize=8.5)
    save(fig, "grain_cloud")


def random_walks() -> None:
    """Raw paths, and what to_control makes of them."""
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 4.8), sharex="col")
    for seed, colour in zip([1, 2, 3], [BLUE, ORANGE, AQUA]):
        axes[0, 0].plot(BrownianMotion(seed=seed).sample(1000), color=colour, linewidth=1)
        axes[1, 0].plot(OrnsteinUhlenbeck(theta=0.02, sigma=1, seed=seed).sample(1000),
                        color=colour, linewidth=1)
    axes[0, 1].plot(BrownianMotion(seed=1).to_control(1000), color=BLUE, linewidth=1)
    axes[1, 1].plot(OrnsteinUhlenbeck(seed=1).to_control(1000), color=BLUE, linewidth=1)
    axes[0, 0].set(title="Brownian motion, three seeds", ylabel="Value")
    axes[1, 0].set(title="Ornstein-Uhlenbeck, three seeds (theta 0.02)", ylabel="Value",
                   xlabel="Step")
    axes[0, 1].set(title="BrownianMotion.to_control fills the range", ylim=(-0.05, 1.05))
    axes[1, 1].set(title="OrnsteinUhlenbeck.to_control (default settings)", ylim=(-0.05, 1.05),
                   xlabel="Step")
    save(fig, "random_walks")


def poisson() -> None:
    """Event times, and the distribution of gaps."""
    fig, (ax, hist) = plt.subplots(
        1, 2, figsize=(9.5, 2.9), gridspec_kw={"width_ratios": [1.8, 1]}
    )
    times = PoissonProcess(rate=8, seed=3).event_times(4.0)
    step = 60 / 150 / 4  # a sixteenth note at 150 beats per minute
    snapped = np.unique(np.round(times / step)) * step
    ax.eventplot([times, snapped, np.arange(0, 4, 1 / 8)], lineoffsets=[2, 1, 0],
                 linelengths=0.6, colors=[BLUE, ORANGE, "#999999"], linewidths=2)
    ax.set_yticks([2, 1, 0], ["Poisson", "snapped to\nsixteenths", "regular"])
    ax.set(xlabel="Time (s)", title="About 8 events per second", xlim=(0, 4))
    ax.grid(axis="y", visible=False)
    gaps = np.diff(PoissonProcess(rate=8, seed=1).event_times(2000))
    hist.hist(gaps, bins=40, range=(0, 0.8), density=True, color=BLUE, edgecolor="white",
              linewidth=0.6, label="measured")
    x = np.linspace(0, 0.8, 200)
    hist.plot(x, 8 * np.exp(-8 * x), color=ORANGE, label="theory")
    hist.set(xlabel="Gap between events (s)", ylabel="Probability density", title="Gaps")
    hist.legend()
    save(fig, "poisson")


def automata() -> None:
    """Four rules from a single live cell."""
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.5))
    for ax, rule in zip(axes, [30, 54, 90, 110]):
        grid = CellularAutomaton(rule, width=128).run(64)
        ax.imshow(grid, cmap=CELLS, interpolation="nearest", aspect="equal")
        ax.set(title=f"Rule {rule}", xlabel="Cell")
        ax.grid(False)
    axes[0].set_ylabel("Generation")
    save(fig, "automata")


def automata_spectral() -> None:
    """The same rows as sound, with few and with many cells."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3), sharey=True)
    for ax, width in zip(axes, [257, 2048]):
        start = np.zeros(width, dtype=int)
        start[round(5000 / (SR / 2) * (width - 1))] = 1  # the cell nearest 5 kHz
        y = CellularAutomaton(90, width=width, seed=1).to_spectral(200, start).data[:, 0]
        n = 256 if width == 257 else 2048
        ax.specgram(y, NFFT=n, noverlap=n * 7 // 8, Fs=SR / 1000, cmap=BLUES, vmin=-75, vmax=-25)
        ax.set(title=f"{width} cells, {len(y) / SR:.2f} seconds", xlabel="Time (ms)")
        ax.grid(False)
    axes[0].set_ylabel("Frequency (kHz)")
    save(fig, "automata_spectral")


def logistic() -> None:
    """Long-run values of the logistic map, and its Lyapunov exponent."""
    rs = np.linspace(2.8, 4.0, 1200)
    fig, (ax, lyap) = plt.subplots(2, 1, figsize=(8.5, 5), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    exponents = []
    for r in rs:
        x = LogisticMap(r, x0=0.4).iterate(1100)[300:]
        ax.plot(np.full(200, r), x[-200:], ",", color=BLUE, alpha=0.5)
        exponents.append(np.mean(np.log2(np.abs(r * (1 - 2 * x)) + 1e-12)))
    ax.set(ylabel="Long-run values of x", title="Logistic map")
    lyap.axhline(0, color=MUTED, linewidth=1)
    lyap.plot(rs, exponents, color=BLUE, linewidth=0.9)
    lyap.set(xlabel="Growth rate r", ylabel="Bits per step", ylim=(-3, 1.2), xlim=(2.8, 4.0),
             title="Lyapunov exponent: above zero is chaos")
    save(fig, "logistic")


def lorenz() -> None:
    """The attractor, and why dt sets the pitch."""
    fig, (ax, wave) = plt.subplots(
        1, 2, figsize=(9.5, 3.4), gridspec_kw={"width_ratios": [1, 1.7]}
    )
    path = LorenzAttractor(dt=0.005).integrate(9000)[1000:]
    ax.plot(path[:, 0], path[:, 2], color=BLUE, linewidth=0.5)
    ax.set(xlabel="x", ylabel="z", title="Path in the x-z plane")
    for offset, dt, colour, label in [(1.2, 1 / SR, ORANGE, "dt = 1/44100"),
                                      (-1.2, 0.75 * 55 / SR, BLUE, "dt = 0.75 · 55/44100")]:
        x = LorenzAttractor(dt=dt).to_audio(0.4).data[:, 0]
        wave.plot(np.arange(len(x)) / SR * 1000, x + offset, color=colour, linewidth=1)
        wave.text(402, offset, label, va="center", color=INK)
    wave.set(xlabel="Time (ms)", title="to_audio output, 0.4 seconds", xlim=(0, 400))
    wave.set_yticks([])
    save(fig, "lorenz")


# ── Combination ──────────────────────────────────────────────────


def entropy_arc() -> None:
    """Slice order over 16 bars as the amount of chance rises and falls."""
    n, bars = 16, 16
    eps = 0.6 * np.sin(np.pi * np.arange(bars) / (bars - 1)) ** 2
    rng = np.random.default_rng(5)
    grid = np.empty((bars, n), dtype=int)
    for bar in range(bars):
        for step in range(n):
            grid[bar, step] = rng.integers(n) if rng.random() < eps[bar] else step
    moved = grid != np.arange(n)
    fig, (ax, curve) = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True,
                                    gridspec_kw={"width_ratios": [2, 1]})
    ax.imshow(moved, cmap=ListedColormap(["#eeeeee", BLUE]), aspect="auto")
    for bar in range(bars):
        for step in range(n):
            if moved[bar, step]:
                ax.text(step, bar, grid[bar, step] + 1, ha="center", va="center",
                        fontsize=7, color="white")
    ax.set_xticks(range(0, 16, 4), [1, 5, 9, 13])
    ax.set_yticks(range(0, 16, 4), [1, 5, 9, 13])
    ax.set(xlabel="Step", ylabel="Bar", title="Replaced steps (number = slice played)")
    ax.grid(False)
    p_same = 1 - eps + eps / n
    p_other = eps / n
    bits = -p_same * np.log2(p_same) - (n - 1) * np.where(
        p_other > 0, p_other * np.log2(np.where(p_other > 0, p_other, 1)), 0)
    curve.plot(bits, np.arange(bars), color=BLUE)
    curve.set(xlabel="Entropy (bits per step)", xlim=(0, 4),
              title="Theory: 4 bits is pure chance")
    save(fig, "entropy_arc")


def auto_kit() -> None:
    """A drum pattern by density, the ducking curve, and the drift curve."""
    fig, (ax, duck, drift) = plt.subplots(
        1, 3, figsize=(11, 3.1), gridspec_kw={"width_ratios": [1.8, 1.4, 1]}
    )
    roles = ["kick", "snare", "ghost", "hat", "perc"]
    drawn = set()
    for density, colour, label in [(0.0, INK, "0 (always)"), (0.5, BLUE, "0.5"),
                                   (1.0, "#a9cdf5", "1")]:
        plan = plan_pattern("breakbeat", 1, density, 0.0, np.random.default_rng(3), "amen")
        for event in plan.events:
            if (event.step, event.role) not in drawn:
                drawn.add((event.step, event.role))
                ax.add_patch(plt.Rectangle((event.step + 0.06, roles.index(event.role) + 0.1),
                                           0.88, 0.8, color=colour))
        ax.plot([], [], "s", color=colour, markersize=8, label=label)
    ax.set(xlim=(0, 16), ylim=(len(roles), 0), xlabel="Step (sixteenth notes in one bar)")
    ax.set_title("Hits that join at each density", pad=22)
    ax.set_yticks(np.arange(len(roles)) + 0.5, roles)
    ax.set_xticks(np.arange(0, 16, 4) + 0.5, ["1", "5", "9", "13"])
    ax.grid(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.98), ncols=3, fontsize=8.5,
              handletextpad=0.2, columnspacing=1)
    grid = _Grid(1, 145.0, SR)
    kicks = [grid.position(s) for s in (0, 4, 8, 12)]
    beats = np.arange(grid.length) / grid.beat
    curve = _duck(kicks, grid.length, grid.beat, SR)
    duck.plot(beats, curve, color="#aaaaaa", label="ducking")
    duck.plot(beats, curve * _rumble_gate("rolling", grid), color=BLUE, label="rolling rumble")
    duck.set(xlabel="Time (beats, kick on each)", ylabel="Volume", xlim=(0, 4), ylim=(0, 1.35))
    duck.set_title("Techno volume curves", pad=22)
    duck.legend(loc="upper right", ncols=2, fontsize=8.5)
    drift.bar(np.arange(1, 9), drift_curve(8, 1.0), color=BLUE)
    drift.set(xlabel="Bar", ylabel="Drift", ylim=(0, 1.05))
    drift.set_title("Drift 1 over 8 bars", pad=22)
    drift.grid(axis="x", visible=False)
    save(fig, "auto_kit")


def loop_lab() -> None:
    """One synthetic break cut in three ways, similarity weights, a new order."""
    rng = np.random.default_rng(2)
    beat = SR // 2
    x = rng.normal(0, 0.002, 4 * beat)
    t = np.arange(beat) / SR
    kick = np.sin(2 * np.pi * (50 * t + 4 * (1 - np.exp(-t / 0.03)))) * np.exp(-t / 0.09)
    snare = rng.normal(0, 0.35, beat) * np.exp(-t / 0.06)
    hat = np.diff(rng.normal(0, 0.15, beat + 1)) * np.exp(-t / 0.02)
    for at, sound in [(0, kick), (1, snare), (1.75, 0.7 * kick), (2.25, kick), (3, snare),
                      (0.5, hat), (1.5, hat), (2.5, hat), (3.5, hat)]:
        a = int(at * beat)
        x[a : a + beat] += sound[: len(x) - a]
    material = prepare(Audio(x, SR), tempo=120)
    fig, (cuts, weights, order) = plt.subplots(
        1, 3, figsize=(11, 3.3), gridspec_kw={"width_ratios": [1.7, 1, 1.5]}
    )
    ways = [("At hits", CutSettings("hits")), ("Equal energy", CutSettings("energy", count=9)),
            ("Beat grid", CutSettings("beats", division=2))]
    seconds = np.arange(len(x)) / SR
    for row, (label, how) in enumerate(ways):
        cuts.plot(seconds[::20], row - 0.42 * x[::20] / np.abs(x).max(), color="#999999", lw=0.5)
        starts = [p.start / SR for p in cut(material, how).pieces]
        cuts.vlines(starts, row - 0.45, row + 0.45, color=ORANGE, lw=1.5)
    cuts.set(ylim=(2.6, -0.6), xlim=(-0.01, 2), xlabel="Time (seconds)",
             title="One drum loop, cut in three ways")
    cuts.set_yticks(range(3), [label for label, _ in ways])
    cuts.grid(False)
    ranks = np.arange(8)
    for q, colour in [(0.0, "#a9cdf5"), (0.5, BLUE), (0.8, INK)]:
        w = (1 - q) ** ranks
        weights.plot(ranks, w / w.sum(), "o-", color=colour, label=f"similarity {q:g}")
    weights.set(xlabel="Rank (0 is the most similar)", ylabel="Chance", ylim=(0, 0.9),
                title="Choosing among 8 other pieces")
    weights.legend(fontsize=8.5)
    pieces = cut(material, ways[0][1])
    grid = Grid(step_samples(120, SR), 1)
    for row, change in enumerate((0.0, 0.5, 1.0)):
        for e in arrange(pieces, pieces, OrderSettings(change=change), grid, seed=1):
            own = min(pieces.pieces, key=lambda p: abs(p.start - e.start)).number
            colour = "#dddddd" if e.piece == own else "#a9cdf5"
            order.add_patch(plt.Rectangle((e.start / SR, row - 0.42), e.length / SR * 0.96, 0.84,
                                          color=colour))
            order.text((e.start + e.length * 0.48) / SR, row, str(e.piece + 1),
                       ha="center", va="center", fontsize=9)
    order.set(xlim=(0, 2), ylim=(2.6, -0.6), xlabel="Time (seconds)", ylabel="Change",
              title="Piece numbers; exchanged ones are blue")
    order.set_yticks(range(3), ["0", "0.5", "1"])
    order.grid(False)
    save(fig, "loop_lab")


def two_recordings() -> None:
    """A rhythm that is taken over, the volume from loudness control, drifting beats."""
    rng = np.random.default_rng(5)
    t = np.arange(SR // 4) / SR
    kick = np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.07)
    click = rng.normal(0, 0.3, len(t)) * np.exp(-t / 0.02)

    def sounds(places: list[tuple[float, np.ndarray]], seconds: float) -> Audio:
        x = np.zeros(int(seconds * SR))
        for at, sound in places:
            a = int(at * SR)
            x[a : a + len(sound)] += sound[: len(x) - a]
        return Audio(x, SR)

    a = sounds([(at / 8, kick if at in (0, 6, 8) else click) for at in (0, 3, 4, 6, 8, 11, 12, 14)], 2)
    tone = np.arange(2 * SR) / SR
    b = Audio(0.3 * np.sin(2 * np.pi * 220 * tone) * (0.4 + 0.6 * (tone * 2 % 1 < 0.9)), SR)
    sets = [cut(prepare(a, "a", 120), CutSettings("hits")),
            cut(prepare(b, "b", 120), CutSettings("equal", count=4))]
    fig, (times, volume, tempo) = plt.subplots(
        1, 3, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1.4, 1.2, 1.2]}
    )
    rows = []
    for share in (0.0, 0.5, 1.0):
        settings = InteractionSettings(bars=1, variations=1)
        apply_preset(settings, "rhythm")
        settings.rhythm.share = share
        m = make_interactions(sets, settings)[0]
        rows.append([e.start / SR for e in m.events[1]])
        leader = [e.start / SR for e in m.events[0]]
    for row, (found, colour) in enumerate(zip([leader, *rows[1:]], (INK, BLUE, BLUE))):
        times.vlines(found, row - 0.35, row + 0.35, color=colour, lw=3)
    times.set_yticks(range(3), ["A", "B, share 0.5", "B, share 1"])
    times.set(ylim=(2.6, -0.6), xlim=(-0.05, 2), xlabel="Time (seconds)",
              title="Events of the leader A and the follower B")
    times.grid(axis="y", visible=False)
    track = a.data
    for release, colour in ((50, "#a9cdf5"), (200, BLUE)):
        s = ControlSettings(depth=12, release=release, high=150)
        gain = 20 * np.log10(control_gain(control_amount(track, SR, s), s))
        volume.plot(np.arange(len(gain))[::50] / SR, gain[::50], color=colour,
                    label=f"release {release} ms")
    volume.set(xlabel="Time (seconds)", ylabel="Volume of B (decibels)", xlim=(0, 2),
               ylim=(-13, 5), title="A lowers B (only the kicks count)")
    volume.legend(fontsize=8.5, loc="upper right", ncols=2)
    beats = 0.2 + np.concatenate([[0], np.cumsum(60 / np.linspace(100, 125, 32))])
    beats += rng.normal(0, 0.012, len(beats))
    played = sounds([(at, kick) for at in beats], beats[-1] + 0.4)
    tempo.plot(beats[1:], 60 / np.diff(beats), ".", color="#999999", label="played")
    for tightness, colour in ((0.0, "#a9cdf5"), (1.0, BLUE)):
        found = prepare(played, "p", 112, timing="loose", tightness=tightness).beats[2:-2] / SR
        tempo.plot(found[1:], 60 / np.diff(found), color=colour, label=f"tightness {tightness:g}")
    tempo.set(xlabel="Time (seconds)", ylabel="Tempo from beat to beat (BPM)", ylim=(90, 150),
              title="A player who speeds up")
    tempo.legend(fontsize=8.5, ncols=2, loc="upper left")
    save(fig, "two_recordings")


def imprinting() -> None:
    """Pictures of the frequencies of a leader, a follower and the imprint."""
    t = np.arange(SR // 2) / SR
    rng = np.random.default_rng(1)
    kick = np.sin(2 * np.pi * 60 * t) * np.exp(-t / 0.08)
    snare = rng.normal(0, 0.3, len(t)) * np.exp(-t / 0.05)
    drums = Audio(np.concatenate([kick, snare, kick, snare]), SR)
    long = np.arange(4 * SR) / SR
    hum = sum(np.sin(2 * np.pi * f * long) for f in range(110, 8000, 220)) * 0.05
    machine = Audio(hum + rng.normal(0, 0.02, len(long)), SR)
    settings = InteractionSettings(variations=1, bars=1)
    apply_preset(settings, "imprint-tone")
    a = prepare(drums, "drums", tempo=120)
    b = prepare(machine, "machine", timing="none")
    sets = [cut(a, settings.recordings[0].cut), cut(b, settings.recordings[1].cut)]
    imprint = make_interactions(sets, settings)[0].mix[:, 0]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8), sharey=True)
    for ax, x, title in zip(axes, (drums.data[:, 0], machine.data[: 2 * SR, 0], imprint), (
        "A, the leader: drums", "B, the follower: a machine", "The imprint of A on B",
    )):
        x = x / np.sqrt(np.mean(x**2)) * 0.1
        ax.specgram(x, NFFT=1024, Fs=SR, noverlap=768, cmap=BLUES, vmin=-110, vmax=-45)
        ax.set(title=title, xlabel="time (seconds)", ylim=(0, 8000))
    axes[0].set_ylabel("frequency (hertz)")
    save(fig, "imprinting")


FIGURES = [
    clipping, waveforms, aliasing, euclidean, markov, tone_graph, lsystem,
    grain_cloud, random_walks, poisson, automata, automata_spectral,
    logistic, lorenz, entropy_arc, auto_kit, loop_lab,
    two_recordings, imprinting,
]


def main() -> None:
    names = [f.__name__ for f in FIGURES]
    parser = argparse.ArgumentParser(description="Draw the documentation figures.")
    parser.add_argument("names", nargs="*", metavar="NAME",
                        help=f"figures to draw (default: all). Choices: {', '.join(names)}")
    args = parser.parse_args()
    unknown = set(args.names) - set(names)
    if unknown:
        parser.error(f"unknown figure: {', '.join(sorted(unknown))}")
    OUT.mkdir(parents=True, exist_ok=True)
    for figure in FIGURES:
        if not args.names or figure.__name__ in args.names:
            figure()


if __name__ == "__main__":
    main()
