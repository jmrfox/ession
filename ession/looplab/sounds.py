"""The sounds the loop lab plays: hits from the source, a synthesized
kick, and texture cut from the source.

Every sound here is either taken from the source recording or, for the
kick, synthesized and tuned to it. Arrays are ``(samples, channels)``
and stereo unless said otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
import pedalboard as pb

from ession.looplab.analysis import Hit, SourceAnalysis

ROLE_SECONDS = {
    "kick": 0.5,
    "snare": 0.35,
    "ghost": 0.2,
    "hat": 0.08,
    "open": 0.3,
    "perc": 0.25,
}
"""Longest length of each role's sound, in seconds."""


def _filter(x: np.ndarray, sr: int, *plugins) -> np.ndarray:
    board = pb.Pedalboard(list(plugins))
    return board(x.T.astype(np.float32), sr).T.astype(np.float64)


def shape(x: np.ndarray, sr: int, seconds: float, decay: float | None = None) -> np.ndarray:
    """Cut a sound to at most ``seconds``, fade it out, and scale its peak to 1.

    If ``decay`` (seconds) is given, an exponential fade is applied over
    the whole sound, which makes any sound short and percussive. A 1 ms
    fade-in and a 5 ms fade-out stop clicks at the cut points.
    """
    n = min(len(x), max(1, int(seconds * sr)))
    y = x[:n].copy()
    if decay is not None:
        t = np.arange(n) / sr
        y *= np.exp(-t / decay)[:, None]
    fade_in = min(n, max(1, int(0.001 * sr)))
    fade_out = min(n, max(1, int(0.005 * sr)))
    y[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    y[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None]
    peak = np.max(np.abs(y))
    return y / peak if peak > 0 else y


def synth_kick(sr: int, root_hz: float, seconds: float = 0.45, punch: float = 5.0) -> np.ndarray:
    """A kick drum made from a sine wave that sweeps down in pitch.

    The pitch starts at ``punch`` times the root and falls to the root
    within about 30 ms; the loudness fades over about 0.2 s. The root
    is the source's strongest low frequency, moved by octaves into the
    range 42 to 84 Hz (see :func:`kick_root`), so the kick is in tune with the source. Returns
    a stereo array (both channels equal) with peak 1.
    """
    f0 = kick_root(root_hz)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    freq = f0 + (punch * f0 - f0) * np.exp(-t / 0.03)
    phase = 2 * np.pi * np.cumsum(freq) / sr
    body = np.sin(phase) * np.exp(-t / 0.2)
    body[: int(0.0015 * sr)] *= np.linspace(0, 1, int(0.0015 * sr))
    return shape(np.column_stack([body, body]), sr, seconds)


def kick_root(root_hz: float) -> float:
    """Move a frequency by whole octaves into the range 42 to 84 Hz.

    The aim is 42 to 62 Hz, but that is less than an octave wide, so
    frequencies between 62 and 84 Hz have no place in it and stay as
    they are.
    """
    f = float(root_hz) if root_hz > 0 else 55.0
    while f > 62:
        f /= 2
    while f < 42:
        f *= 2
    return f


def techno_kick(sr: int, root_hz: float, destruction: float, attack: Hit | None) -> np.ndarray:
    """The distorted industrial kick.

    The body is synthesized (see :func:`synth_kick`) and driven hard
    into distortion. If the source has a low hit, its first 25 ms
    (highpass-filtered above 200 Hz, so only its click remains) is laid
    on top, which gives the kick some of the source's character.
    """
    kick = synth_kick(sr, root_hz, seconds=0.35, punch=6.0)
    kick = _filter(
        kick, sr,
        pb.Distortion(drive_db=14.0 + 16.0 * destruction),
        pb.LowpassFilter(cutoff_frequency_hz=5000.0),
    )
    # Distortion flattens the fade-out, so the kick is given a fresh
    # one; otherwise it would drone into the next beat.
    t = np.arange(len(kick)) / sr
    kick *= np.exp(-t / 0.09)[:, None]
    if attack is not None:
        click = shape(attack.audio, sr, 0.025)
        click = _filter(click, sr, pb.HighpassFilter(cutoff_frequency_hz=200.0))
        kick[: len(click)] += 0.35 * click
    return shape(kick, sr, 0.35)


def pseudo_hits(analysis: SourceAnalysis, count: int = 8) -> list[np.ndarray]:
    """Cut short pieces from the loudest moments of a source without hits.

    The source is scanned in 50 ms windows; the ``count`` loudest windows
    that are at least half a second apart are cut out at 300 ms. They
    are raw material: callers filter them and give them a fast decay so
    that they act like drum hits.
    """
    sr = analysis.sample_rate
    data = analysis.audio.data
    win = int(0.05 * sr)
    n_win = max(1, len(data) // win)
    energy = np.array([np.mean(data[i * win : (i + 1) * win] ** 2) for i in range(n_win)])
    order = np.argsort(-energy)
    chosen: list[int] = []
    min_gap = int(0.5 * sr / win)
    for i in order:
        if energy[i] < 1e-3 * energy[order[0]]:
            break  # 30 dB below the loudest window: nearly silent
        if all(abs(int(i) - c) >= min_gap for c in chosen):
            chosen.append(int(i))
        if len(chosen) == count:
            break
    length = int(0.3 * sr)
    out = []
    for c in sorted(chosen):
        piece = data[c * win : c * win + length]
        if len(piece) < length:
            piece = np.pad(piece, ((0, length - len(piece)), (0, 0)))
        out.append(piece)
    return out


@dataclass
class Kit:
    """The sounds for each role, plus an alternate for some roles.

    ``origin`` says in words where each sound came from.
    """

    sounds: dict[str, np.ndarray]
    alternates: dict[str, np.ndarray]
    origin: dict[str, str]


def build_kit(
    analysis: SourceAnalysis,
    style: str,
    destruction: float,
    rng: np.random.Generator,
) -> Kit:
    """Choose a sound for every role from the source.

    For each band the three strongest hits are the options and one is
    chosen at random. A role whose band has no hits borrows hits from
    the other bands and filters them into the missing band. A source
    without clear hits supplies pieces of its loudest moments instead
    (:func:`pseudo_hits`), shaped with a fast decay.
    """
    sr = analysis.sample_rate
    sounds: dict[str, np.ndarray] = {}
    alternates: dict[str, np.ndarray] = {}
    origin: dict[str, str] = {}

    def pick(options: list, k: int = 3):
        options = options[:k]
        if not options:
            return None, None
        i = int(rng.integers(len(options)))
        alt = options[(i + 1) % len(options)]
        return options[i], alt

    if analysis.has_clear_hits:
        low = analysis.by_band("low")
        mid = analysis.by_band("mid")
        high = analysis.by_band("high")
        everything = sorted(analysis.hits, key=lambda h: -h.strength)
        mid_src = mid or everything
        high_src = high or everything
        main, alt = pick(mid_src)
        sounds["snare"] = shape(main.audio, sr, ROLE_SECONDS["snare"])
        alternates["snare"] = shape(alt.audio, sr, ROLE_SECONDS["snare"])
        if not mid:
            sounds["snare"] = _filter(
                sounds["snare"], sr, pb.HighpassFilter(cutoff_frequency_hz=250.0)
            )
            alternates["snare"] = _filter(
                alternates["snare"], sr, pb.HighpassFilter(cutoff_frequency_hz=250.0)
            )
            origin["snare"] = "source hits, filtered (the source has no middle hits)"
        else:
            origin["snare"] = "source middle hits"
        sounds["ghost"] = sounds["snare"]
        alternates["ghost"] = alternates["snare"]
        h_main, h_alt = pick(high_src)
        hat = shape(h_main.audio, sr, ROLE_SECONDS["open"])
        if not high:
            hat = _filter(hat, sr, pb.HighpassFilter(cutoff_frequency_hz=4000.0))
            origin["hat"] = "source hits, highpass-filtered (the source has no high hits)"
        else:
            origin["hat"] = "source high hits"
        sounds["open"] = shape(hat, sr, ROLE_SECONDS["open"], decay=0.1)
        sounds["hat"] = shape(hat, sr, ROLE_SECONDS["hat"], decay=0.025)
        # Perc: a different hit from the snare's, to add colour.
        perc_opts = [h for h in mid_src + high_src if h is not main] or mid_src
        p_main, p_alt = pick(perc_opts, k=4)
        sounds["perc"] = shape(p_main.audio, sr, ROLE_SECONDS["perc"], decay=0.08)
        alternates["perc"] = shape(p_alt.audio, sr, ROLE_SECONDS["perc"], decay=0.08)
        origin["perc"] = "source hits"
        k_main, _ = pick(low)
    else:
        pieces = pseudo_hits(analysis)
        order = rng.permutation(len(pieces))
        p = [pieces[i] for i in order]
        hp = lambda x, f: _filter(x, sr, pb.HighpassFilter(cutoff_frequency_hz=f))
        bp = lambda x: _filter(
            x, sr,
            pb.HighpassFilter(cutoff_frequency_hz=300.0),
            pb.LowpassFilter(cutoff_frequency_hz=3000.0),
        )
        sounds["snare"] = shape(bp(p[0]), sr, ROLE_SECONDS["snare"], decay=0.07)
        alternates["snare"] = shape(bp(p[1 % len(p)]), sr, ROLE_SECONDS["snare"], decay=0.07)
        sounds["ghost"], alternates["ghost"] = sounds["snare"], alternates["snare"]
        hat = hp(p[2 % len(p)], 5000.0)
        sounds["hat"] = shape(hat, sr, ROLE_SECONDS["hat"], decay=0.02)
        sounds["open"] = shape(hat, sr, ROLE_SECONDS["open"], decay=0.09)
        sounds["perc"] = shape(hp(p[3 % len(p)], 800.0), sr, ROLE_SECONDS["perc"], decay=0.05)
        alternates["perc"] = shape(hp(p[4 % len(p)], 800.0), sr, ROLE_SECONDS["perc"], decay=0.05)
        for role in ("snare", "hat", "perc"):
            origin[role] = "short pieces of the source's loudest moments, filtered and given a fast decay"
        k_main = None

    if style == "techno":
        sounds["kick"] = techno_kick(sr, analysis.root_hz, destruction, k_main)
        origin["kick"] = (
            f"synthesized, tuned to {kick_root(analysis.root_hz):.1f} Hz and distorted"
            + ("; the attack of a source low hit is layered on top" if k_main else "")
        )
    elif k_main is not None:
        sounds["kick"] = shape(k_main.audio, sr, ROLE_SECONDS["kick"])
        origin["kick"] = "source low hit"
    else:
        sounds["kick"] = synth_kick(sr, analysis.root_hz)
        origin["kick"] = f"synthesized, tuned to {kick_root(analysis.root_hz):.1f} Hz (the source has no low hits)"
    return Kit(sounds, alternates, origin)


def choose_segment(
    analysis: SourceAnalysis, seconds: float, pick: int
) -> tuple[int, int, int]:
    """Choose where texture is taken from: one of the four loudest places.

    ``pick`` (0, 1, 2, ...) goes through the places in order of loudness.
    The places are at least half a segment apart, so that they differ,
    and none is more than 12 dB quieter than the loudest, so that a
    silent stretch of the source is never used.

    Candidate starts are the estimated beats when there is a tempo, and
    otherwise points every quarter of ``seconds``. Returns ``(start,
    length, repeat)``: the first two in samples (the length is shortened
    if the source is too short), and how often ``pick`` has already gone
    through all the places.
    """
    sr = analysis.sample_rate
    total = len(analysis.audio)
    length = min(int(seconds * sr), total)
    if len(analysis.beat_starts):
        starts = [int(b) for b in analysis.beat_starts if b + length <= total]
    else:
        step = max(1, length // 4)
        starts = list(range(0, total - length + 1, step))
    if not starts:
        starts = [0]
    power = np.mean(analysis.audio.data**2, axis=1)
    loudness = np.array([float(np.mean(power[s : s + length])) for s in starts])
    places: list[int] = []
    for i in np.argsort(-loudness, kind="stable"):
        if len(places) == 4 or loudness[i] < loudness.max() * 10**-1.2:
            break
        if all(abs(starts[i] - p) >= length / 2 for p in places):
            places.append(starts[i])
    return places[pick % len(places)], length, pick // len(places)


def stretch(x: np.ndarray, target: int) -> np.ndarray:
    """Change the length of ``x`` to ``target`` samples without changing pitch.

    This uses a *phase vocoder* (librosa's ``time_stretch``), which
    smears sharp attacks a little; that is acceptable for texture.
    Lengths within 0.5% are only padded or cut.
    """
    if abs(len(x) / target - 1) > 0.005:
        rate = len(x) / target
        x = np.stack(
            [librosa.effects.time_stretch(x[:, c].copy(), rate=rate) for c in range(x.shape[1])],
            axis=1,
        )
    if len(x) < target:
        x = np.pad(x, ((0, target - len(x)), (0, 0)))
    return x[:target]


def make_circular(x: np.ndarray, length: int, sr: int, fade_seconds: float = 0.03) -> np.ndarray:
    """Turn a piece of sound into a loop of ``length`` samples without a click.

    The last ``fade_seconds`` of the piece is faded out while its start
    is faded in over the same span (an equal-power crossfade), so the
    jump from end to start is hidden. ``x`` must be at least ``length``
    samples; any extra is used as the overlap.
    """
    fade = min(int(fade_seconds * sr), length // 4)
    y = x[:length].copy()
    if fade < 2:
        return y
    if len(x) >= length + fade:
        tail = x[length : length + fade]
    else:
        tail = x[length - fade : length]
        y[length - fade :] *= np.cos(np.linspace(0, np.pi / 2, fade))[:, None]
        tail = tail * 0.0
    ramp = np.linspace(0, np.pi / 2, fade)[:, None]
    y[:fade] = y[:fade] * np.sin(ramp) + tail * np.cos(ramp)
    return y
