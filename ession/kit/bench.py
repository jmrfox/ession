"""The one place where the kit uses the other parts of ession.

The kinds of sounds in :mod:`ession.kit.recipes` call the methods of a
:class:`Bench`, which knows the prepared recordings and the grid of the
project. If the loop lab or the imprints get new controls, only the values
in the recipes change, because all settings are passed on by their names.

Every method returns stereo sound that lasts a whole number of bars and
whose end leads into its start, except where it says otherwise.
"""

from __future__ import annotations

import pickle
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import librosa
import numpy as np

from ession.audio import Audio
from ession.circular import Memo, as_loop
from ession.looplab.cutting import Material, PieceSet, cut
from ession.looplab.interaction import (
    ControlSettings,
    InteractionSettings,
    RecordingSettings,
    control_amount,
    prepare_recordings,
    render_interaction,
)
from ession.looplab.ordering import Event, Grid, arrange, usable
from ession.looplab.render import exact_tempo, step_samples
from ession.looplab.slicer import Player, SliceSettings, render
from ession.looplab.treatment import draw, stretched, treat

EARLY = 0.003
"""Seconds by which the attack of a hit can start before its line."""

LEVELS = 5
"""Steps between order and disorder in a sound that breaks up and returns."""


def material_file(folder: str | Path, name: str) -> Path:
    return Path(folder) / f"{name}.material"


def folded(material: Material, tempo: float) -> Material:
    """Read the tempo of a steady recording as double or half, if that is nearer.

    A loop of 80 beats per minute is then played at 0.86 times its speed in
    a project with 137, and not at 1.7 times.
    """
    if not material.tempo or material.beats is not None:
        return material
    own, loop = material.tempo, material.is_loop
    while tempo / own > 2**0.5 and own * 2 <= 300:
        own *= 2
    while tempo / own < 2**-0.5 and own / 2 >= 40:
        beats = round(len(material.audio) * own / 60 / material.sample_rate)
        loop = loop and beats % 2 == 0
        own /= 2
    return replace(material, tempo=own, is_loop=loop, joins=material.joins and loop)


def _split(values: dict) -> tuple[dict, dict | None]:
    """The settings of the loop lab, and those of a structural recording (or None)."""
    keep = {k.removeprefix("structure."): v for k, v in values.items() if k.startswith("structure.")}
    return {k: v for k, v in values.items() if not k.startswith("structure.")}, keep or None


class Bench:
    """The prepared recordings, and the grid that all sounds share."""

    def __init__(self, folder: str | Path, tempo: float, rate: int) -> None:
        self.folder, self.tempo, self.rate = Path(folder), tempo, rate
        self.step = step_samples(tempo, rate)
        self.bar = 16 * self.step
        self.exact = exact_tempo(tempo, rate)
        self.memo = Memo(250_000_000)
        self._kept: OrderedDict[tuple, object] = OrderedDict()

    def keep(self, key: tuple, make: Callable[[], object], most: int = 10):
        """The result of ``make``, or the one that was kept under ``key``."""
        if key not in self._kept:
            self._kept[key] = make()
        self._kept.move_to_end(key)
        while len(self._kept) > most:
            self._kept.popitem(last=False)
        return self._kept[key]

    # The recordings

    def material(self, name: str) -> Material:
        def read():
            with material_file(self.folder, name).open("rb") as file:
                return folded(pickle.load(file), self.tempo)  # written by this program itself
        return self.keep(("material", name), read)

    def _times(self, m: Material, slow: int) -> float:
        """The speed at which a structural recording is played."""
        return slow * (m.tempo / self.exact if m.tempo else 1.0)

    def reaches(self, name: str, bars: int, slow: int = 1) -> bool:
        """Whether a structural recording is long enough for ``bars`` without repeating."""
        m = self.material(name)
        return len(m.audio.data) - m.first_beat >= bars * self.bar / self._times(m, slow) - round(EARLY * self.rate)

    def line(self, name: str, bars: int, passage: float, slow: int = 1) -> int | None:
        """The sample at which a passage of a structural recording starts, or None if it is played whole."""
        if not self.reaches(name, bars, slow):
            return None
        m = self.material(name)
        size, early = bars * self.bar / self._times(m, slow), round(EARLY * self.rate)
        data, first = m.audio.data, m.first_beat
        lines = m.grid_lines(16) if m.tempo else np.arange(first, len(data), size / bars)
        lines = [x for x in lines if x >= first - 1 and x + size <= len(data) + early] or [first]
        return round(lines[min(int(passage * len(lines)), len(lines) - 1)])

    def kept(self, name: str, bars: int, line: int | None, slow: int, tape: bool) -> Material:
        """The part of a structural recording that ``bars`` of the project need, from the start of a bar.

        A recording that is longer gives a continuous passage from ``line`` on
        (:meth:`line`). A shorter one is played whole and repeats after
        a whole number of bars, or of beats if it is an exact loop. All distances
        between hits are later multiplied by one factor. ``tape`` does this here,
        and changes the pitch together with the speed. Otherwise every hit is
        placed exactly, and the sound between two hits is stretched
        (``treat.fit`` is then ``stretch``). A recording without a tempo only
        changes its speed with ``slow``.
        """
        m = self.material(name)
        times = self._times(m, slow)
        size, beat = bars * self.bar / times, self.bar / 4 / times  # in samples of the recording
        data, first = m.audio.data, m.first_beat
        early = round(EARLY * self.rate)
        if line is not None:
            data = np.pad(data, ((early, early), (0, 0)))[line : line + round(size)]
        else:
            if m.is_loop:
                period = beat * max(1, round(len(data) / beat))
                data = np.roll(data, early - first, axis=0)
            else:
                period = 4 * beat * max(1, int(np.ceil((len(data) - first) / (4 * beat) - 0.02)))
                data = np.pad(data, ((early, 0), (0, 0)))[first:]
            whole = np.zeros((round(size), 2))
            for start in np.arange(0, size - 1, period):
                part = data[: min(len(data), round(period), len(whole) - round(start))]
                whole[round(start) : round(start) + len(part)] = part
            data = whole
        if tape or abs(12 * np.log2(times)) < 0.5:
            data = librosa.resample(data.T, orig_sr=self.rate, target_sr=self.rate * times, res_type="soxr_hq").T
            data = np.pad(data[: bars * self.bar], ((0, max(0, bars * self.bar - len(data))), (0, 0)))
            times = 1.0
        return replace(
            m, audio=Audio(data, self.rate, 32), tempo=self.exact * times, first_beat=0, beats=None, is_loop=True,
            joins=False, abrupt=True, timing="steady", judgement=None, _pitch=None, _bands=None)

    def pieces(self, name: str, settings: RecordingSettings | SliceSettings, seed: int, slow: int = 1,
               bars: int = 0, keep: dict | None = None) -> PieceSet:
        """The pieces of a recording. ``slow`` 2 reads its tempo as double, so that it is played
        at half speed. ``keep`` belongs to a structural recording (:meth:`kept`)."""
        # Another choice between 0 and 1 often means the same passage, which is then cut only once.
        part = (bars, self.line(name, bars, keep["passage"], slow), keep["tape"]) if keep else None

        def make():
            if part:
                return cut(self.kept(name, bars, part[1], slow, keep["tape"]), settings.cut, seed)
            material = self.material(name)
            if slow > 1 and material.tempo:
                beats = material.beats
                if beats is not None:  # beats between those that were found
                    places = np.arange((len(beats) - 1) * slow + 1) / slow
                    beats = np.interp(places, np.arange(len(beats)), beats).astype(beats.dtype)
                material = replace(material, tempo=material.tempo * slow, beats=beats)
            return cut(material, settings.cut, seed)

        key = ("pieces", name, repr(settings.cut), slow, part,
               seed if settings.cut.method == "grains" else 0)
        return self.keep(key, make)

    def slice_settings(self, values: dict, bars: int, seed: int) -> SliceSettings:
        out = SliceSettings(tempo=self.tempo, bars=bars, variations=1, seed=seed)
        for key, value in _split(values)[0].items():
            out.set(key, value)
        return out

    # The sounds

    def track(self, name: str, values: dict, bars: int, seed: int, slow: int = 1) -> np.ndarray:
        """One recording, cut, ordered and treated."""
        settings = self.slice_settings(values, bars, seed)
        return render(self.pieces(name, settings, seed, slow, bars, _split(values)[1]), settings).mix

    def interact(self, names: list[str], own: list[dict], between: dict, bars: int, seed: int) -> list[np.ndarray]:
        """Recordings that act on each other: one track for each."""
        settings = InteractionSettings(
            recordings=[RecordingSettings() for _ in names], tempo=self.tempo, bars=bars,
            rate=self.rate, levels="equal", variations=1, seed=seed,
        )
        for group in settings.GROUPS:
            getattr(settings, group).on = False
        for recording, values in zip(settings.recordings, own):
            for key, value in _split(values)[0].items():
                recording.set(key, value)
        for key, value in between.items():
            settings.set(key, value)
        settings.validate()
        sets = [self.pieces(n, r, seed, 1, bars, _split(v)[1])
                for n, r, v in zip(names, settings.recordings, own)]
        made = render_interaction(
            prepare_recordings(sets, settings), settings, self.tempo, bars, memo=self.memo)
        return [track.astype(np.float64) for track in made.tracks]

    def passage(self, name: str, start: float, bars: int, semitones: float = 0) -> np.ndarray:
        """A passage of a recording that repeats without a gap."""
        audio = self.material(name).audio
        seconds = bars * self.bar / self.rate
        first = min(round(start * self.rate), max(0, len(audio) - round((seconds + 0.3) * self.rate)))
        data = audio.data[first : first + round((seconds + 0.3) * self.rate)]
        if semitones:
            data = stretched(data, self.rate, 1.0, semitones)
        return as_loop(Audio(data, self.rate, 32), seconds, self.rate, fade=0.12).data

    def loudness(self, sound: np.ndarray, release: float = 120.0) -> np.ndarray:
        """How loud a track is at each sample, from 0 to 1, as a control for another sound."""
        return control_amount(sound, self.rate, ControlSettings(range=18.0, release=release))

    def swing(self, bars: int) -> np.ndarray:
        """A curve that rises from 0 to 1 in the middle, and falls back to 0."""
        return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(bars * self.bar) / (bars * self.bar))

    def breaking(self, name: str, values: dict, bars: int, seed: int) -> np.ndarray:
        """A pattern that starts in order, breaks up bar by bar, and returns.

        The pattern is arranged several times with the same random numbers
        and a growing chance of change and of effects. A larger chance only
        adds changes, so each step is the one before with a little more
        disorder. Every bar is taken from the step that belongs to it.
        """
        grid = Grid(self.step, bars)
        out = np.zeros((grid.length, 2))
        wanted = [round((1 - abs(2 * bar / bars - 1)) * (LEVELS - 1)) for bar in range(bars)]
        for level in sorted(set(wanted)):
            settings = self.slice_settings(values, bars, seed)
            share = level / (LEVELS - 1)
            settings.order.change *= share
            settings.order.evolve *= share
            settings.order.rests *= share
            settings.treat.chance = {k: v * share for k, v in settings.treat.chance.items()}
            settings.validate()
            pieces = self.pieces(name, settings, seed, 1, bars, _split(values)[1])
            player = Player(pieces, settings.treat, grid.step, seed=seed, longest=self.bar)
            for number, event in enumerate(arrange(pieces, pieces, settings.order, grid, seed=seed)):
                if wanted[min(int(event.start // self.bar), bars - 1)] == level:
                    player.play(out, event, number)
        return out

    def roll(self, name: str, values: dict, steps: list[float], seed: int, choices: int = 2) -> np.ndarray:
        """Strong pieces in ever shorter steps, which get louder.

        ``steps`` are the distances between the hits in sixteenth notes.
        """
        bars = max(1, round(sum(steps) / 16))
        settings = self.slice_settings({**values, "treat.fit": "cut"}, bars, seed)
        pieces = self.pieces(name, settings, seed)
        allowed = sorted(usable(pieces), key=lambda i: -pieces.pieces[i].level_db)[:12]
        chosen = np.random.default_rng([seed, 5]).permutation(allowed)[:choices]
        player = Player(pieces, settings.treat, self.step, seed=seed)
        out, at = np.zeros((bars * self.bar, 2)), 0.0
        for number, size in enumerate(steps):
            gain = 0.4 + 0.6 * at / (16 * bars)
            piece = int(chosen[number % len(chosen)])
            player.play(out, Event(at * self.step, size * self.step, piece, gain), number)
            at += size
        return out

    def swell(self, name: str, start: float, bars: int, backwards: bool, pattern: list[int]) -> np.ndarray:
        """A sound that grows until the end of its last bar.

        ``pattern`` holds a 1 for every sixteenth note that is heard. It
        fades in during the first half, so that the growth gets a pulse.
        """
        length = bars * self.bar
        data = self.passage(name, start, bars)
        if backwards:
            data = data[::-1]
        place = np.arange(length) / length
        gate = np.repeat(np.array(pattern, dtype=float), self.step)
        gate = np.tile(gate, -(-length // len(gate)))[:length]
        width = max(3, round(0.004 * self.rate))
        gate = np.convolve(gate, np.hanning(width) / np.hanning(width).sum(), mode="same")
        depth = np.clip(2 * place, 0, 1)
        gain = 10 ** (-36 * (1 - place) / 20) * (1 - depth * (1 - gate) * 0.9)
        gain[-width:] *= np.linspace(1, 0, width)
        return data * gain[:, None]

    def hit(self, name: str, values: dict, choice: float, seed: int) -> np.ndarray:
        """One strong piece that starts exactly at the start of a bar and fades out in it.

        ``choice`` from 0 to 1 picks one of the pieces that stand out.
        """
        settings = self.slice_settings(values, 1, seed)
        pieces = self.pieces(name, settings, seed)
        allowed = sorted(usable(pieces), key=lambda i: -pieces.pieces[i].level_db)
        allowed = allowed[: max(1, -(-2 * len(allowed) // 3))]
        number = allowed[min(int(choice * len(allowed)), len(allowed) - 1)]
        edge = int(0.002 * pieces.material.sample_rate)
        raw = pieces.raw(number)[: self.bar + edge]
        sound, lead = treat(raw, self.rate, settings.treat, draw(settings.treat, [seed, 0, 1, number]),
                            self.bar, self.step, pieces.fade, edge)
        sound = sound[lead : lead + self.bar].copy()
        short = min(len(sound), max(2, round(0.0005 * self.rate)))
        sound[:short] *= np.linspace(0, 1, short)[:, None]
        tail = min(len(sound), round(0.08 * self.rate))
        sound[-tail:] *= np.linspace(1, 0, tail)[:, None]
        return np.pad(sound, ((0, self.bar - len(sound)), (0, 0)))
