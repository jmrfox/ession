"""Describe the recordings of a folder by measurement.

Nothing is known about a file except its sound, its length and its text
tags. (A tempo such as "137 bpm" in the file name is also used, as
everywhere in the loop lab.) The measurements lead to two results:

- The **kind** of a recording, in one word (:data:`KINDS`). A person can
  correct it.
- Its **roles**: numbers from 0 to 1 that say how well it could serve as
  the rhythm, the bass, the sustained sound and so on. The planner
  (:mod:`ession.kit.recipes`) chooses with them. A recording can be good at
  several roles.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from ession.audio import Audio
from ession.instrument import USES, Rhythm, judge
from ession.looplab.cutting import CutSettings, Material, at_rate, cut, find_hits, prepare
from ession.looplab.pitch_track import CLEAR, track_pitch

KINDS = {
    "loop": "rhythmic loop",
    "hit": "single hit",
    "tonal": "tonal or bass material",
    "texture": "sustained texture",
    "changing": "long and changing",
}

ROLES = ("rhythm", "strike", "bass", "body", "sustained", "ringing", "variety", *(f"ring-{use}" for use in USES))
"""rhythm: gives the times. strike: has separate hits. bass: has a pitch.
body: has sound above the bass that can be moved down to become a new bass.
sustained: sounds without pauses. ringing: its hits ring on. variety: contains many different moments.
ring-drums, ring-bass, ring-chords and ring-driven: how well its tones can be played as an
instrument in this way (:func:`ession.instrument.judge`), or 0 if it does not ring clearly."""

WINDOW = 45.0
"""Seconds that are used of a long recording. This limits time and memory."""

PITCH_SECONDS = 12.0
BLOCK = 0.05
SOUND_FILES = {".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff", ".aifc", ".w64", ".caf", ".au"}
OTHER_SOUND = {".m4a", ".aac", ".mp4", ".wma", ".opus", ".alac", ".ac3", ".amr", ".webm"}
"""Sound files that no library of the project can read. They are reported."""


@dataclass
class Heard:
    """What was measured in one recording."""

    name: str
    path: str
    kind: str
    start: float
    """Where the used part starts in the file, in seconds."""
    seconds: float
    """Length of the used part."""
    whole: float
    """Length of the file."""
    timing: str
    """The timing that was asked for: ``auto``, ``steady`` or ``none``."""
    tempo: float | None
    certainty: float
    """How far the tempo can be trusted, from 0 to 1."""
    tempo_origin: str
    hits: int
    pauses: float
    """Share of the time that is 30 decibels or more below the loudest moment."""
    decay: float
    """How many decibels the sound falls from its first to its last third."""
    clarity: float
    """Share of the loud moments that have a clear pitch."""
    pitch: float | None
    """The middle pitch as a piano key number (69 is the A of 440 hertz)."""
    low: float
    """Share of the energy below 150 hertz."""
    brightness: float
    """The frequency in hertz that divides the energy, averaged on a pitch scale."""
    ring: float
    """Seconds in which a hit fades by 60 decibels, or 0 if no hit fades freely."""
    change: float
    """How much the tone colour changes from moment to moment, from 0 to 1."""
    loud: list[float] = field(default_factory=list)
    """Loud places, in seconds from the start of the used part."""
    label: str = ""
    """A short name for the tracks."""
    corrected: bool = False
    """A person chose the kind."""
    structure: bool = False
    """A person marked it as structural: its hits keep their order and their times."""
    credit: dict[str, str] = field(default_factory=dict)
    rings: dict[str, float] = field(default_factory=dict)
    """How well it can be played as an instrument, for each way of playing."""
    clear_hits: float = 0.0
    """Hits per second that are clear enough to lead an instrument."""

    @property
    def density(self) -> float:
        """Hits per second."""
        return self.hits / self.seconds

    def roles(self) -> dict[str, float]:
        """How well the recording fits each of :data:`ROLES`, from 0 to 1."""
        full = 1 - self.pauses
        spread = float(np.clip(self.pauses + self.decay / 40, 0, 1))
        out = {
            "rhythm": 0.05 + 0.25 * float(self.hits >= 8 and 1 <= self.density <= 14),
            "strike": 0.1 + 0.6 * spread + 0.3 * min(self.density / 4, 1.0),
            "bass": 0.05 + 0.75 * self.clarity * (self.pitch is not None) + 0.2 * self.low,
            "body": 0.05 + 0.95 * (1 - self.low) * (0.4 + 0.6 * full) * min(self.seconds / 1.5, 1.0),
            "ringing": 0.02 + 0.98 * float(np.clip((self.ring - 0.5) / 1.0, 0, 1)),
            "sustained": 0.05 + 0.95 * full**2 * min(self.seconds / 4, 1.0),
            "variety": 0.05 + 0.95 * self.change * min(self.seconds / 12, 1.0),
        }
        best = {"loop": "rhythm", "hit": "strike", "tonal": "bass", "texture": "sustained",
                "changing": "variety"}[self.kind]
        # A loop with few hits, such as a pulsing machine, is a weaker source of rhythm.
        moving = 0.3 + 0.7 * min(self.density / 2, 1.0)
        out[best] = max(out[best], (0.6 + 0.4 * self.certainty) * moving if self.kind == "loop" else 0.7)
        if self.kind != "loop":
            out["rhythm"] = min(out["rhythm"], 0.3)
        out |= {f"ring-{use}": self.rings.get(use, 0.0) for use in USES}
        return {name: round(min(value, 1.0), 4) for name, value in out.items()}

    def values(self) -> dict:
        return asdict(self)


TELLING = frozenset("""
    accordion alarm ambience ambient amen anvil bagpipe banjo bass bell bells bird birds bongo bowl brass
    break breakbeat breath breathing brush bubble bus buzz car cello chain chant chime chimes choir chord chords
    church clap clarinet click clock clap conga cowbell crackle crash crowd cymbal didgeridoo door drill drone drum
    drums engine feedback fire flute fly footsteps fuzz gamelan gate glass glitch gong grinder
    guitar hammer harp hat hats hihat hiss horn hum insects kalimba kick kicks lead machine marimba
    metal mallet motor noise oboe ocean organ pad pads piano pipe pipes pluck printer pulse radio rain rattle
    rhodes rhythm ride riff rim ring river saw saxophone scrape scream sea shaker singing siren sitar snare
    snares speech spring springs static steel step steps strings stab sub synth tabla tambourine tape telephone
    thunder tick tom toms tone traffic train trombone trumpet ukulele vibraphone vinyl violin voice voices
    water waves whisper whistle wind wood xylophone
""".split())
"""Words that say what is heard. They are preferred in the names of the tracks."""

VAGUE = frozenset("""
    a and as at basically by fake final for free from full fx general heavy hq im improved in industrial into ir is
    it layer layers lo long loop loops master mic mix mono my new no o of off on one or oneshot part processing
    recording render sample samples seq sequence session sfx short shot shots side sound sounds stereo take the
    to track unexpected version wav well with bpm mp3 flac dry wet game old raw edit
""".split())
"""Words that say little about the sound. They are used only if nothing else is left."""


def _words(name: str) -> list[str]:
    """The words of a file name, without those of its folder or its author.

    Freesound files are called ``number__user__title``: only the title is
    kept. Joined words such as ``wapeSynth`` are separated.
    """
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", Path(name).stem.split("__")[-1])
    words = [w for w in re.split(r"[\s_\-.,()\[\]+&]+", text) if w]
    plain = [w for w in words if len(w) > 1 and not re.fullmatch(r"\d+(bpm)?", w, re.IGNORECASE)]
    return plain or words or ["sound"]


def short_names(names: Iterable[str], longest: int = 16) -> dict[str, str]:
    """A short name for every file, for the names of the tracks.

    At most two words are used, in their original order: first those that
    name a sound (:data:`TELLING`), then others, and vague ones
    (:data:`VAGUE`) only if there is nothing else. A word that many of the
    files share tells nothing either. Files with equal names get a number.
    """
    words = {name: _words(name) for name in names}
    count = Counter(w for own in words.values() for w in {w.lower() for w in own})
    out: dict[str, str] = {}
    for name, own in words.items():
        def rank(place: int) -> tuple[int, int]:
            word = own[place].lower()
            shared = count[word] >= max(3, len(words) / 4)
            return (2 if word in VAGUE or shared else 0 if word in TELLING else 1), place

        order = sorted(range(len(own)), key=rank)
        chosen = [order[0]]
        for place in order[1:]:
            size = sum(len(own[i]) + 1 for i in chosen) + len(own[place])
            if len(chosen) < 2 and rank(place)[0] < 2 and size <= longest \
                    and own[place].lower() != own[order[0]].lower():
                chosen.append(place)
        text = " ".join(own[i] for i in sorted(chosen))[:longest]
        plain, number = text, 2
        while text in out.values():
            text, number = f"{plain[:longest - 3]} {number}", number + 1
        out[name] = text
    return out


def find_files(places: Iterable[str | Path]) -> tuple[list[Path], dict[str, str]]:
    """The sound files in folders and lists of files, sorted by name.

    Only the files directly in a folder are taken, not those in folders
    inside it. The second result says why a file is left out.
    """
    found: dict[Path, None] = {}
    skipped: dict[str, str] = {}
    for place in map(Path, places):
        if place.is_dir():
            inside = [p for p in place.iterdir() if p.is_file()]
            chosen = [p for p in inside if p.suffix.lower() in SOUND_FILES | OTHER_SOUND]
        elif place.is_file():
            chosen = [place]
        else:
            raise ValueError(f"There is no file or folder {place}")
        found.update(dict.fromkeys(p.resolve() for p in chosen))
    usable = []
    for path in sorted(found, key=lambda p: (p.name.lower(), str(p))):
        try:
            info = sf.info(str(path))
        except (sf.LibsndfileError, OSError):
            kind = path.suffix.lower()
            skipped[path.name] = (
                f"{kind} files cannot be read here. Convert the file to WAV or FLAC first"
                if kind in OTHER_SOUND else "it could not be read as sound"
            )
            continue
        if info.channels > 2:
            skipped[path.name] = f"it has {info.channels} channels, and only 1 or 2 can be used"
        elif info.frames == 0:
            skipped[path.name] = "it is empty"
        else:
            usable.append(path)
    return usable, skipped


def unique_names(paths: list[Path]) -> dict[str, Path]:
    """A different name for every file, also if folders hold equal names.

    Names that differ only in capital letters count as equal, because the
    working files are named after them, and Windows does not tell such names apart.
    """
    out: dict[str, Path] = {}
    taken = set()
    for path in paths:
        name, number = path.name, 2
        while name.lower() in taken:
            name, number = f"{path.stem} ({number}){path.suffix}", number + 1
        taken.add(name.lower())
        out[name] = path
    return out


def choose_start(path: Path, seed: list[int]) -> float:
    """Which part of a long recording is used, in seconds.

    The part is drawn at random from the louder half of all parts, so another
    seed can use another part. The file is read in blocks and never as a whole.
    """
    info = sf.info(str(path))
    if info.duration <= 1.25 * WINDOW:
        return 0.0
    size = info.samplerate // 2
    power = np.array([np.mean(b**2) for b in sf.blocks(str(path), size, dtype="float32")])
    width = int(WINDOW * info.samplerate / size)
    total = np.concatenate([[0.0], np.cumsum(power)])
    sums = total[width:] - total[:-width]
    good = np.flatnonzero(sums >= np.median(sums))
    return float(np.random.default_rng(seed).choice(good) * size / info.samplerate)


def read_part(path: str | Path, start: float) -> Audio:
    """The used part of a file, with its text tags."""
    with sf.SoundFile(str(path)) as file:
        rate, whole = file.samplerate, file.frames
        first = round(start * rate)
        file.seek(first)
        size = whole - first
        if whole / rate > 1.25 * WINDOW:
            size = min(size, round(WINDOW * rate))
        audio = Audio(file.read(size, dtype="float64"), rate, 32)
        tags = file.copy_metadata()
    audio.metadata = {k: v for k, v in tags.items() if k in Audio.TAGS and v}
    return audio


def load(name: str, path: str | Path, start: float, rate: int, timing: str = "auto") -> Material:
    """The used part of a recording as material at the common sample rate."""
    audio = read_part(path, start)
    try:
        material = prepare(audio, name, timing=timing)
    except ValueError:
        if timing != "steady":
            raise
        material = prepare(audio, name)  # too few hits for the steady tempo that was asked for
    # Converted as a piece set, because that keeps the seam of a loop clean.
    return at_rate(cut(material, CutSettings(method="equal", count=1)), rate).material


def describe(material: Material, name: str, path: str | Path, start: float = 0.0,
             timing: str = "auto", kind: str | None = None) -> Heard:
    """Measure a recording. ``kind`` is the correction of a person, if there is one."""
    mono, rate = material.mono, material.sample_rate
    seconds = len(mono) / rate
    block = max(1, round(BLOCK * rate))
    count = max(1, len(mono) // block)
    cutoff = mono[: count * block] if len(mono) >= block else np.pad(mono, (0, block - len(mono)))
    level = 10 * np.log10((cutoff.reshape(count, block) ** 2).mean(axis=1) + 1e-12)
    level -= level.max()
    loud = level > -30
    third = max(1, int(loud.sum()) // 3)
    decay = float(np.clip(level[loud][:third].mean() - level[loud][-third:].mean(), 0, 40))
    # The preparation has counted the hits already, unless there are very few.
    hits = material.judgement.hits if material.judgement else len(find_hits(material, 0.5, 60.0))

    # Pitch, in the loudest stretch only, because it takes long to measure.
    size = min(len(mono), round(PITCH_SECONDS * rate))
    width = size // block
    total = np.concatenate([[0.0], np.cumsum(level.clip(-30))])
    first = int(np.argmax(total[width:] - total[:-width])) * block if 0 < width < count else 0
    track = track_pitch(mono[first : first + size], rate)
    places = np.minimum(
        ((np.arange(len(track.midi)) * track.seconds_per_frame * rate + first) // block).astype(int),
        count - 1)
    heard = loud[places]
    clear = heard & (track.clarity >= CLEAR)
    clarity = float(clear.sum() / max(1, heard.sum()))
    pitch = float(np.median(track.midi[clear])) if clarity >= 0.1 else None

    size = 2048
    spectrum = np.abs(librosa.stft(
        np.pad(mono, (0, max(0, size - len(mono)))).astype(np.float32), n_fft=size, hop_length=size)) ** 2
    hz = np.fft.rfftfreq(size, 1 / rate)
    power = spectrum.sum(axis=1)
    audible = hz > 20
    share = power[audible] / (power[audible].sum() + 1e-20)
    brightness = float(np.exp(np.sum(share * np.log(hz[audible]))))
    bank = librosa.filters.mel(sr=rate, n_fft=size, n_mels=24, fmin=30.0)
    bands = bank @ spectrum
    kept = bands[:, bands.sum(axis=0) > 1e-3 * bands.sum(axis=0).max()]
    shape = 10 * np.log10(kept / (kept.sum(axis=0) + 1e-20) + 1e-4)
    change = float(np.clip(shape.std(axis=1).mean() / 10, 0, 1))

    judged = material.judgement
    if not material.tempo:
        certainty = 0.0
    elif material.tempo_origin in ("from the file name", "set by hand"):
        certainty = 1.0
    elif judged and judged.trusted:
        certainty = judged.regularity
    else:
        certainty = 0.6 * judged.regular_parts if judged else 0.0
    pauses = float(1 - loud.mean())
    found = kind or guess_kind(seconds, hits, material.tempo, certainty, pauses, decay, clarity, change)
    order = np.argsort(-level, kind="stable")
    places = []
    for i in order:  # loud places that are at least a second apart
        if all(abs(i - p) * BLOCK >= 1 for p in places):
            places.append(int(i))
        if len(places) == 12:
            break
    whole = sf.info(str(path)).duration if Path(path).is_file() else seconds
    try:
        clear_hits = len(Rhythm.from_loop(material.audio).starts) / seconds
    except ValueError:  # too few of them, or the recording is too short
        clear_hits = 0.0
    return Heard(
        name, str(path), found, start, round(seconds, 3), round(whole, 3), timing,
        material.tempo, round(certainty, 3), material.tempo_origin, hits, round(pauses, 3),
        round(decay, 2), round(clarity, 3), None if pitch is None else round(pitch, 2),
        round(float(share[hz[audible] < 150].sum()), 3), round(brightness, 1),
        round(ring_time(mono, rate), 2), round(change, 3),
        [round(p * BLOCK, 2) for p in places], short_names([name])[name], kind is not None,
        credit={k: v for k, v in material.audio.metadata.items() if k in ("artist", "title", "comment")},
        rings=judge(material.audio).uses, clear_hits=round(clear_hits, 3),
    )


def ring_time(mono: np.ndarray, rate: int) -> float:
    """How long the hits of a recording ring on: the seconds in which they fade by 60 decibels.

    After each clear rise in level, a straight line is laid through the
    decibels until the next rise. The result is the middle one of the ten strongest
    hits. A sound that does not fade, such as a drone, has 0.
    """
    block = max(1, round(0.01 * rate))
    count = len(mono) // block
    if count < 20:
        return 0.0
    level = 10 * np.log10((mono[: count * block].reshape(count, block) ** 2).mean(axis=1) + 1e-12)
    level = np.concatenate([np.full(6, level.max() - 60), np.maximum(level - level.max(), -60)
                            + level.max()])  # silence before the start lets a first hit count
    top = level.max()
    peaks = [i for i in range(6, len(level) - 8)
             if level[i] > top - 25 and level[i] == level[max(0, i - 5) : i + 6].max()
             and level[i] - level[i - 6 : i].min() > 9]
    found = []
    for i in sorted(peaks, key=lambda i: -level[i])[:10]:
        later = level[i : i + 150]
        lowest = np.minimum.accumulate(later)
        ends = np.flatnonzero((later > lowest + 6) | (later < top - 50))
        part = later[: ends[0] if len(ends) else len(later)]
        if len(part) >= 8:
            slope = np.polyfit(np.arange(len(part)) * 0.01, part, 1)[0]
            fell = part[0] - part[-1]
            found.append(min(60 / -slope, 10.0) if slope < -3 and fell > 4 else 0.0)
    return float(np.median(found)) if found else 0.0


def guess_kind(seconds: float, hits: int, tempo: float | None, certainty: float, pauses: float,
               decay: float, clarity: float, change: float) -> str:
    """One word for a recording (:data:`KINDS`)."""
    if tempo and certainty >= 0.4 and hits >= 4:
        return "loop"
    if seconds < 1 or seconds <= 8 and hits <= 3 and decay >= 6:
        return "hit"
    if clarity >= 0.45:
        return "tonal"
    if seconds >= 20 and (change >= 0.45 or pauses >= 0.35):
        return "changing"
    if seconds <= 8 and hits <= 3 and pauses >= 0.3:
        return "hit"
    return "texture"


def timing_for(kind: str | None) -> str:
    """The timing to ask for, if a person has corrected the kind."""
    return "auto" if kind is None else "steady" if kind == "loop" else "none"


def steady(h: Heard) -> bool:
    """Whether the recording has a tempo that can be trusted."""
    return h.kind == "loop" and bool(h.tempo)


def named(texts: Iterable[str], names: Iterable[str]) -> list[str]:
    """The recordings that a person means. A part of the file name is enough if it fits only one."""
    names = list(names)
    out = []
    for text in texts:
        fits = [n for n in names if n == text] or [n for n in names if text.strip().lower() in n.lower()]
        if len(fits) != 1 or not text.strip():
            what = "fits several files" if len(fits) > 1 else "is not part of any file name"
            raise ValueError(f"{text!r} {what}. Choose one of: {', '.join(fits or names)}")
        out += [n for n in fits if n not in out]
    return out


def choose_tempo(heard: list[Heard], typed: float | None = None) -> tuple[float, str]:
    """The project tempo and where it comes from.

    It is the tempo of the rhythmic recording from which the others are the
    least far away. A tempo and its double count as equal here, because a
    loop of 80 beats per minute also fits a project with 160. The result is
    brought between 90 and 180. Structural recordings decide alone, if one of
    them has a tempo that can be trusted.
    """
    if typed:
        return float(typed), "typed"
    loops = [h for h in heard if steady(h) and h.structure] or [h for h in heard if steady(h)]
    if not loops:
        return 120.0, "the default, because no recording has a clear tempo"

    def effort(tempo: float) -> float:
        gaps = [np.log2(h.tempo / tempo) for h in loops]
        rest = [g - round(g) for g in gaps]  # negative: the recording is played faster, which soon sounds hectic
        return sum(h.certainty * max(r, -1.3 * r) for h, r in zip(loops, rest))

    best = min(loops, key=lambda h: (round(effort(h.tempo) - 0.05 * h.certainty, 4), h.name))
    tempo = best.tempo
    while tempo < 90:
        tempo *= 2
    while tempo > 180:
        tempo /= 2
    return float(tempo), f"from {best.name}"
