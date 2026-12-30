"""From a folder of recordings to one Audacity project.

The steps are: listen to every file, choose the tempo, plan more sounds than
needed, make them, drop the bad ones, keep a varied set, and write the
project with a list of all settings beside it. Listening and making run in
several processes at once.
"""

from __future__ import annotations

import json
import os
import pickle
import signal
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from ession import compiled
from ession.audacity import EXTENSION, Track, write_project
from ession.audio import Audio
from ession.decoding import readable, shape
from ession.kit import halfway, listen, versions
from ession.kit.bench import Bench, material_file
from ession.kit.choose import BASS_LOW, Measured, audible, choose, is_bass, measure, slow_copy
from ession.kit.finish import finished
from ession.kit.listen import KINDS, Heard
from ession.kit.recipes import GROUPS, SOUNDS, Planner, Recipe, draw_plan, shares
from ession.looplab.render import step_samples

MOST_SOUNDS = 120
USUAL_MOST = 60
"""The largest number of sounds if no number is typed."""
"""The largest number of sounds in one project."""

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

Progress = Callable[[float, str], None]
"""Called with the finished share (0 to 1) and a sentence."""


def usual_workers() -> int:
    """Half of the processor cores, and at most four, so that the computer stays usable."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


@dataclass
class KitSettings:
    """The few controls of a kit. The defaults need no change."""

    tempo: float | None = None
    """Project tempo in beats per minute. None takes it from the recordings."""
    sounds: int = 0
    """How many sounds the project gets. 0 depends on the number of recordings."""
    bars: int = 8
    """Usual length of a loop in bars. From 4 bars on, the second half repeats the
    first one with a small change. Some sounds are longer or shorter."""
    wild: float = 0.5
    """0 stays close to the recordings, 1 changes them strongly."""
    seed: int = 1
    """Another seed gives another set. The same seed gives the same set."""
    groups: tuple[str, ...] = tuple(GROUPS)
    stems: bool = False
    """Also write every track as a WAV file."""
    kinds: dict[str, str] = field(default_factory=dict)
    """Corrections: the kind (:data:`ession.kit.listen.KINDS`) of a file, by its name."""
    structure: tuple[str, ...] = ()
    """Files whose hits keep their order and times, and which lead most of the
    others. A part of the file name is enough."""
    workers: int = 0
    """Processes that work at once. 0 is automatic."""
    versions: int | None = None
    """How many sounds also get a calm and an intense version (:mod:`ession.kit.versions`).
    None is automatic: one in five, and at most 8. They come on top of ``sounds``."""

    def validate(self) -> None:
        if self.tempo is not None and not 40 <= self.tempo <= 300:
            raise ValueError("The project tempo must be between 40 and 300 BPM")
        if not 0 <= self.sounds <= MOST_SOUNDS:
            raise ValueError(f"The number of sounds must be from 1 to {MOST_SOUNDS}, or 0 for automatic")
        if self.bars not in (1, 2, 4, 8, 16):
            raise ValueError("The length must be 1, 2, 4, 8 or 16 bars")
        if not 0 <= self.wild <= 1:
            raise ValueError("wild must be between 0 and 1")
        if self.seed < 0:
            raise ValueError("The seed must be 0 or a positive whole number.")
        if not self.groups or set(self.groups) - set(GROUPS):
            raise ValueError(f"Choose at least one kind of sound from {tuple(GROUPS)}")
        if wrong := set(self.kinds.values()) - set(KINDS):
            raise ValueError(f"{sorted(wrong)} is not a kind of recording. Use one of {tuple(KINDS)}")
        if self.versions is not None and not 0 <= self.versions <= MOST_SOUNDS:
            raise ValueError(f"The number of sounds with versions must be from 0 to {MOST_SOUNDS}")
        if self.workers < 0:
            raise ValueError("The number of processes must be 0 (automatic) or more")

    def count(self, files: int) -> int:
        """The number of sounds. Automatic gives 40 for up to 13 recordings, 52 for 20, and 60 at most.

        The automatic number does not contain the instruments (:meth:`shares`).
        """
        return self.sounds or min(USUAL_MOST, max(40, round(16 + 1.8 * files)))

    def versioned(self, sounds: int) -> int:
        """How many of the sounds get a calm and an intense version."""
        return min(8, round(sounds / 5)) if self.versions is None else self.versions

    def shares(self, files: int, groups: tuple[str, ...]) -> dict[str, int]:
        """How many sounds each of the groups gets.

        With the automatic number, instruments come on top, one for every nine other
        sounds. If the total would pass :data:`USUAL_MOST`, the other groups give way.
        """
        count, recorded = self.count(files), tuple(g for g in groups if g != "instruments")
        if self.sounds or not recorded or recorded == groups:
            return shares(count, groups)
        count = min(count, USUAL_MOST * 9 // 10)
        return {**shares(count, recorded), "instruments": round(count / 9)}


# ── Work that runs in other processes ───────────────────────────


@dataclass
class _HearJob:
    name: str
    path: str
    folder: str
    rate: int
    seed: list[int]
    kind: str | None = None
    start: float | None = None
    timing: str | None = None
    structure: bool = False


@dataclass
class _MakeJob:
    number: int
    recipe: Recipe
    folder: str
    tempo: float
    rate: int
    test: bool = True


@dataclass
class _Made:
    measured: Measured | None
    files: dict[str, str]
    problem: str = ""
    seconds: float = 0.0
    """The time that it took to make the sound."""
    halfway: dict[str, dict] = field(default_factory=dict)
    """For each track, what changes in its second half, and by how many decibels."""
    not_low: list[str] = field(default_factory=list)
    """Tracks that were planned as low sounds and are not low."""
    versions: dict[str, _Version] = field(default_factory=dict)
    """The calm and the intense version, if the sound has them."""


@dataclass
class _Version:
    file: str
    measured: dict[str, float]


@dataclass
class _VersionJob:
    number: int
    recipe: Recipe
    file: str
    """The finished normal sound."""
    bar: int
    strict: bool
    features: np.ndarray | None = None
    others: list[np.ndarray] = field(default_factory=list)
    values: dict | None = None
    """Known settings of both versions. They are then only made, and not checked."""


_benches: dict[tuple, tuple[Bench, dict]] = {}


def _hear(job: _HearJob) -> Heard | str:
    """Prepare and describe one recording. Returns a sentence if that fails."""
    try:
        timing = job.timing or listen.timing_for(job.kind)
        with readable(job.path) as sound:
            start = listen.choose_start(sound, job.seed) if job.start is None else job.start
            material = listen.load(job.name, sound, start, job.rate, timing)
            heard = listen.describe(material, job.name, sound, start, timing, job.kind)
        heard.path = job.path
        heard.structure = job.structure
        if job.structure and not listen.steady(heard):  # an unsure tempo must not change its speed
            material.tempo, material.beats, material.is_loop, heard.tempo = None, None, False, None
        with material_file(job.folder, job.name).open("wb") as file:
            pickle.dump(material, file, protocol=pickle.HIGHEST_PROTOCOL)
        np.save(Path(job.folder) / f"{job.name}.slow.npy", slow_copy(material.mono, job.rate))
        return heard
    except sf.LibsndfileError:
        return "it is damaged and cannot be read to its end"
    except Exception as err:  # one bad file must not stop the others
        return str(err).rstrip(".") or repr(err)


def _make(job: _MakeJob) -> _Made:
    """Make and measure one sound, and keep it in a file. A failure is reported."""
    began = time.perf_counter()
    made = _attempt(job)
    made.seconds = round(time.perf_counter() - began, 2)
    return made


def _attempt(job: _MakeJob) -> _Made:
    key = (job.folder, job.tempo, job.rate)
    if key not in _benches:
        _benches.clear()
        _benches[key] = Bench(job.folder, job.tempo, job.rate), {}
    bench, slow = _benches[key]
    recipe = job.recipe
    try:
        def render(bench: Bench, recipe: Recipe) -> dict[str, np.ndarray]:
            tracks = finished(bench, recipe, SOUNDS[recipe.maker].make)
            return {name: audible(data, job.rate) for name, data in tracks.items()}

        tracks, changes = halfway.make(bench, recipe, render)
        for name in recipe.sources:
            if name not in slow:
                slow[name] = np.load(Path(job.folder) / f"{name}.slow.npy")
        found = measure(tracks, recipe, job.rate, bench.bar, {n: slow[n] for n in recipe.sources} if job.test else {})
        if job.test and is_bass(recipe) and not found.problem and found.low < BASS_LOW:
            found.problem = "it is not low enough for a bass"
        files = {}
        if not found.problem:
            for i, (name, data) in enumerate(tracks.items()):
                data = data * found.gains[name]
                files[name] = _save(data, Path(job.folder) / f"sound{job.number}_{i}.wav", job.rate)
        # The kit itself calls the second track of these pairs low. Other names come from the files.
        second = list(tracks)[1:] if recipe.maker in ("pair-low", "pair-opened") else []
        not_low = [n for n in second if found.lows.get(n, 1) < BASS_LOW]
        return _Made(found, files, found.problem, halfway=changes, not_low=not_low)
    except Exception as err:
        return _Made(None, {}, f"it could not be made ({err or type(err).__name__})")


def _save(data: np.ndarray, path: Path, rate: int) -> str:
    data = data.astype(np.float32)
    if data.shape[1] == 2 and np.array_equal(data[:, 0], data[:, 1]):
        data = data[:, :1]  # one channel takes half the space
    sf.write(path, data, rate, subtype="FLOAT")
    return str(path)


def _make_versions(job: _VersionJob) -> dict[str, tuple[_Version, dict]] | str:
    """Both versions of a finished sound with their settings, or a sentence if they do not fit."""
    try:
        normal, rate = sf.read(job.file, always_2d=True)
        low = is_bass(job.recipe)
        if job.values is None:
            made = versions.find(normal, job.recipe, rate, job.bar, job.strict, low, job.features, job.others)
        else:
            made = {}
            for name in versions.NAMES:
                own = {k.removeprefix(f"{name}."): float(v) for k, v in job.values.items() if k.startswith(f"{name}.")}
                data = versions.make(name, normal, rate, job.bar, own, job.strict, low, "halfway" in job.recipe.values)
                made[name] = data, own, versions.describe(versions.Loop(data, rate, job.bar))
        folder = Path(job.file).parent
        return {name: (_Version(_save(data, folder / f"sound{job.number}_{name}.wav", rate), measured), values)
                for name, (data, values, measured) in made.items()}
    except versions.Unfit as err:
        return str(err)
    except Exception as err:  # the normal sound is finished and stays
        return f"they could not be made ({err or type(err).__name__})"


@contextmanager
def _one_thread():
    """New processes use one processor core each for matrix calculations."""
    before = {name: os.environ.get(name) for name in THREADS}
    os.environ.update(dict.fromkeys(THREADS, "1"))
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _start_worker() -> None:
    """Ctrl+C reaches every process. Only the first one answers it, and then ends the others.

    Workers run side by side, so they must not write into the store of machine code.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    compiled.only_read()


class Crew:
    """Runs jobs in several processes. If a process dies, new ones go on."""

    def __init__(self, workers: int, progress: Progress | None = None) -> None:
        self.workers = workers or usual_workers()
        self.progress = progress or _quiet
        self._pool: ProcessPoolExecutor | None = None

    def __enter__(self) -> Crew:
        compiled.prepare(lambda: self.progress(
            0.0, "Preparing the sound analysis (once after an installation, about a minute)"))
        return self

    def __exit__(self, *_) -> None:
        if self._pool:
            self._pool.shutdown(wait=True, cancel_futures=True)

    def run(self, work: Callable, jobs: list, failed: Callable[[str], object]) -> Iterator[tuple[int, object]]:
        """Give the number and the result of each job, as soon as it is finished.

        ``failed`` turns a sentence into the result of a job that never came back.
        """
        if self.workers == 1:
            yield from ((i, work(job)) for i, job in enumerate(jobs))
            return
        left = dict(enumerate(jobs))
        for turn in range(2):
            if not left:
                return
            with _one_thread():
                self._pool = self._pool or ProcessPoolExecutor(self.workers, initializer=_start_worker)
                futures = {self._pool.submit(work, job): i for i, job in left.items()}
            try:
                for future in as_completed(futures):
                    result = future.result()
                    left.pop(futures[future])
                    yield futures[future], result
            except BrokenProcessPool:
                self._pool.shutdown(wait=False, cancel_futures=True)
                self._pool = None
                if turn == 0:  # damaged machine code would stop every process again
                    compiled.repair()
        # Something keeps stopping the processes. Alone, each job can only stop itself.
        for i, job in left.items():
            with _one_thread():
                self._pool = self._pool or ProcessPoolExecutor(1, initializer=_start_worker)
            try:
                result = self._pool.submit(work, job).result()
            except BrokenProcessPool:
                self._pool.shutdown(wait=False)
                self._pool = None
                result = failed("the process that worked on it stopped")
            yield i, result


# ── The whole way ───────────────────────────────────────────────


@dataclass
class Kit:
    """A finished project."""

    project: Path
    listing: Path
    stems: Path | None
    summary: dict


def _quiet(share: float, text: str) -> None:
    pass


def common_rate(paths: Iterable[Path]) -> int:
    """44,100 or 48,000 samples per second: whichever is nearer to more of the files."""
    rates = Counter(48000 if shape(p).samplerate % 48000 == 0 else 44100 for p in paths)
    return max((44100, 48000), key=lambda r: (rates[r], r == 44100))


def _listen(crew: Crew, jobs: list[_HearJob], progress: Progress, end: float) -> tuple[list[Heard], dict[str, str]]:
    heard, skipped = {}, {}
    for done, (i, result) in enumerate(crew.run(_hear, jobs, str), 1):
        if isinstance(result, Heard):
            heard[jobs[i].name] = result
        else:
            skipped[jobs[i].name] = result
        progress(end * done / len(jobs), f"Listened to {done} of {len(jobs)} recordings")
    return [heard[job.name] for job in jobs if job.name in heard], skipped


def _make_all(crew: Crew, recipes: list[Recipe], first: int, folder: Path, tempo: float, rate: int,
              progress: Progress, start: float, end: float, test: bool = True) -> list[_Made]:
    # Sounds of the same recordings are made after each other, to reuse their analysis.
    order = sorted(range(len(recipes)), key=lambda i: (recipes[i].sources[-1], recipes[i].sources[0], i))
    jobs = [_MakeJob(first + i, recipes[i], str(folder), tempo, rate, test) for i in order]
    out: dict[int, _Made] = {}
    for done, (i, made) in enumerate(crew.run(_make, jobs, lambda why: _Made(None, {}, why)), 1):
        out[order[i]] = made
        progress(start + (end - start) * done / len(jobs), f"Made {done} of {len(jobs)} sounds to choose from")
    return [out[i] for i in range(len(recipes))]


def _add_versions(crew: Crew, recipes: list[Recipe], made: list[_Made], kept: list[int], count: int,
                  structure: list[str], bar: int, progress: Progress, start: float, end: float) -> list[dict]:
    """Give up to ``count`` of the kept sounds a calm and an intense version.

    If none fits a sound, the next one gets its chance. Returns the sounds that were left out, with the reason.
    """
    waiting = versions.order([(i, recipes[i], made[i].measured.pulse) for i in kept], structure)
    failed, done = [], 0
    while waiting and done < count:
        size = max(3 * (count - done) // 2, crew.workers)  # some will not fit, and no process should wait
        turn, waiting = waiting[:size], waiting[size:]
        jobs = [_VersionJob(i, recipes[i], next(iter(made[i].files.values())), bar, versions.ordered(recipes[i], structure),
                            made[i].measured.features, [made[k].measured.features for k in kept if k != i]) for i in turn]
        found = dict(crew.run(_make_versions, jobs, str))
        for place, i in enumerate(turn):  # in this order, so that chance does not decide
            if isinstance(found[place], str):
                failed.append({"title": recipes[i].title, "reason": found[place]})
            elif done < count:
                _keep_versions(recipes[i], made[i], found[place])
                done += 1
        progress(start + (end - start) * done / count, f"Made calm and intense versions of {done} sounds")
    return failed


def _keep_versions(recipe: Recipe, made: _Made, found: dict[str, tuple[_Version, dict]]) -> None:
    made.versions = {name: version for name, (version, _) in found.items()}
    recipe.values["versions"] = {f"{name}.{k}": v for name, (_, values) in found.items() for k, v in values.items()}


def listen_to(places: Iterable[str | Path], settings: KitSettings | None = None,
              progress: Progress = _quiet) -> tuple[list[Heard], dict[str, str]]:
    """Only describe the recordings, for example to correct their kinds."""
    settings = settings or KitSettings()
    settings.validate()
    with tempfile.TemporaryDirectory(prefix="ession_kit_", ignore_cleanup_errors=True) as work:
        with Crew(settings.workers, progress) as crew:
            return _hear_places(crew, places, settings, Path(work), progress, 1.0)[:2]


def _hear_places(crew, places, settings, work, progress, end):
    paths, skipped = listen.find_files(places)
    if not paths:
        reasons = "; ".join(f"{name}: {why}" for name, why in skipped.items())
        raise ValueError("There is no sound file that can be read." + (f" {reasons}." if reasons else ""))
    names = listen.unique_names(paths)
    if unknown := set(settings.kinds) - set(names):
        raise ValueError(f"There is no recording {sorted(unknown)[0]!r} whose kind could be corrected.")
    structure = listen.named(settings.structure, names)
    rate = common_rate(paths)
    jobs = [_HearJob(name, str(path), str(work), rate, [settings.seed, i], settings.kinds.get(name),
                     structure=name in structure)
            for i, (name, path) in enumerate(names.items())]
    heard, failed = _listen(crew, jobs, progress, end)
    skipped |= failed
    if not heard:
        reasons = "; ".join(f"{name}: {why}" for name, why in skipped.items())
        raise ValueError(f"No recording can be used. {reasons}")
    for h, label in zip(heard, listen.short_names(h.name for h in heard).values()):
        h.label = label
    return heard, skipped, rate


def make_kit(places: Iterable[str | Path], out: str | Path, settings: KitSettings | None = None,
             progress: Progress = _quiet, name: str = "kit") -> Kit:
    """Make a project from folders and files. Nothing in ``out`` is replaced."""
    s = settings or KitSettings()
    s.validate()
    if Path(out).is_file():  # said now, and not after minutes of work
        raise ValueError(f"{out} is a file. Choose a folder for the project.")
    began = time.time()
    with tempfile.TemporaryDirectory(prefix="ession_kit_", ignore_cleanup_errors=True) as folder:
        work = Path(folder)
        with Crew(s.workers, progress) as crew:
            heard, skipped, rate = _hear_places(crew, places, s, work, progress, 0.2)
            tempo, origin = listen.choose_tempo(heard, s.tempo)
            planner = Planner(heard, s.bars, s.wild, s.seed, tempo=tempo)
            groups = tuple(g for g in s.groups if any(k.group == g and planner.possible(n) for n, k in SOUNDS.items()))
            remarks = _remarks(heard, [g for g in s.groups if g not in groups])
            if not groups:
                raise ValueError(" ".join(remarks))
            wanted = s.shares(len(heard), groups)
            recorded = tuple(g for g in groups if g != "instruments")
            # Instruments are planned and chosen alone, so the other sounds are the same with and without them.
            parts = [{g: wanted[g] for g in recorded}, {g: wanted[g] for g in groups if g not in recorded}]
            recipes, made, kept, dropped = [], [], [], {}
            for number, part in enumerate(parts):
                if not part:
                    continue
                needed = [h.name for h in heard] if number == 0 or not recorded else []
                start, end = ((0.2, 0.8 if parts[1] else 0.93), (0.8 if recorded else 0.2, 0.93))[number]
                first, turn = len(recipes), start + 0.85 * (end - start)
                own = draw_plan(Planner(heard, s.bars, s.wild, s.seed, 2 * number, tempo), part, needed)
                done = _make_all(crew, own, first, work, tempo, rate, progress, start, turn)
                good, bad = _choose(own, done, part, needed, planner.structure)
                missing = [n for n in needed if not any(n in own[i].sources for i in good)]
                if len(good) < sum(part.values()) or missing:  # a second, smaller round
                    short = Counter(part) - Counter(own[i].group for i in good)
                    more = draw_plan(Planner(heard, s.bars, s.wild, s.seed, 2 * number + 1, tempo), dict(short), missing, 2.0, 4)
                    done += _make_all(crew, more, first + len(own), work, tempo, rate, progress, turn, end)
                    own += more
                    good, bad = _choose(own, done, part, needed, planner.structure)
                recipes, made = recipes + own, made + done
                kept += [first + i for i in good]
                dropped |= {first + i: why for i, why in bad.items()}
            if not kept:
                reasons = Counter(dropped.values()).most_common(3)
                raise ValueError("No usable sound could be made. " + "; ".join(f"{n} times: {why}" for why, n in reasons))
            left_out = _add_versions(crew, recipes, made, kept, s.versioned(len(kept)), planner.structure,
                                     16 * step_samples(tempo, rate), progress, 0.93, 0.97)
        remarks += _empty(wanted, [recipes[i].group for i in kept])
        progress(0.97, f"Writing {len(kept)} sounds into the project")
        summary = {
            "kind": "song kit", "seed": s.seed, "tempo": tempo, "tempo_origin": origin, "rate": rate,
            "settings": {**asdict(s), "groups": list(s.groups), "structure": list(s.structure)},
            "recordings": [{**h.values(), "roles": h.roles(),
                            "used": sum(h.name in recipes[i].sources for i in kept)} for h in heard],
            "structure": planner.structure, "remarks": remarks, "skipped": skipped,
            "dropped": [{"reason": why, "seconds": made[i].seconds, **recipes[i].as_dict()} for i, why in sorted(dropped.items())],
        }
        summary["without_versions"] = left_out
        kit = _write([(recipes[i], made[i]) for i in kept], summary, Path(out), f"{name}_seed{s.seed}", s, heard)
    kit.summary["seconds"] = round(time.time() - began, 1)
    kit.listing.write_text(json.dumps(kit.summary, indent=1), encoding="utf-8")
    progress(1.0, f"Finished in {kit.summary['seconds']:.0f} seconds")
    return kit


def _remarks(heard: list[Heard], impossible: list[str]) -> list[str]:
    """What a person should know about the structural recordings, or which ones could be marked."""
    marked = [h for h in heard if h.structure]
    out = [f"{h.name} has no steady rhythm that can be measured with certainty. Its hits keep their order and "
           "times, but it is not fitted to the tempo, and its hits need not fall on the beats of the project."
           for h in marked if not listen.steady(h)]
    if "instruments" in impossible and len(marked) < len(heard):
        rings = [h.name for h in marked if any(h.rings.values())]
        out.append("No recording rings clearly enough to be played as an instrument, so the group Instrument is left out."
                   if not rings else "The group Instrument is left out, because only structural recordings ring clearly: "
                   f"{', '.join(rings)}.")
        impossible = [g for g in impossible if g != "instruments"]
    if impossible:
        out.append("Every recording is structural. These groups need another recording and are left out: "
                   f"{', '.join(GROUPS[g][0] for g in impossible)}.")
    if not marked:
        clear = sorted((h for h in heard if listen.steady(h) and h.certainty >= 0.6 and h.density >= 1),
                       key=lambda h: (-h.roles()["rhythm"], h.name))[:3]
        if clear:
            out.append("These files have the clearest steady rhythm. You can mark them as structural, so that "
                       f"their hits keep their order: {', '.join(h.name for h in clear)}.")
    return out


def _empty(wanted: dict[str, int], groups: list[str]) -> list[str]:
    """A sentence about the groups of which no sound passed the tests."""
    empty = [GROUPS[g][0] for g, count in wanted.items() if count and g not in groups]
    return [f"No sound of these groups passed the tests, so they are empty: {', '.join(empty)}."] if empty else []


def _choose(recipes, made, wanted, needed, structure):
    empty = np.zeros(1)
    measured = [m.measured or Measured(m.problem, empty, 0, 0, 0, {}, {}) for m in made]
    return choose(recipes, measured, wanted, needed, tuple(structure))


def _free(folder: Path, stem: str) -> str:
    """A name that no project, list or folder of stems has yet."""
    name, number = stem, 2
    while any((folder / f"{name}{end}").exists() for end in (EXTENSION, ".json", "_stems")):
        name, number = f"{stem}_{number}", number + 1
    return name


def _write(chosen: list[tuple[Recipe, _Made]], summary: dict, out: Path, stem: str, s: KitSettings,
           heard: list[Heard]) -> Kit:
    """Write the project, the list and the stems.

    Every track starts at time 0 and is muted, because all of them at once
    would be far too loud. The order and the numbers in the names show what
    belongs together. A calm version stands before its sound and an intense one after it.
    """
    out.mkdir(parents=True, exist_ok=True)
    stem = _free(out, stem)
    rate = summary["rate"]
    step = round(15 * rate / summary["tempo"])
    exact = 15 * rate / step
    order = list(GROUPS)
    chosen = sorted(chosen, key=lambda c: (order.index(c[0].group), c[0].maker, c[0].title))
    credit = {h.name: h.credit.get("comment") or " by ".join(
        x for x in (h.credit.get("title") or h.name, h.credit.get("artist")) if x) for h in heard}
    tracks, sounds, numbers = [], [], Counter()
    stems = out / f"{stem}_stems"
    for position, (recipe, made) in enumerate(chosen, 1):
        group = recipe.group
        numbers[group] += 1
        own, about = [], {}

        def add(title: str, file: str) -> None:
            tracks.append(Track(title, file, muted=True))
            own.append(title)
            if s.stems:
                audio = Audio.read(file)
                audio.bit_depth = 24
                audio.metadata = {"title": title, "comment": "Made from: " + "; ".join(
                    dict.fromkeys(credit[n] for n in recipe.sources))}
                audio.write(stems / f"{title.replace('/', '-')}.wav")

        def add_version(name: str) -> None:
            if version := made.versions.get(name):
                title = f"{GROUPS[group][0]} {numbers[group]:02d} {name} {recipe.title}"[:48]
                about[name] = {"track": title, **version.measured}
                add(title, version.file)

        for text in made.not_low:
            before, found, after = recipe.title.rpartition(f" {text}")
            if found:
                recipe.title = f"{before} {text.removeprefix('low ')}{after}"
        add_version("calm")
        for i, (part, file) in enumerate(made.files.items()):
            letter = "abcdefgh"[i] if len(made.files) > 1 else ""
            part = part.removeprefix("low ") if part in made.not_low else part
            add(f"{GROUPS[group][0]} {numbers[group]:02d}{letter} {part or recipe.title}"[:48], file)
        add_version("intense")
        m = made.measured
        sounds.append({"number": position, "tracks": own, "seconds": made.seconds, "pulse": m.pulse, "low_share": m.low,
                       "filled": m.full, "halfway": list(made.halfway.values()), "peaks": list(m.peaks.values()),
                       **({"versions": about} if about else {}), **recipe.as_dict()})
    used = [n for n in credit if any(n in recipe.sources for recipe, _ in chosen)]
    tags = {"title": f"{stem} ({exact:.4f} BPM)", "comment": "Made from: " + "; ".join(credit[n] for n in used)}
    project = write_project(out / f"{stem}{EXTENSION}", tracks, exact, rate, tags)
    summary |= {"tempo_exact": exact, "project": project.name, "tracks": len(tracks),
                "megabytes": round(project.stat().st_size / 1e6, 1), "sounds": sounds}
    listing = out / f"{stem}.json"
    listing.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return Kit(project, listing, stems if s.stems else None, summary)


def make_again(listing: str | Path, numbers: list[int], out: str | Path | None = None, variations: int = 1,
               changes: dict[int | str, object] | None = None, stems: bool = False, workers: int = 0,
               progress: Progress = _quiet, with_versions: bool = True) -> Kit:
    """Make sounds of an earlier kit again, into a new project.

    One variation repeats each sound exactly. More variations add versions
    with the same settings and other random numbers. ``changes`` sets values
    in the recipes, with names such as ``own.order.change``. A sound that has
    a calm and an intense version gets them again, unless ``with_versions`` is False.
    """
    listing = Path(listing)
    try:
        old = json.loads(listing.read_text(encoding="utf-8"))
        known = {entry["number"]: entry for entry in old["sounds"]}
        recordings = {r["name"]: r for r in old["recordings"]}
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError) as err:
        raise ValueError(f"{listing} is not the list of a song kit.") from err
    if wrong := [n for n in numbers if n not in known]:
        raise ValueError(f"The list has no sound {wrong[0]}. It has the numbers 1 to {len(known)}.")
    if not numbers or not 1 <= variations <= 32:
        raise ValueError("Choose at least one sound, and 1 to 32 variations")
    recipes = []
    names = Recipe.__dataclass_fields__
    for number in numbers:
        for turn in range(variations):
            recipe = Recipe(**{k: json.loads(json.dumps(v)) for k, v in known[number].items() if k in names})
            recipe.seed += 1000 * turn
            recipe.title = f"{recipe.title} v{turn + 1}" if variations > 1 else recipe.title
            for key, value in (changes or {}).items():
                _change(recipe.values, str(key), value)
            recipes.append(recipe)
    used = [n for n in recordings if any(n in r.sources for r in recipes)]
    settings = KitSettings(stems=stems, workers=workers, seed=old["seed"])
    with tempfile.TemporaryDirectory(prefix="ession_kit_", ignore_cleanup_errors=True) as folder:
        work = Path(folder)
        with Crew(workers, progress) as crew:
            jobs = [_HearJob(n, recordings[n]["path"], folder, old["rate"], [0], recordings[n]["kind"],
                             recordings[n]["start"], recordings[n]["timing"], recordings[n]["structure"]) for n in used]
            heard, skipped = _listen(crew, jobs, progress, 0.3)
            if skipped:
                name, why = next(iter(skipped.items()))
                raise ValueError(f"The recording {name} is needed again but cannot be used: {why}")
            made = _make_all(crew, recipes, 0, work, old["tempo"], old["rate"], progress, 0.3, 0.9, test=False)
            structure = [n for n in used if recordings[n]["structure"]]
            again = [i for i, r in enumerate(recipes) if with_versions and r.values.get("versions") and made[i].files]
            jobs = [_VersionJob(i, recipes[i], next(iter(made[i].files.values())), 16 * step_samples(old["tempo"], old["rate"]),
                                versions.ordered(recipes[i], structure), values=recipes[i].values["versions"]) for i in again]
            left_out = []
            for place, found in sorted(crew.run(_make_versions, jobs, str)):
                recipe = recipes[again[place]]
                if isinstance(found, str):
                    left_out.append({"title": recipe.title, "reason": found})
                else:
                    _keep_versions(recipe, made[again[place]], found)
        good = [(r, m) for r, m in zip(recipes, made) if m.files]
        if not good:
            raise ValueError(f"No sound could be made again: {made[0].problem}")
        summary = {
            **{k: old[k] for k in ("kind", "seed", "tempo", "tempo_origin", "rate")}, "made_from": listing.name,
            "recordings": [recordings[n] for n in used], "skipped": {},
            "dropped": [{"reason": m.problem, **r.as_dict()} for r, m in zip(recipes, made) if not m.files],
            "without_versions": left_out,
        }
        kit = _write(good, summary, Path(out or listing.parent), f"{listing.stem}_again", settings, heard)
    progress(1.0, "Finished")
    return kit


def _change(values: dict, name: str, value: object) -> None:
    """Set one value of a recipe. ``own.0.order.change`` is a setting of the first recording."""
    first, _, rest = name.partition(".")
    target = values.get(first)
    if isinstance(target, list) and rest:
        place, _, rest = rest.partition(".")
        if not place.isdigit() or int(place) >= len(target):
            raise ValueError(f"Write {first}.0.SETTING or {first}.1.SETTING, because this sound has {len(target)} recordings")
        target = target[int(place)]
    if isinstance(target, dict) and rest:
        target[rest] = value
    elif first in values and not rest:
        values[first] = value
    else:
        raise ValueError(f"This sound has no setting {name!r}. It has {', '.join(values)}.")

