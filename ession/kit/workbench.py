"""Hear the sounds of a finished kit again, change them, and write the chosen ones. This is the logic without a page.

A :class:`Workbench` opens the list (``.json``) of a kit. The sounds that a
person hears are the tracks of the project beside it. If the project is missing or was
saved by Audacity, they are made again from the list.

Every sound can have one **changed version**. It is made from the recipe of the sound, in two ways:

- :meth:`Workbench.change` with ``another`` draws a new recipe of the same kind from
  the same recordings.
- Three controls change the recipe (:data:`CONTROLS`). *Density* changes how
  many hits play. *Harshness* and *pitch* act on the finished sound (:mod:`ession.kit.finish`).

A **calm** or **intense** version (:mod:`ession.kit.versions`) is an extra track of a sound. It
can be heard and written, but only the normal sound can be changed.

The changes are ordinary values of the recipe, so ``make_again`` understands
the list of a project with changed sounds as well.

A process of its own makes the changes, and keeps prepared recordings and pieces for the
next one. Another one prepares the remaining recordings in the meantime. Prepared
recordings are also kept on the disk (:data:`STORE`), so that a kit is ready sooner the next time.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import re
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import fft

from ession.audacity import EXTENSION, Track, stored_sound, stored_tracks, write_project
from ession.audio import Audio
from ession.decoding import readable
from ession.kit import halfway, listen, versions
from ession.kit.bench import material_file
from ession.kit.build import (
    Kit,
    _free,
    _Made,
    _make,
    _make_versions,
    _MakeJob,
    _one_thread,
    _start_worker,
    _VersionJob,
)
from ession.kit.choose import slow_copy
from ession.kit.listen import Heard
from ession.kit.recipes import SOUNDS, Planner, Recipe
from ession.looplab.render import exact_tempo, step_samples

CONTROLS = {"density": (-1.0, 1.0), "harshness": (-1.0, 1.0), "pitch": (-24.0, 12.0)}
"""The controls with their lowest and highest values. 0 changes nothing. The pitch is in semitones."""

NO_DENSITY = {"hit", "fill", "swell", "break-up", "instrument-chords"}
"""Kinds of sounds without a rhythm that can get more or fewer hits."""

SPARSE = 0.65
"""The share of the hits that is left out at the lowest density."""

STORE = Path(__file__).resolve().parents[2] / "audio" / "prepared"
"""Prepared recordings of all kits. The folder can be deleted at any time."""

STORE_BYTES = 1_000_000_000
"""The largest size of the store. The recordings that were not used for the longest time go first."""

TRIES = 3
"""So many new recipes are tried if one gives a sound that does not pass the tests of the kit."""


# ── Changing a recipe ───────────────────────────────────────────


def _owns(recipe: Recipe) -> list[dict]:
    """The settings of the recordings whose hits can be heard as a rhythm."""
    own = recipe.values.get("own", [])
    own = [own] if isinstance(own, dict) else own
    return [x for i, x in enumerate(own) if i == 0 or "order.method" in x]


def _kept(own: dict) -> bool:
    return any(k.startswith("structure.") for k in own)


def controls(recipe: Recipe) -> dict[str, tuple[float, float]]:
    """The controls that have an effect on a sound, with their lowest and highest values."""
    out = dict(CONTROLS)
    if recipe.maker in NO_DENSITY or not (_owns(recipe) or "share" in recipe.values):
        del out["density"]
    elif not _can_grow(recipe):
        out["density"] = (-1.0, 0.0)
    return out


def _can_grow(recipe: Recipe) -> bool:
    """Whether more hits are possible. The hits of a structural recording can only return."""
    v = recipe.values
    if "share" in v:
        return "pattern" in v or v["share"] < 0.9
    if v.get("between", {}).get("rhythm.on"):
        return True
    return any(not _kept(own) or own.get("order.thin", 0) > 0.15 for own in _owns(recipe))


def _denser(own: dict, amount: float) -> None:
    """More (up to 1) or fewer (down to -1) hits of one recording."""
    thin = own.get("order.thin", 0)
    if amount < 0:
        own["order.thin"] = round(thin + max(0, SPARSE - thin) * -amount, 3)
        return
    own["order.thin"] = round(thin * (1 - amount), 3)
    if _kept(own):  # its hits keep their order and their times
        return
    if "order.rests" in own:
        own["order.rests"] = round(own["order.rests"] * (1 - amount), 3)
    if own.get("order.method") == "euclid":
        own["order.pulses"] = min(own["order.cycle"], round(own["order.pulses"] * (1 + amount)))
    elif own.get("order.rhythm") == "even" and own.get("order.step", 2) > 1 and amount > 0.3:
        own["order.step"] = own.get("order.step", 2) // 2
    else:  # pieces that are repeated quickly
        own["chance.stutter"] = round(max(own.get("chance.stutter", 0), 0.7 * amount), 3)


def changed(recipe: Recipe, values: dict[str, float]) -> Recipe:
    """The recipe with the values of the controls. The given one stays as it is."""
    out, allowed = copy.deepcopy(recipe), controls(recipe)
    out.values.pop("versions", None)  # they belong to the sound as it was
    now = {k: float(np.clip(values.get(k, 0), *allowed[k])) for k in allowed}
    amount, v = now.get("density", 0), out.values
    if amount:
        def share(old: float) -> float:
            return round(old + amount * (1 - old if amount > 0 else SPARSE * old), 3)

        if "share" in v:
            v["share"] = share(v["share"])
            if amount > 0 and "density" in v.get("pattern", {}):
                v["pattern"]["density"] = share(v["pattern"]["density"])
            elif amount > 0 and "pulses" in v.get("pattern", {}):
                v["pattern"]["pulses"] = min(16, round(v["pattern"]["pulses"] * (1 + amount)))
        else:
            if v.get("between", {}).get("rhythm.on"):
                v["between"]["rhythm.share"] = share(v["between"]["rhythm.share"])
            for own in _owns(out):
                _denser(own, amount)
    # What an earlier list asked for stays, and the new values are added to it.
    before = v.get("finish", {})
    v["finish"] = {"harshness": float(np.clip(before.get("harshness", 0) + now["harshness"], -1, 1)),
                   "pitch": float(np.clip(before.get("pitch", 0) + now["pitch"], -36, 36))}
    return out


def another(recipe: Recipe, recordings: list[dict], settings: dict, tempo: float, seed: int) -> Recipe:
    """A new recipe of the same kind, from the same recordings in the same places."""
    known = Heard.__dataclass_fields__
    heard = [Heard(**{k: v for k, v in r.items() if k in known}) for r in recordings]
    wild = settings.get("wild", 0.5)
    planner = Planner([h for h in heard if h.name in recipe.sources], recipe.bars, wild, seed, tempo=tempo)
    planner.root = Planner(heard, recipe.bars, wild, seed, tempo=tempo).root  # the note that all basses share
    # The loops that are close to a structural recording leave nothing to chance.
    maker = "drums" if recipe.maker == "drums-kept" else recipe.maker
    for _ in range(200):
        try:
            new = SOUNDS[maker].plan(planner)
        except (ValueError, IndexError):  # a recording that does not fit this part, for example without a pitch
            break
        # A drawing without any effect would sound like the recording again.
        plain = recipe.maker == "drums-kept" and not any(k.startswith("chance.") for k in new.values["own"])
        if new.sources == recipe.sources and not plain:
            break
    else:
        new = None
    if new is None or new.sources != recipe.sources:
        new = copy.deepcopy(recipe)
        new.seed = int(planner.rng.integers(1, 1_000_000))
    new.title, new.values = recipe.title, {k: v for k, v in new.values.items() if k != "halfway"}
    if before := recipe.values.get("halfway"):
        (new.values["halfway"],) = halfway.plan([before["ordered"]], [seed, 7])
    if before := recipe.values.get("finish"):
        new.values["finish"] = dict(before)
    return new


# ── Work that runs in other processes ───────────────────────────


@lru_cache(maxsize=1)
def _program() -> str:
    """Changes with the parts of ession that prepare a recording, so that no outdated result is used."""
    package = Path(__file__).resolve().parents[1]
    files = [*sorted((package / "looplab").glob("*.py")), package / "kit" / "listen.py",
             *(package / f"{name}.py" for name in ("audio", "circular", "decoding"))]
    return hashlib.sha1(b"".join(f.read_bytes() for f in files) + f"{np.__version__} {librosa.__version__}".encode()).hexdigest()


def _stored_name(rate: int, recording: dict) -> str:
    """The name in the store. It is another one if the file, the used part or the program changes."""
    file = Path(recording["path"]).stat()
    known = [recording[k] for k in ("name", "path", "start", "timing", "structure", "tempo")]
    return hashlib.sha1(json.dumps([*known, file.st_size, file.st_mtime_ns, rate, _program()]).encode()).hexdigest()


def _give(source: Path, target: Path) -> None:
    """The same file at a second place. A link takes no space, but needs the same disk."""
    part = target.with_name(f"{target.name}.{os.getpid()}")
    try:
        os.link(source, part)
    except FileNotFoundError:
        raise
    except OSError:
        shutil.copyfile(source, part)
    try:
        os.replace(part, target)
    except PermissionError:  # another process was first
        part.unlink(missing_ok=True)


def _tidy() -> None:
    """Keep the store below its largest size."""
    sizes = {}
    for file in STORE.iterdir():
        try:
            sizes[file] = file.stat()
        except OSError:  # another process has removed it
            pass
    total = sum(x.st_size for x in sizes.values())
    for file in sorted(sizes, key=lambda f: sizes[f].st_mtime_ns):
        if total <= STORE_BYTES:
            break
        try:
            file.unlink()
            total -= sizes[file].st_size
        except OSError:
            pass


def _wake() -> None:
    """Load the packages that the first change needs, which takes many seconds."""
    librosa.onset, librosa.feature.melspectrogram  # noqa: B018 (loaded when they are first named)


def _prepare(folder: str, rate: int, recording: dict) -> None:
    """Prepare a recording as the kit did it, unless that is done already."""
    target = material_file(folder, recording["name"])
    if target.exists():
        return
    slow = Path(folder) / f"{recording['name']}.slow.npy"
    name = _stored_name(rate, recording)
    stored = [(STORE / f"{name}.slow.npy", slow), (STORE / f"{name}.material", target)]
    try:
        for source, place in stored:
            os.utime(source)  # it was used now
            _give(source, place)
        return
    except OSError:  # it is not in the store
        pass
    with readable(recording["path"]) as sound:
        material = listen.load(recording["name"], sound, recording["start"], rate, recording["timing"])
    if recording["structure"] and not recording["tempo"]:  # its tempo was too unsure to be used
        material.tempo, material.beats, material.is_loop = None, None, False
    # Two processes can do this at the same time, so no half file may be seen.
    part = target.with_name(f"{target.name}.{os.getpid()}")
    for place, save in ((slow, lambda f: np.save(f, slow_copy(material.mono, rate))),
                        (target, lambda f: pickle.dump(material, f, protocol=pickle.HIGHEST_PROTOCOL))):
        with part.open("wb") as file:
            save(file)
        try:
            os.replace(part, place)
        except PermissionError:  # the other process was first, and the file is being read
            part.unlink(missing_ok=True)
    try:
        STORE.mkdir(parents=True, exist_ok=True)
        for place, source in stored:
            _give(source, place)
        _tidy()
    except OSError:  # a full or protected disk must not stop the work
        pass


def _work(job: _MakeJob, recordings: list[dict]) -> _Made:
    for recording in recordings:
        try:
            _prepare(job.folder, job.rate, recording)
        except Exception as err:
            return _Made(None, {}, f"the recording {recording['name']} cannot be used ({err})")
    # Only this process makes sounds, so both channels can be calculated at once. The result is the same.
    with fft.set_workers(2):
        return _make(job)


class Workers:
    """One process that makes sounds, and one that prepares recordings. They start when a kit is opened."""

    def __init__(self, inside: bool = False) -> None:
        self.inside = inside
        """Do everything in this process, for tests."""
        self._pools: dict[str, ProcessPoolExecutor] = {}
        self._lock = threading.Lock()

    def _submit(self, name: str, work: Callable, *values):
        with self._lock, _one_thread():
            if name not in self._pools:
                self._pools[name] = ProcessPoolExecutor(1, initializer=_start_worker)
            return self._pools[name].submit(work, *values)

    def run(self, work: Callable, *values):
        """The result of ``work`` from the process that makes sounds, or None if it stopped twice."""
        if self.inside:
            return work(*values)
        for _ in range(2):
            try:
                return self._submit("make", work, *values).result()
            except BrokenProcessPool:
                with self._lock:
                    self._pools.pop("make", None)
        return None

    def make(self, job: _MakeJob, recordings: list[dict]) -> _Made:
        return self.run(_work, job, recordings) or _Made(None, {}, "the process that worked on it stopped")

    def wake(self) -> None:
        """Start the process that makes sounds, so that it is ready when a person asks for the first change."""
        if not self.inside:
            self._submit("make", _wake)

    def prepare(self, folder: str, rate: int, recordings: list[dict], now: bool = False) -> None:
        """Prepare recordings in the background, or ``now`` before all others. A failure is reported when a sound needs the recording."""
        if not self.inside:
            for recording in recordings:
                self._submit("make" if now else "prepare", _prepare, folder, rate, recording)

    def close(self) -> None:
        with self._lock:
            for pool in self._pools.values():
                pool.shutdown(wait=True, cancel_futures=True)
            self._pools.clear()


# ── An opened kit ───────────────────────────────────────────────


def _marked(name: str) -> str:
    """The name of a track with a mark for the changed version, behind its number."""
    found = re.match(r"(\S+ \d+[a-h]?)(?: changed(?: (\d+))?)?(?= |$)", name)
    if not found:
        return f"changed {name}"[:48]
    again = "changed" in found[0]
    mark = f" changed {int(found[2] or 1) + 1}" if again else " changed"
    return f"{found[1]}{mark}{name[found.end():]}"[:48]


class Workbench:
    """The sounds of one kit, with a changed version for those that were changed."""

    def __init__(self, listing: str | Path, work: str | Path, workers: Workers) -> None:
        self.listing, self.folder, self.workers = Path(listing), Path(work), workers
        try:
            self.old = json.loads(self.listing.read_text(encoding="utf-8"))
            self.entries = {entry["number"]: entry for entry in self.old["sounds"]}
            self.recordings = {r["name"]: r for r in self.old["recordings"]}
            self.tempo, self.rate = self.old["tempo"], self.old["rate"]
            names = Recipe.__dataclass_fields__
            self.recipes = {n: Recipe(**{k: v for k, v in e.items() if k in names}) for n, e in self.entries.items()}
        except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError) as err:
            raise ValueError(f"{self.listing} is not the list of a song kit.") from err
        except OSError as err:
            raise ValueError(f"{self.listing} cannot be opened: {err.strerror}.") from err
        self.folder.mkdir(parents=True, exist_ok=True)
        self.bar = 16 * step_samples(self.tempo, self.rate)
        used = {n for r in self.recipes.values() for n in r.sources}
        self.missing = sorted(n for n in used if not Path(self.recordings[n]["path"]).is_file())
        self.project = self.listing.with_name(self.old.get("project", ""))
        try:
            self._stored = stored_tracks(self.project)
        except ValueError:
            self._stored = {}
        self._bases = dict(self.recipes)
        self._originals: dict[int, list[Path]] = {}
        self._extras: dict[tuple[int, str], list[Path]] = {}
        self._versions: dict[int, tuple[Recipe, _Made]] = {}
        self._count = 0
        self._lock = threading.RLock()
        workers.wake()
        workers.prepare(str(self.folder), self.rate, [self.recordings[n] for n in sorted(used - set(self.missing))])

    def extras(self, number: int) -> dict[str, str]:
        """The calm and the intense version of a sound, with the names of their tracks."""
        return {name: v["track"] for name, v in self.entries[number].get("versions", {}).items()}

    def names(self, number: int) -> list[str]:
        """The names of the normal tracks of a sound. There are none if only its versions were written."""
        extras = self.extras(number).values()
        return [t for t in self.entries[number]["tracks"] if t not in extras]

    def _render(self, recipe: Recipe, test: bool = False) -> _Made:
        for name in recipe.sources:
            if name in self.missing:
                raise ValueError(f"The recording {name} is needed for this, but it is no longer at "
                                 f"{self.recordings[name]['path']}.")
        self._count += 1
        job = _MakeJob(self._count, recipe, str(self.folder), self.tempo, self.rate, test)
        return self.workers.make(job, [self.recordings[n] for n in recipe.sources])

    def original(self, number: int) -> list[Path]:
        """The sound files of a sound as it is in the kit, one for each track."""
        with self._lock:
            if number not in self._originals:
                self._originals[number] = self._from_project(number, "original", self.names(number)) or self._again(number)
            return self._originals[number]

    def files(self, number: int, version: str) -> list[Path]:
        """The sound files of the ``original``, ``changed``, ``calm`` or ``intense`` version."""
        with self._lock:
            if version == "original":
                return self.original(number)
            if version == "changed":
                return [Path(f) for f in self._versions[number][1].files.values()]
            if (number, version) not in self._extras:
                found = self._from_project(number, version, [self.extras(number)[version]])
                self._extras |= {(number, version): found} if found else self._extras_again(number)
            return self._extras[number, version]

    def _extras_again(self, number: int) -> dict[tuple[int, str], list[Path]]:
        """The calm and the intense version, made from the normal sound as the kit did it."""
        recipe, (file,) = self.recipes[number], self.original(number)
        structure = [n for n, r in self.recordings.items() if r["structure"]]
        self._count += 1
        found = self.workers.run(_make_versions, _VersionJob(
            self._count, recipe, str(file), self.bar, versions.ordered(recipe, structure), values=recipe.values["versions"]))
        if not isinstance(found, dict):
            raise ValueError(f"The versions of this sound could not be made again: {found or 'the process stopped'}.")
        return {(number, name): [Path(made.file)] for name, (made, _) in found.items()}

    def _from_project(self, number: int, version: str, names: list[str]) -> list[Path]:
        out = []
        for i, name in enumerate(names):
            try:
                data = stored_sound(self.project, self._stored[name])
            except (KeyError, ValueError):
                return []
            if len(data) != self.recipes[number].bars * self.bar:
                return []
            path = self.folder / f"{version}{number}_{i}.wav"
            sf.write(path, data, self.rate, subtype="FLOAT")
            out.append(path)
        return out

    def _again(self, number: int) -> list[Path]:
        made = self._render(self.recipes[number])
        if not made.files:
            raise ValueError(f"This sound could not be made again: {made.problem}.")
        return [Path(f) for f in made.files.values()]

    def controls(self, number: int) -> dict[str, tuple[float, float]]:
        return controls(self._bases[number])

    def warm(self, number: int) -> None:
        """Prepare the recordings of a sound before the others, because it will probably be changed."""
        used = [self.recordings[n] for n in self.recipes[number].sources if n not in self.missing]
        self.workers.prepare(str(self.folder), self.rate, used, now=True)

    def change(self, number: int, values: dict[str, float], new: bool = False, fresh: bool = False) -> tuple[list[Path], float]:
        """Make the changed version of a sound. Returns its files, and the seconds that this took.

        ``new`` draws another sound like it first, and ``fresh`` starts from the original
        again. If this fails, the version before stays.
        """
        with self._lock:
            began = time.perf_counter()
            base, made = self.recipes[number] if fresh else self._bases[number], None
            for turn in range(TRIES):
                if new:
                    base = another(self.recipes[number], self.old["recordings"], self.old.get("settings", {}),
                                   self.tempo, int(np.random.default_rng().integers(2**31)))
                recipe = changed(base, values)
                if made and not new:  # the same wish once more, but with half as many hits left out, and simpler
                    if values.get("density", 0) >= 0 and "halfway" not in made.problem or turn > 1:
                        break
                    recipe = changed(base, {**values, "density": values.get("density", 0) / 2})
                    if "halfway" in made.problem:
                        recipe.values.pop("halfway", None)
                made = self._render(recipe, test=new)
                if made.files:
                    break
            if not made.files:
                raise ValueError(f"This gives no usable sound: {made.problem}. The version before stays."
                                 + (" Try it once more." if new else ""))
            self._bases[number], self._versions[number] = base, (recipe, made)
            return [Path(f) for f in made.files.values()], round(time.perf_counter() - began, 2)

    def write(self, chosen: list[tuple[int, str]], stems: bool = False) -> Kit:
        """Write sounds into a new project beside the list. Each is given with its number and its version (:meth:`files`)."""
        with self._lock:
            chosen = set(chosen)
            if not chosen:
                raise ValueError("Mark at least one sound first.")
            out, stem = self.listing.parent, _free(self.listing.parent, f"{re.sub('_picked(_[0-9]+)?$', '', self.listing.stem)}_picked")
            exact = exact_tempo(self.tempo, self.rate)
            tracks, sounds, wavs = [], [], []

            def add(entry: dict, files: dict[str, Path]) -> None:
                sounds.append({**entry, "number": len(sounds) + 1, "tracks": list(files)})
                tracks.extend(Track(name, file, muted=True) for name, file in files.items())
                wavs.extend((name, file, entry["sources"]) for name, file in files.items())

            for number, entry in self.entries.items():
                files = {}
                if (number, "original") in chosen:
                    files |= zip(self.names(number), self.original(number), strict=True)
                extras = {v: t for v, t in self.extras(number).items() if (number, v) in chosen}
                files |= {track: self.files(number, version)[0] for version, track in extras.items()}
                if files:
                    kept = {v: entry["versions"][v] for v in extras}
                    add({**{k: v for k, v in entry.items() if k != "versions"}, **({"versions": kept} if kept else {})},
                        {t: files[t] for t in entry["tracks"] if t in files})
                if (number, "changed") in chosen:
                    recipe, made = self._versions[number]
                    m = made.measured
                    add({**{k: v for k, v in entry.items() if k != "versions"}, "seconds": made.seconds, "pulse": m.pulse,
                         "low_share": m.low, "filled": m.full, "halfway": list(made.halfway.values()),
                         "peaks": list(m.peaks.values()), **recipe.as_dict()},
                        dict(zip(map(_marked, self.names(number)), self.files(number, "changed"), strict=True)))
            used = [r for r in self.old["recordings"] if any(r["name"] in s["sources"] for s in sounds)]
            credit = {r["name"]: r.get("credit", {}).get("comment") or " by ".join(
                x for x in (r.get("credit", {}).get("title") or r["name"], r.get("credit", {}).get("artist")) if x) for r in used}
            tags = {"title": f"{stem} ({exact:.4f} BPM)", "comment": "Made from: " + "; ".join(credit.values())}
            project = write_project(out / f"{stem}{EXTENSION}", tracks, exact, self.rate, tags)
            folder = out / f"{stem}_stems" if stems else None
            for name, file, sources in wavs if stems else []:
                audio = Audio.read(file)
                audio.bit_depth = 32  # the same samples as in the project
                audio.metadata = {"title": name, "comment": "Made from: " + "; ".join(dict.fromkeys(credit[n] for n in sources))}
                audio.write(folder / f"{name.replace('/', '-')}.wav")
            summary = {
                **{k: self.old[k] for k in ("kind", "seed", "tempo", "tempo_origin", "rate", "settings") if k in self.old},
                "made_from": self.listing.name, "recordings": [
                    {**r, "used": sum(r["name"] in s["sources"] for s in sounds)} for r in used],
                "structure": [r["name"] for r in used if r["structure"]], "remarks": [], "skipped": {}, "dropped": [],
                "tempo_exact": exact, "project": project.name, "tracks": len(tracks),
                "megabytes": round(project.stat().st_size / 1e6, 1), "sounds": sounds}
            listing = out / f"{stem}.json"
            listing.write_text(json.dumps(summary, indent=1), encoding="utf-8")
            return Kit(project, listing, folder, summary)

    def close(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)
