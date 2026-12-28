"""Keep librosa's stored machine code sound when several processes work at once.

librosa translates some of its functions into fast machine code with the
package numba, and numba stores the result in files for the next run. Two
processes that fill an empty store at the same moment can spoil it. Some
functions, such as ``librosa.util.peak_pick``, are stored in two files: the
function itself, and a small piece that calls it by a name. This name contains
a number that numba counts up in every process, so it differs between
processes that did not do exactly the same before. If the two files come from
different processes, the name does not exist, and every later call ends the
program without a message.

Therefore one process fills the store, alone (:func:`prepare`), and processes
that work side by side only read it (:func:`only_read`). If a store is spoiled
anyway, :func:`repair` finds this out and builds it again.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Callable
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from filelock import FileLock

NOTE = "ession-prepared.json"
"""A file in the store that says for which files the trial succeeded."""

LONGEST = 600
"""Seconds after which a trial counts as failed. The first one takes up to a minute."""


class StoreError(ValueError):
    """The machine code fails even after it was built again."""


def _writable(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tempfile.TemporaryFile(dir=folder).close()
        return True
    except OSError:
        return False


def folders() -> list[Path]:
    """The folders in which numba stores librosa's functions, chosen as numba chooses them."""
    package = Path(find_spec("librosa").origin).parent
    sources = sorted({file.parent for file in package.rglob("*.py")})
    own = os.environ.get("NUMBA_CACHE_DIR")
    if not own and _writable(package / "__pycache__"):
        return [source / "__pycache__" for source in sources]
    if not own:
        from numba.misc.appdirs import AppDirs

        own = AppDirs(appname="numba", appauthor=False).user_cache_dir
    return [Path(own) / f"{s.name}_{hashlib.sha1(str(s).encode()).hexdigest()}" for s in sources]


def _files(places: list[Path]) -> list[Path]:
    return sorted(file for place in places for end in ("*.nbi", "*.nbc") for file in place.glob(end))


def _state(places: list[Path]) -> dict:
    """What must be unchanged so that an earlier trial still counts."""
    stats = {str(file): file.stat() for file in _files(places)}
    return {
        "versions": [platform.python_version(), platform.processor(),
                     *(version(name) for name in ("numba", "llvmlite", "librosa", "numpy"))],
        "files": {name: [stat.st_size, stat.st_mtime_ns] for name, stat in stats.items()},
    }


def _proven(places: list[Path]) -> bool:
    """Whether the trial succeeded with exactly the files that are there now."""
    try:
        return json.loads((places[0] / NOTE).read_text(encoding="utf-8")) == _state(places)
    except (OSError, ValueError):
        return False


def _trial() -> str:
    """Call the functions in a process of their own, which may crash. Returns what went wrong, or ''."""
    try:
        done = subprocess.run([sys.executable, "-m", "ession.compiled"], capture_output=True, text=True,
                              errors="replace", timeout=LONGEST, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return f"it did not finish within {LONGEST} seconds"
    if done.returncode == 0:
        return ""
    said = done.stderr.strip().splitlines()
    return said[-1] if said else f"the process ended with the code {done.returncode}"


def _build(places: list[Path]) -> bool:
    """Test the store, and fill it again if the test fails. Only for the holder of the lock.

    A process that fills the store does not read its own files back. So the
    trial is repeated until it succeeds without changing a file.
    """
    spoiled = False
    for _ in range(6):
        before = _state(places)
        problem = _trial()
        if problem and spoiled:
            raise StoreError(
                f"The machine code of librosa does not work on this computer, even after it was built again: {problem}. "
                "Install the packages again with: uv sync --reinstall-package librosa --reinstall-package numba "
                "--reinstall-package llvmlite")
        if problem:
            spoiled = True
            _empty(places)
        elif _state(places) == before:
            fresh = places[0] / f"{NOTE}.{os.getpid()}"
            fresh.write_text(json.dumps(before), encoding="utf-8")
            fresh.replace(places[0] / NOTE)
            break
    return spoiled


def _empty(places: list[Path]) -> None:
    try:
        for file in _files(places):
            file.unlink(missing_ok=True)
    except OSError as err:
        raise StoreError(f"The stored machine code of librosa is damaged, and {err.filename} cannot be deleted. "
                         "Close every other program that uses ession, and try again.") from err


def _lock(places: list[Path]) -> FileLock:
    places[0].mkdir(parents=True, exist_ok=True)
    return FileLock(places[0] / "ession-prepared.lock")


def prepare(tell: Callable[[], None] = lambda: None) -> None:
    """Fill and test the store, unless that was done before. Other processes wait meanwhile.

    ``tell`` is called if there is work to do. The work takes about a
    minute after an installation, and a few seconds if only the test is missing.
    """
    places = folders()
    if _proven(places):
        return
    tell()
    with _lock(places):
        if not _proven(places):
            _build(places)


def repair() -> bool:
    """After a crash: test the store, and build it again if it is spoiled. Says whether it was."""
    places = folders()
    with _lock(places):
        return _build(places)


def only_read() -> None:
    """From now on, this process stores no machine code. It still uses what is stored."""
    from numba.core.caching import IndexDataCacheFile

    IndexDataCacheFile.save = lambda self, key, data: None


def use_all() -> None:
    """Call the compiled functions that ession needs, for each kind of number, and check the results.

    The kinds of numbers must give the same result. A damaged store ends the
    process here, or gives wrong numbers.
    """
    import librosa
    import numpy as np
    from librosa.core.pitch import _parabolic_interpolation

    whole = np.random.default_rng(1).integers(-1000, 1000, 4096)
    floats, integers = (np.float32, np.float64), (np.int32, np.int64)
    peaks = dict(pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=100, wait=3)
    windows = dict(n_frames=9, n_fft=512, hop_length=128)
    trials = {
        "peak_pick": (librosa.util.peak_pick, floats + integers, peaks),
        "localmax": (librosa.util.localmax, (*floats, *integers, np.int16), {}),
        "localmin": (librosa.util.localmin, (*floats, *integers, np.int16), {}),
        "zero_crossings": (librosa.zero_crossings, floats, {}),
        "parabolic": (_parabolic_interpolation, floats, {"axis": -1}),
        "phasor": (librosa.util.phasor, floats, {}),
        "abs2": (lambda x: librosa.util.abs2(x + 1j * x), floats, {}),
        "istft": (lambda x: librosa.istft(librosa.stft(x, n_fft=512), n_fft=512, length=len(x)), floats, {}),
        "window_sumsquare": (lambda x: librosa.filters.window_sumsquare(window="hann", dtype=x.dtype, **windows),
                             floats, {}),
        # Code for arrays without gaps in memory, as the search for hits has them, is separate from code for x[::9].
        "match_events": (lambda x: librosa.util.match_events(np.unique(x)[::9].copy(), np.unique(x)[::4].copy()),
                         (np.int64,), {}),
    }
    for name, (function, kinds, settings) in trials.items():
        results = [np.asarray(function(whole.astype(kind), **settings)) for kind in kinds]
        for kind, result in zip(kinds, results):
            limit = 1e-3 * max(1.0, float(np.abs(results[0]).max()))
            if result.shape != results[0].shape or not np.allclose(result, results[0], rtol=0, atol=limit):
                raise SystemExit(f"{name} gives wrong results for {kind.__name__}")


if __name__ == "__main__":
    use_all()
