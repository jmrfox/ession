"""Tests of the store of machine code that several processes share."""

import re
import shutil

import pytest

from ession import compiled
from ession.kit.build import Crew


@pytest.fixture
def copy(tmp_path, monkeypatch):
    """A copy of the prepared store, in a folder of its own."""
    originals = compiled.folders()
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))
    for source, target in zip(originals, compiled.folders(), strict=True):
        target.mkdir()
        for file in compiled._files([source]):
            shutil.copy2(file, target)
    return compiled.folders()


def _spoil(places):
    """Let the caller of peak_pick ask for a name with another number, as if another process had stored it."""
    files = [f for f in compiled._files(places) if f.match("guf-*peak_pick*.nbc")]
    assert files
    for file in files:
        data, count = re.subn(rb"(peak_pickB\d+v)(\d+)", lambda m: m[1] + b"9" * len(m[2]), file.read_bytes())
        assert count
        file.write_bytes(data)


def test_a_sound_store_passes_and_is_not_tested_twice(copy, monkeypatch):
    compiled.prepare()
    monkeypatch.setattr(compiled, "_trial", lambda: pytest.fail("tested again"))
    compiled.prepare()
    compiled._files(copy)[0].touch()
    with pytest.raises(pytest.fail.Exception):  # another process changed a file
        compiled.prepare()


def test_a_spoiled_store_is_found(copy):
    _spoil(copy)
    assert compiled._trial()


def test_a_spoiled_store_is_emptied_and_filled_again(copy, monkeypatch):
    def trial():
        if any(f.name == "bad.nbi" for f in compiled._files(copy)):
            return "it stopped"
        (copy[0] / "good.nbi").touch()
        return ""

    (copy[0] / "bad.nbi").touch()
    monkeypatch.setattr(compiled, "_trial", trial)
    assert compiled.repair()
    assert [f.name for f in compiled._files(copy)] == ["good.nbi"]
    assert not compiled.repair()


def test_a_store_that_cannot_be_repaired_ends_with_advice(copy, monkeypatch):
    turns = []
    monkeypatch.setattr(compiled, "_trial", lambda: turns.append(1) or "it stopped")
    with pytest.raises(ValueError, match="uv sync --reinstall-package"):
        compiled.repair()
    assert len(turns) == 2


def _store_something(folder):
    import importlib.util
    from pathlib import Path

    source = Path(folder) / "small.py"
    source.write_text("import numba\n\n@numba.njit(cache=True)\ndef twice(x):\n    return 2 * x\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("small", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.twice(2), len(list(Path(folder).rglob("*.nb?")))


def test_workers_do_not_write_into_the_store(tmp_path, monkeypatch):
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    with Crew(2) as crew:
        assert dict(crew.run(_store_something, [str(tmp_path)], str)) == {0: (4, 0)}
