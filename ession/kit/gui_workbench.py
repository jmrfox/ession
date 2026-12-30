"""The tab of the page on which a person plays, changes and writes out the sounds of a finished kit.

The sound is played by ``workbench.js`` with the Web Audio interface of the
browser, which starts sounds at exact times. This module gives it the
data. What a change does is in :mod:`ession.kit.workbench`.
"""

from __future__ import annotations

import itertools
import threading
from pathlib import Path
from urllib.parse import quote

import gradio as gr
import soundfile as sf

from ession.kit.gui import KITS
from ession.kit.recipes import GROUPS
from ession.kit.workbench import Workbench, Workers
from ession.looplab.session import typed_path

HTML = """
<div class="bar">
  <select data-part="recent" aria-label="Kits, the newest first"></select>
  <input data-part="path" type="text" placeholder="Or the path of a list (.json)" aria-label="Path of a list">
  <button type="button" data-part="open">Open the kit</button>
  <button type="button" data-part="stop" class="strong">■ Stop everything</button>
  <span data-part="clock" aria-hidden="true"></span>
</div>
<p data-part="status" role="status">Choose a kit and open it.</p>
<div class="main" data-part="main" hidden>
  <div class="grid" data-part="grid"></div>
  <div class="side">
    <div data-part="detail"><p>Select a sound to change it.</p></div>
    <div class="write">
      <strong data-part="count">No sound is marked.</strong>
      <label><input type="checkbox" data-part="stems"> Also as WAV files</label>
      <button type="button" data-part="write" class="strong">Write the marked sounds</button>
      <p data-part="written" role="status"></p>
    </div>
  </div>
</div>"""

CSS = """
.bar { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; }
.bar select, .bar input { min-width: 14rem; flex: 1; padding: .35rem; }
select, input[type=text], button { border: 1px solid var(--border-color-primary); border-radius: 6px;
  background: var(--button-secondary-background-fill); color: var(--button-secondary-text-color); padding: .35rem .7rem; }
button { cursor: pointer; }
button:hover { background: var(--button-secondary-background-fill-hover); }
button:disabled { opacity: .5; cursor: default; }
.strong { font-weight: 600; border-color: var(--color-accent); }
p { margin: .4rem 0; }
.main { display: grid; grid-template-columns: 1fr 320px; gap: 1rem; }
.main[hidden] { display: none; }
.grid { height: calc(100vh - 290px); min-height: 380px; overflow-y: auto; }
.grid h4 { margin: .5rem 0 .2rem; }
.cells { display: grid; grid-template-columns: repeat(auto-fill, minmax(225px, 1fr)); gap: .3rem; }
.cell { display: flex; border: 1px solid var(--border-color-primary); border-radius: 6px; overflow: hidden; }
.cell button { border: 0; border-radius: 0; margin: 0; height: auto; align-self: stretch; }
.cell .play { width: 2.2rem; padding: 0; flex: none; }
.cell .name { flex: 1; min-width: 0; text-align: left; padding: .2rem .4rem; font-size: .85rem; line-height: 1.25; }
.cell .name span, .cell .name small { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.cell small { color: var(--body-text-color-subdued); }
.cell .mark { width: 2rem; padding: 0; flex: none; }
.cell.selected { outline: 2px solid var(--color-accent); outline-offset: -1px; }
.cell.waiting .play { opacity: .5; }
.cell.playing .play { background: var(--color-accent); color: white; }
.side { font-size: .9rem; }
.side label { display: block; margin: .5rem 0; }
.side input[type=range] { width: 100%; }
.versions { display: grid; grid-template-columns: 1fr auto; gap: .3rem; margin: .5rem 0; }
.versions [aria-pressed=true] { background: var(--color-accent); color: white; }
.ends { display: flex; justify-content: space-between; color: var(--body-text-color-subdued); font-size: .8rem; }
.write { margin-top: 1rem; border-top: 1px solid var(--border-color-primary); padding-top: .7rem; overflow-wrap: anywhere; }
@media (max-width: 900px) { .main { grid-template-columns: 1fr; } .grid { height: 50vh; } }
"""

SCRIPT = Path(__file__).with_name("workbench.js").read_text(encoding="utf-8")


def recent(kits: Path = KITS) -> list[list[str]]:
    """The lists of the kits in the usual folder, as path and name, the newest first."""
    found = [p for p in kits.glob("*/*.json") if p.with_suffix(".aup3").exists()]
    return [[str(p), p.stem] for p in sorted(found, key=lambda p: -p.stat().st_mtime)[:30]]


def _address(path: Path) -> str:
    # The number makes the browser load a file again if it was made anew.
    return f"/gradio_api/file={quote(path.as_posix(), safe='/:')}?v={path.stat().st_mtime_ns}"


class Desk:
    """The kits that are open on the page, and the functions that the browser calls.

    Each function gets one dictionary. A problem comes back as a sentence under ``error``.
    """

    def __init__(self, work: Path, workers: Workers | None = None) -> None:
        self.work, self.workers = work, workers or Workers()
        self.open: dict[int, Workbench] = {}
        self._numbers, self._lock = itertools.count(1), threading.Lock()

    def answer(self, asked: dict) -> dict:
        try:
            return getattr(self, f"_{asked['what']}")(asked)
        except (ValueError, OSError, sf.LibsndfileError) as err:
            return {"error": str(err)}

    def _recent(self, asked: dict) -> dict:
        return {"kits": recent()}

    def _open(self, asked: dict) -> dict:
        with self._lock:
            number = next(self._numbers)
        bench = Workbench(typed_path(asked["path"]), self.work / f"kit{number}", self.workers)
        self.open[number] = bench
        labels = {r["name"]: r.get("label") or r["name"] for r in bench.old["recordings"]}
        return {
            "kit": number, "name": bench.listing.stem, "rate": bench.rate, "bar": bench.bar,
            "tempo": bench.tempo, "missing": bench.missing,
            "sounds": [
                {"number": n, "version": version, "group": GROUPS[r.group][0], "names": names, "bars": r.bars,
                 "from": " + ".join(dict.fromkeys(labels[s] for s in r.sources)),
                 "controls": bench.controls(n) if version == "original" else {}}
                for n, r in bench.recipes.items() for version, names in self._cards(bench, n)]}

    @staticmethod
    def _cards(bench: Workbench, number: int) -> list[tuple[str, list[str]]]:
        """The versions of a sound that are in the project, in the order of their tracks."""
        found = {"original": bench.names(number), **{v: [t] for v, t in bench.extras(number).items()}}
        return [(v, found[v]) for v in ("calm", "original", "intense") if found.get(v)]

    def _sound(self, asked: dict) -> dict:
        return {"files": [_address(p) for p in self.open[asked["kit"]].files(asked["number"], asked["version"])]}

    def _warm(self, asked: dict) -> dict:
        self.open[asked["kit"]].warm(asked["number"])
        return {}

    def _change(self, asked: dict) -> dict:
        bench = self.open[asked["kit"]]
        files, seconds = bench.change(asked["number"], asked["values"], asked.get("new", False), asked.get("fresh", False))
        return {"files": [_address(p) for p in files], "seconds": seconds, "controls": bench.controls(asked["number"])}

    def _write(self, asked: dict) -> dict:
        kit = self.open[asked["kit"]].write([(n, v) for n, v in asked["chosen"]], bool(asked["stems"]))
        return {"project": str(kit.project), "stems": str(kit.stems or ""), "tracks": kit.summary["tracks"]}

    def close(self) -> None:
        self.workers.close()


def workbench_tab(desk: Desk) -> None:
    """Draw the tab."""
    def answer(asked):
        return desk.answer(asked)

    gr.HTML("", html_template=HTML, css_template=CSS, js_on_load=SCRIPT, server_functions=[answer], elem_id="workbench")
