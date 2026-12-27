"""Run every Python example in ``docs/`` and the README and report failures.

Run it from the project folder with:

    uv run scripts/check_doc_examples.py

Add ``--show`` to print what the examples print. Each example runs as a
separate program in a temporary folder that holds a copy of
``audio/example_1.wav``, so nothing is written into the project. The
script also checks that every sound file an example writes can be read
back, is not silent and is not too low to hear, and that every
link between the pages leads to an existing file and heading.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ession import Audio

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CODE = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)
LINK = re.compile(r"\]\(([^)\s]+)\)")


def audible_share(audio: Audio) -> float:
    """The part of the sound's power above 20 Hz, the lowest pitch people hear."""
    faded = audio.data * np.hanning(len(audio))[:, None]
    power = (np.abs(np.fft.rfft(faded, axis=0)) ** 2).sum(axis=1)
    freqs = np.fft.rfftfreq(len(audio), 1 / audio.sample_rate)
    return float(power[freqs > 20].sum() / power.sum())


def run_example(name: str, code: str) -> tuple[str, list[str], str]:
    """Run one example. Returns its name, its problems and its output."""
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        (work / "audio").mkdir()
        shutil.copy(ROOT / "audio" / "example_1.wav", work / "audio")
        script = work / "example.py"
        script.write_text(code, encoding="utf-8")
        done = subprocess.run(
            [sys.executable, "-X", "utf8", str(script)],
            cwd=work, capture_output=True, text=True, encoding="utf-8",
        )
        problems = []
        if done.returncode != 0:
            problems.append(done.stderr.strip())
        elif done.stderr.strip():
            problems.append("printed a warning: " + done.stderr.strip())
        for path in sorted((work / "audio").rglob("*.wav")):
            if path.name == "example_1.wav":
                continue
            audio = Audio.read(path)
            peak = float(np.max(np.abs(audio.data))) if len(audio) else 0.0
            if peak < 0.05:
                problems.append(f"{path.name} is silent or nearly silent")
            elif audible_share(audio) < 0.1:
                problems.append(f"{path.name} is almost all below 20 Hz, too low to hear")
            done.stdout += f"[{path.name}: {audio}, peak {peak:.2f}]\n"
        return name, problems, done.stdout


def anchors(page: Path) -> set[str]:
    """The link names GitHub gives to the headings of a page."""
    text = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"),
                  flags=re.DOTALL | re.MULTILINE)
    names = set()
    for heading in re.findall(r"^#+ (.+)$", text, re.MULTILINE):
        name = re.sub(r"[^\w\- ]", "", heading.lower())
        names.add(name.replace(" ", "-"))
    return names


def check_links(page: Path) -> list[str]:
    problems = []
    for link in LINK.findall(page.read_text(encoding="utf-8")):
        if link.startswith(("http://", "https://")):
            continue
        file, _, anchor = link.partition("#")
        target = (page.parent / file).resolve() if file else page
        if not target.exists():
            problems.append(f"broken link: {link}")
        elif anchor and anchor not in anchors(target):
            problems.append(f"no such heading: {link}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the examples in docs/ and the README.")
    parser.add_argument("--show", action="store_true",
                        help="print the output of every example")
    args = parser.parse_args()

    pages = [ROOT / "README.md", *sorted(DOCS.glob("*.md"))]
    examples = [
        (f"{page.relative_to(ROOT).as_posix()} example {i}", code)
        for page in pages
        for i, code in enumerate(CODE.findall(page.read_text(encoding="utf-8")), 1)
    ]
    failed = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, problems, output in pool.map(lambda e: run_example(*e), examples):
            print(("FAILED  " if problems else "ok      ") + name)
            if args.show and output:
                print(output)
            for problem in problems:
                print(problem)
            failed += bool(problems)
    for page in pages:
        for problem in check_links(page):
            print(f"FAILED  {page.relative_to(ROOT).as_posix()}: {problem}")
            failed += 1
    print(f"{len(examples)} examples run on {len(pages)} pages, {failed} problems")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
