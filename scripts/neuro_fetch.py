"""Download the small excerpts of neural data that scripts/neuro_loops.py uses.

Run it with ``uv run --extra neuro scripts/neuro_fetch.py``. An excerpt that
is already stored is not downloaded again.
"""

import argparse

from ession.neuro.remote import Budget
from ession.neuro.snippets import CACHE, FILES, LEDGER, fetch_hippocampus, fetch_motor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("which", nargs="?", choices=("motor", "hippocampus", "all"), default="all")
    which = parser.parse_args().which
    budget = Budget(LEDGER)
    paths = {name: CACHE / file for name, file in FILES.items()}
    if which != "hippocampus" and not paths["reach"].exists():
        fetch_motor(budget).save(paths["reach"])
    if which != "motor" and not (paths["lap"].exists() and paths["theta"].exists()):
        laps, cycles = fetch_hippocampus(budget)
        laps.save(paths["lap"])
        cycles.save(paths["theta"])
    print(f"{budget.total / 1e6:.1f} MB received in total, over all runs. Limit: "
          f"{budget.limit / 1e6:.0f} MB.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
