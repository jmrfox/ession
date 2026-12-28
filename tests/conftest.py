"""Shared test settings.

matplotlib is switched to its "Agg" backend, which draws plots into
memory instead of opening windows, so the plotting test can run
without a screen.

Several test runs may start at the same moment. The first one fills the store
of machine code while the others wait, and after that no test run writes into
it (see :mod:`ession.compiled`).
"""

import os
import pickle
import sys

# Several test processes work side by side, so each one uses one processor core.
# This must be set before numpy is imported.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import matplotlib
import pytest
from filelock import FileLock

from ession import compiled

matplotlib.use("Agg")
compiled.prepare(lambda: print("Preparing librosa's machine code, once (about a minute)", file=sys.stderr, flush=True))
compiled.only_read()

SR = 8000
"""A low sample rate (samples per second) that keeps the tests fast."""


@pytest.fixture(scope="session")
def shared(tmp_path_factory):
    """Make something slow once, and share it between all test processes of a run.

    ``shared(name, make)`` calls ``make`` with an empty folder. The other
    processes wait for the result and get a copy of it. Files in the folder are
    common to all tests, so no test may change them.
    """
    own = tmp_path_factory.getbasetemp()
    # With several processes, each one has its own folder inside the folder of the run.
    run = own.parent if "PYTEST_XDIST_WORKER" in os.environ else own

    def get(name, make):
        folder = run / f"shared-{name}"
        result = run / f"shared-{name}.pickle"
        with FileLock(run / f"shared-{name}.lock"):
            if not result.exists():
                folder.mkdir()
                result.write_bytes(pickle.dumps(make(folder)))
        return pickle.loads(result.read_bytes())

    return get
