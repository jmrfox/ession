"""Shared test settings.

matplotlib is switched to its "Agg" backend, which draws plots into
memory instead of opening windows, so the plotting test can run
without a screen.

Several test runs may start at the same moment. The first one fills the store
of machine code while the others wait, and after that no test run writes into
it (see :mod:`ession.compiled`).
"""

import sys

import matplotlib

from ession import compiled

matplotlib.use("Agg")
compiled.prepare(lambda: print("Preparing librosa's machine code, once (about a minute)", file=sys.stderr, flush=True))
compiled.only_read()

SR = 8000
"""A low sample rate (samples per second) that keeps the tests fast."""
