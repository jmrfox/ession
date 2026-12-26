"""Shared test settings.

matplotlib is switched to its "Agg" backend, which draws plots into
memory instead of opening windows, so the plotting test can run
without a screen.
"""

import matplotlib

matplotlib.use("Agg")

SR = 8000
"""A low sample rate (samples per second) that keeps the tests fast."""
