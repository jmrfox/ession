"""The loop lab: turn one recording into loops to layer in Audacity.

Give it a sound file; it finds the hits, sorts them into low, middle
and high, guesses the tempo, and builds several variations of loops in
two styles (breakbeat and hard industrial techno). Each variation is
written as three aligned layers (low end, percussion, texture) and a
rough mix, plus a web page to audition them. See
:func:`ession.looplab.cli.main` for the command line.
"""

from ession.looplab.analysis import Hit, SourceAnalysis, analyze
from ession.looplab.output import write_loops
from ession.looplab.render import (
    LAYERS,
    STYLES,
    LoopSettings,
    LoopVariation,
    exact_tempo,
    loop_length,
    make_loops,
    step_samples,
    style_tempo,
)

__all__ = [
    "LAYERS",
    "STYLES",
    "Hit",
    "LoopSettings",
    "LoopVariation",
    "SourceAnalysis",
    "analyze",
    "exact_tempo",
    "loop_length",
    "make_loops",
    "step_samples",
    "style_tempo",
    "write_loops",
]
