"""The loop lab: turn one recording into new loops.

The **slicer** cuts a recording into pieces, puts them in a new order,
and changes them only if asked to. Everything that sounds comes from the
recording:

- :func:`prepare` finds the tempo of a recording,
- :func:`cut` cuts it into pieces,
- :func:`make_slices` orders the pieces and makes the loops,
- :func:`write_slices` writes them to files.

The **auto kit** (:func:`analyze`, :func:`make_loops`,
:func:`write_loops`) is an older, separate feature that is in
development. It gives the loops fixed drum roles and may add a
synthesized kick.
"""

from ession.looplab.analysis import Hit, SourceAnalysis, analyze
from ession.looplab.cutting import CutSettings, Material, Piece, PieceSet, cut, prepare
from ession.looplab.ordering import OrderSettings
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
from ession.looplab.slice_output import write_slices
from ession.looplab.slicer import (
    PRESETS,
    SliceSettings,
    SliceVariation,
    make_slices,
    preset_settings,
)
from ession.looplab.treatment import TreatSettings

__all__ = [
    "LAYERS",
    "PRESETS",
    "STYLES",
    "CutSettings",
    "Hit",
    "LoopSettings",
    "LoopVariation",
    "Material",
    "OrderSettings",
    "Piece",
    "PieceSet",
    "SliceSettings",
    "SliceVariation",
    "SourceAnalysis",
    "TreatSettings",
    "analyze",
    "cut",
    "exact_tempo",
    "loop_length",
    "make_loops",
    "make_slices",
    "prepare",
    "preset_settings",
    "step_samples",
    "style_tempo",
    "write_loops",
    "write_slices",
]
