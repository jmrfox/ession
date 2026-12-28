"""Song kits: from a folder of recordings to one Audacity project.

    from ession.kit import KitSettings, make_kit
    make_kit(["my_sounds"], "audio/kits", KitSettings(seed=1))

The project holds many different sounds at one tempo, made only from the
recordings: drum loops, percussion, bass lines, imprints, textures, single
hits and transitions. See page 21 of the guide.
"""

from ession.kit.build import LAYOUTS, Kit, KitSettings, listen_to, make_again, make_kit
from ession.kit.listen import KINDS, Heard
from ession.kit.recipes import GROUPS, SOUNDS, Recipe

__all__ = [
    "GROUPS", "KINDS", "LAYOUTS", "SOUNDS", "Heard", "Kit", "KitSettings", "Recipe", "listen_to",
    "make_again", "make_kit",
]
