"""Checks that everything the package promises to export can be imported.

This replaces the old ``scripts/test_imports.py``.
"""

import ession


def test_every_name_in_all_is_importable():
    for name in ession.__all__:
        assert hasattr(ession, name), name


def test_generators_are_exported_from_the_top_level():
    from ession import generators

    for name in generators.__all__:
        assert getattr(ession, name) is getattr(generators, name)
