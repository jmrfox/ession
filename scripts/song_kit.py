"""Make one Audacity project full of new sounds from a folder of recordings.

    uv run scripts/song_kit.py my_sounds

Run with --help to see every setting. The work is done by ession.kit; this
file only starts it.
"""

import sys

from ession.kit.cli import main

if __name__ == "__main__":
    sys.exit(main())
