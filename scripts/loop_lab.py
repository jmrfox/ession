"""Cut one sound file into pieces and make new loops from them.

    uv run scripts/loop_lab.py my_sample.wav

Run with --help to see every setting. The work is done by
ession.looplab; this file only starts it.
"""

import sys

from ession.looplab.cli import main

if __name__ == "__main__":
    sys.exit(main())
