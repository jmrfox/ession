"""Turn one sound file into loops to layer in Audacity.

    uv run scripts/loop_lab.py my_sample.wav

Run with --help to see every setting. The work is done by
ession.looplab; this file only starts it.
"""

import sys

from ession.looplab.cli import main

if __name__ == "__main__":
    sys.exit(main())
