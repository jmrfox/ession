"""Open the loop lab as a page in your browser.

    uv run scripts/loop_lab_gui.py

Press Ctrl+C in the terminal to stop it. The work is done by
ession.looplab; this file only starts it.
"""

import sys

from ession.looplab.gui import main

if __name__ == "__main__":
    sys.exit(main())
