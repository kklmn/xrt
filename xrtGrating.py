#!/usr/bin/env python
"""Launch the grating efficiency calculator from this checkout."""

import sys
from pathlib import Path


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from xrt.gui.xrtGrating import main

    sys.exit(main())
