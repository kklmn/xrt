#!/usr/bin/env python
"""Launch the reflectivity calculator from this checkout."""

import sys
from pathlib import Path


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from xrt.gui.xrtReflectivity import main

    sys.exit(main())
