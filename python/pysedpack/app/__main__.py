# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run pySedPack browser app via `python -m pysedpack.app`."""

import sys
from . import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
