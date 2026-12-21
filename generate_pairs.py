#!/usr/bin/env python3
"""Entry point: convert tiered folders into pairwise preference CSVs."""

import sys

from nitpick_chan.dataset import main

if __name__ == "__main__":
    sys.exit(main())
