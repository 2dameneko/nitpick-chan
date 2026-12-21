#!/usr/bin/env python3
"""Entry point: evaluate and calibrate nitpick-chan scorers."""

import sys

from nitpick_chan.evaluation import main

if __name__ == "__main__":
    sys.exit(main())
