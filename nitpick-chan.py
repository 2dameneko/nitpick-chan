#!/usr/bin/env python3
"""Entry point: score images with nitpick-chan."""

import sys

from nitpick_chan.scorer import main

if __name__ == "__main__":
    sys.exit(main())
