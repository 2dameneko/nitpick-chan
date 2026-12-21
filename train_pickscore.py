#!/usr/bin/env python3
"""Entry point: fine-tune PickScore with AdamW or Muon."""

import sys

from nitpick_chan.training import main, parse_args

if __name__ == "__main__":
    sys.exit(main(parse_args()))
