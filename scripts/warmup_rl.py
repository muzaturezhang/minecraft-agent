#!/usr/bin/env python3
"""Optional training-only supervised interface warm start before RLOO."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rl.core import load_config
from rl.warmup import warmup

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--updates', type=int, default=160)
    parser.add_argument('--accumulation', type=int, default=4)
    args = parser.parse_args()
    warmup(load_config(args.config), args.updates, args.accumulation)
