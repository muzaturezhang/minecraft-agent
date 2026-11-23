#!/usr/bin/env python3
"""Start fresh on-policy episode RLOO on the designated remote GPU server."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rl.core import load_config
from rl.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/rl_rloo.json')
    parser.add_argument('--resume', help='Own checkpoint directory including training_state.pt')
    parser.add_argument('--updates', type=int, help='Override for a short remote smoke run')
    parser.add_argument('--train-scenes', type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.updates is not None:
        cfg['updates'] = args.updates
    if args.train_scenes is not None:
        cfg['train_scene_limit'] = args.train_scenes
    if cfg['updates'] < 1 or cfg['train_scene_limit'] < 0:
        parser.error('updates must be positive and train-scenes nonnegative')
    train(cfg, args.resume, args.config)


if __name__ == '__main__':
    main()
