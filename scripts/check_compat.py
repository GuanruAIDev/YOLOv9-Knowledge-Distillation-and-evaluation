#!/usr/bin/env python
"""Pre-flight check for a KD config: head/layer compatibility, loss scales, GPU memory.

usage: python scripts/check_compat.py --config configs/yolov9c_to_s.yaml [key=value ...]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kd.config import ConfigError, load_run_config  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--no-dry-run", action="store_true", help="skip the forward/backward pass")
    args, overrides = parser.parse_known_args(argv)
    try:
        run = load_run_config(args.config, overrides)
    except ConfigError as e:
        print(f"config error: {e}")
        return 1

    from kd.compat import run_checks

    try:
        rep = run_checks(run, dry=not args.no_dry_run)
    except ConfigError as e:
        print(f"error: {e}")
        return 1
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
