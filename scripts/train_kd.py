#!/usr/bin/env python
"""KD training entry point.

usage:
  python scripts/train_kd.py --config configs/yolov9c_to_s.yaml [key=value ...]
  torchrun --nproc_per_node 2 scripts/train_kd.py --config ... train.device=0,1
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kd.config import ConfigError, load_run_config  # noqa: E402


def main(argv=None, force_baseline=False):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    args, overrides = parser.parse_known_args(argv)
    if force_baseline:
        overrides = [*overrides, "kd.enable=false"]
    try:
        run = load_run_config(args.config, overrides)
    except ConfigError as e:
        sys.exit(f"config error: {e}")
    # configs without KD losses (e.g. teacher finetune) keep their name
    if force_baseline and not run.name.endswith("_baseline") and run.kd.losses:
        run.name = f"{run.name}_baseline"

    from kd.trainer import train

    try:
        return train(run)
    except ConfigError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
