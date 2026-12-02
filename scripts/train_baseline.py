#!/usr/bin/env python
"""Same as train_kd.py with kd.enable=false. Output goes to <name>_baseline.

usage: python scripts/train_baseline.py --config configs/yolov9c_to_s.yaml
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_kd import main  # noqa: E402

if __name__ == "__main__":
    main(force_baseline=True)
