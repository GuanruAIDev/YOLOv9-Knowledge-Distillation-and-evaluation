#!/usr/bin/env python
"""Compare teacher / baseline / KD student (mAP, params, GFLOPs, latency).

usage: python scripts/eval.py --config configs/yolov9c_to_s.yaml

Picks the newest runs/train/<name>[_N] and <name>_baseline[_N] by default.
Pass --teacher/--baseline/--kd to override, or "none" to skip one.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kd.config import ConfigError, load_run_config  # noqa: E402


def newest_run(out_dir: Path, name: str):
    pattern = re.compile(re.escape(name) + r"(_\d+)?")
    found = [d / "weights" / "best.pt" for d in out_dir.glob(name + "*") if pattern.fullmatch(d.name)]
    found = [f for f in found if f.is_file()]
    return max(found, key=lambda f: f.stat().st_mtime) if found else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--teacher", default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--kd", default=None)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-batches", type=int, default=None, help="only eval the first N batches")
    parser.add_argument("--out", default=None, help="default: runs/eval/<name>")
    args, overrides = parser.parse_known_args(argv)
    try:
        run = load_run_config(args.config, overrides)
    except ConfigError as e:
        sys.exit(f"config error: {e}")

    import torch

    from kd import _vendor, evaluate
    from kd.teacher import DEFAULT_TEACHER
    from kd.trainer import init_device, load_data

    device = init_device(run.train.device, 1).device
    data = load_data(run.data)
    out_dir = Path(run.out_dir)

    def pick(given, default):
        if given is not None:
            return None if given.lower() == "none" else given
        return default

    teacher_default = _vendor.resolve_weight(run.teacher.weight, DEFAULT_TEACHER) if run.teacher.weight else None
    entries = [("teacher", pick(args.teacher, teacher_default)),
               ("baseline student", pick(args.baseline, newest_run(out_dir, f"{run.name}_baseline"))),
               ("KD student", pick(args.kd, newest_run(out_dir, run.name)))]
    rows = []
    for label, ckpt in entries:
        if ckpt is None:
            print(f"-> {label}: no checkpoint found, skipped")
            continue
        print(f"-> {label}: {ckpt}", flush=True)
        rows.append(evaluate.evaluate_one(label, ckpt, data, run.train.img_size[1], args.batch, device,
                                          args.max_batches, workers=run.train.workers))

    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    out = Path(args.out) if args.out else out_dir.parent / "eval" / run.name
    md = evaluate.save(rows, out, name)
    print("\n" + md + f"\n\nsaved to {out}/results.md")


if __name__ == "__main__":
    main()
