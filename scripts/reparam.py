#!/usr/bin/env python
"""Remove the PGI auxiliary branch from a YOLOv9 dual-head checkpoint (deploy form).

usage: python scripts/reparam.py --weights runs/train/<name>/weights/best.pt [--out path.pt]

Same result as upstream tools/reparameterization.ipynb (yolov9-s.pt -> yolov9-s-converted.pt,
i.e. the gelan-* architecture), for any dual-head model. The output loads with upstream
detect.py / val.py / export.py. Default output: <weights stem>-converted.pt next to the input.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kd  # noqa: E402,F401


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    import torch

    from kd.heads import DUAL
    from kd.reparam import convert_checkpoint
    from kd.teacher import checkpoint_model, load_checkpoint

    src = Path(args.weights)
    ckpt = load_checkpoint(src)
    model = checkpoint_model(ckpt)
    if not isinstance(model.model[-1], DUAL):
        sys.exit(f"{src} has a {type(model.model[-1]).__name__} head: no auxiliary branch, nothing to do")
    out, diff = convert_checkpoint(ckpt)
    dest = Path(args.out) if args.out else src.with_name(src.stem + "-converted.pt")
    before = sum(p.numel() for p in model.parameters()) / 1e6
    after = sum(p.numel() for p in out["model"].parameters()) / 1e6
    print(f"{type(model.model[-1]).__name__} -> {type(out['model'].model[-1]).__name__}: "
          f"{len(model.model)} -> {len(out['model'].model)} layers, {before:.2f}M -> {after:.2f}M params")
    print(f"main-branch output check: max abs diff {diff:.2e}")
    if diff > 1e-3:
        sys.exit("converted model output differs from the original main branch, not saving")
    torch.save(out, dest)
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
