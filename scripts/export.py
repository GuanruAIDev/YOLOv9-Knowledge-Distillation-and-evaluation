#!/usr/bin/env python
"""ONNX export via yolov9/export.py, with a fuse sanity check first.

usage: python scripts/export.py --weights runs/train/<name>/weights/best.pt [extra export.py args]

PGI (dual-head) checkpoints are reparameterized first (auxiliary branch removed,
written next to the input as <name>-converted.pt), since only the main branch is
deployed. Extra args are passed through to export.py (default: --include onnx).
"""
import argparse
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kd import _vendor  # noqa: E402


def check_fuse(weights: Path, imgsz: int) -> float:
    import torch

    from kd.reparam import load_for_inference

    model = load_for_inference(weights, fuse=False)
    fused = deepcopy(model)
    with torch.no_grad():
        fused.fuse()
        x = torch.rand(1, 3, imgsz, imgsz)
        a, b = model(x)[0], fused(x)[0]
    return (a - b).abs().max().item()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--img-size", type=int, default=640)
    args, extra = parser.parse_known_args(argv)
    weights = Path(args.weights).resolve()
    if not weights.is_file():
        sys.exit(f"not found: {weights}")

    from kd.heads import DUAL
    from kd.teacher import checkpoint_model, load_checkpoint

    ckpt = load_checkpoint(weights)
    if isinstance(checkpoint_model(ckpt).model[-1], DUAL):
        import torch

        from kd.reparam import convert_checkpoint

        converted, diff = convert_checkpoint(ckpt)
        weights = weights.with_name(weights.stem + "-converted.pt")
        torch.save(converted, weights)
        print(f"PGI aux branch removed (main-branch max abs diff {diff:.2e}) -> {weights}")
    del ckpt

    diff = check_fuse(weights, args.img_size)
    print(f"fuse check: max abs diff {diff:.2e}")
    if diff > 1e-2:
        sys.exit("fused model output differs from unfused, aborting")

    cmd = [sys.executable, "export.py", "--weights", str(weights), "--imgsz", str(args.img_size),
           str(args.img_size), *(extra or ["--include", "onnx"])]
    print("running:", " ".join(cmd), f"(in {_vendor.YOLOV9_DIR})")
    subprocess.run(cmd, cwd=_vendor.YOLOV9_DIR, check=True)

    onnx_path = weights.with_suffix(".onnx")
    if onnx_path.is_file():
        import onnx

        onnx.checker.check_model(onnx.load(str(onnx_path)))
        print(f"onnx.checker OK: {onnx_path}")
    elif not extra:
        sys.exit(f"official export did not write {onnx_path}")


if __name__ == "__main__":
    main()
