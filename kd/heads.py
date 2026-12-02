"""YOLOv9 detection heads, seen from the KD side.

YOLOv9 heads are anchor-free with a DFL box branch. Per level the raw output is
[B, 4 * reg_max + nc, H, W]: 4 sides x reg_max distribution bins, then class logits.

Head kinds:
  single  Detect / DDetect               (gelan-*, yolov9-*-converted)  -> train.py, val.py
  dual    DualDetect / DualDDetect       (yolov9-* with PGI aux branch) -> train_dual.py, val_dual.py
  triple  TripleDetect / TripleDDetect   (train_triple.py; teacher only here)

The inputs of a multi-branch head are [aux..., main] and its training output is
[d_aux, ..., d_main], so the main branch is always the last one. The main branch
is what is kept after reparameterization (tools/reparameterization.ipynb), so
KD always targets it.
"""
from typing import List, Sequence

from torch import nn

from kd import _vendor  # noqa: F401  (sys.path)
from models.yolo import DDetect, Detect, DualDDetect, DualDetect, TripleDDetect, TripleDetect

SINGLE = (Detect, DDetect)
DUAL = (DualDetect, DualDDetect)
TRIPLE = (TripleDetect, TripleDDetect)


def detect_layer(model) -> nn.Module:
    return model.model[-1]


def num_branches(det) -> int:
    if isinstance(det, SINGLE):
        return 1
    if isinstance(det, DUAL):
        return 2
    if isinstance(det, TRIPLE):
        return 3
    raise TypeError(f"unsupported detection head {type(det).__name__}; expected one of "
                    f"{[c.__name__ for c in SINGLE + DUAL + TRIPLE]}")


def main_sources(det) -> List[int]:
    """Layer indices feeding the main branch, P3..P5 order."""
    f = [det.f] if isinstance(det.f, int) else list(det.f)
    return f[-det.nl:]


def branches(pred) -> List[Sequence]:
    """Split a raw head output (training mode, or the second element of eval mode) into branches.

    single: [x3, x4, x5]         -> [[x3, x4, x5]]
    dual:   [[a3, a4, a5], [...]] -> [[a3, a4, a5], [m3, m4, m5]]
    """
    if isinstance(pred, tuple):          # eval mode: (decoded, raw)
        pred = pred[1]
    if len(pred) and isinstance(pred[0], (list, tuple)):
        return [list(b) for b in pred]
    return [list(pred)]


def main_branch(pred) -> List:
    return branches(pred)[-1]


def is_dual(model) -> bool:
    return isinstance(detect_layer(model), DUAL)
