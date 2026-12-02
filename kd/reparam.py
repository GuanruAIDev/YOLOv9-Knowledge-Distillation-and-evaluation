"""Remove the PGI auxiliary branch of a YOLOv9 dual-head model (deploy form).

Generic version of upstream tools/reparameterization.ipynb: instead of
per-model index tables, the single-head architecture is derived from the
model graph itself. Every layer the main head branch depends on is kept
(Silence pass-throughs dropped unless a later layer re-reads the image
through them, as in yolov9-e), the rest (the auxiliary branch) is removed,
and DualDDetect's main branch (cv4 / cv5 / dfl2) becomes DDetect's cv2 / cv3 / dfl.
For the release models this gives exactly gelan-{t,s,m,c,e}.yaml.

The result is checked numerically against the main branch of the original.
"""
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

from kd import _vendor  # noqa: F401  (sys.path)
from kd.heads import DUAL, detect_layer, main_sources
from models.yolo import Model

HEAD_RENAME = {"cv4.": "cv2.", "cv5.": "cv3.", "dfl2.": "dfl."}
SINGLE_HEAD = {"DualDDetect": "DDetect", "DualDetect": "Detect"}


def _sources(i: int, f) -> List[int]:
    """Absolute layer indices a layer reads from (-1 = the image)."""
    out = []
    for j in ([f] if isinstance(f, int) else f):
        out.append(i + j if j < 0 else j)
    return out


def _is_silence(m) -> bool:
    return type(m).__name__ == "Silence"


def main_layers(model, keep_silence: bool = False) -> List[int]:
    """Indices of the non-head layers the main head branch depends on."""
    layers = model.model
    stack, seen = list(main_sources(detect_layer(model))), set()
    while stack:
        i = stack.pop()
        if i < 0 or i in seen:
            continue
        seen.add(i)
        stack.extend(_sources(i, layers[i].f))
    return sorted(i for i in seen if keep_silence or not _is_silence(layers[i]))


def _reads_image_late(model, keep: List[int]) -> bool:
    """True if a kept layer other than the first reads the image (directly or through Silence)."""
    def to_image(src):
        while src >= 0 and _is_silence(model.model[src]):
            (src,) = _sources(src, model.model[src].f)
        return src < 0

    return any(to_image(s) for i in keep[1:] for s in _sources(i, model.model[i].f))


def single_head_yaml(model) -> Tuple[dict, Dict[int, int]]:
    """Model yaml without the auxiliary branch, and the old -> new layer index map."""
    det = detect_layer(model)
    if not isinstance(det, DUAL):
        raise ValueError(f"{type(det).__name__} has no auxiliary branch to remove")
    d = deepcopy(model.yaml)
    old_rows = d["backbone"] + d["head"]
    keep = main_layers(model)
    if _reads_image_late(model, keep):
        keep = main_layers(model, keep_silence=True)
    new_index = {old: new for new, old in enumerate(keep)}

    def resolve(src: int) -> int:
        # follow dropped Silence pass-throughs back to a kept layer (or the image, -1)
        while src >= 0 and src not in new_index and _is_silence(model.model[src]):
            (src,) = _sources(src, model.model[src].f)
        return -1 if src < 0 else new_index[src]

    rows = []
    for new, old in enumerate(keep):
        f, n, m, args = old_rows[old]
        srcs = [resolve(s) for s in _sources(old, f)]
        for s in srcs:
            if s == -1 and new != 0:
                raise ValueError(f"layer {old} reads the image but is not the first kept layer")
        rel = [-1 if (s == new - 1 or s == -1) else s for s in srcs]
        rows.append([rel[0] if isinstance(f, int) else rel, n, m, args])
    head_f = [resolve(s) for s in main_sources(det)]
    f, n, m, args = old_rows[len(old_rows) - 1]
    rows.append([head_f, 1, SINGLE_HEAD[type(det).__name__], args])
    d["backbone"], d["head"] = rows, []
    new_index[len(model.model) - 1] = len(rows) - 1
    return d, new_index


def remove_aux(model) -> nn.Module:
    """Single-head (deploy) copy of a dual-head model, in eval mode, fp32."""
    src = deepcopy(model).float().eval()
    cfg, index = single_head_yaml(src)
    out = Model(cfg, ch=3, nc=detect_layer(src).nc).eval()
    head_old = len(src.model) - 1
    state = {}
    for k, v in src.state_dict().items():
        _, old, rest = k.split(".", 2)
        old = int(old)
        if old == head_old:
            prefix = next((p for p in HEAD_RENAME if rest.startswith(p)), None)
            if prefix is None:
                continue                      # aux branch head (cv2 / cv3 / dfl)
            rest = HEAD_RENAME[prefix] + rest[len(prefix):]
        elif old not in index:
            continue                          # aux branch layer
        state[f"model.{index[old]}.{rest}"] = v
    missing, unexpected = out.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"reparameterization mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
    for attr in ("names", "nc", "hyp", "class_weights"):
        if hasattr(src, attr):
            setattr(out, attr, getattr(src, attr))
    out.yaml_file = (getattr(src, "yaml_file", "") or "model.yaml").replace(".yaml", "-converted.yaml")
    return out


@torch.no_grad()
def max_diff(dual, single, size: int = 256) -> float:
    """Max abs difference between the dual model's main-branch output and the single-head model."""
    dual, single = deepcopy(dual).float().eval(), deepcopy(single).float().eval()
    x = torch.rand(1, 3, size, size, device=next(single.parameters()).device)
    a = dual(x)[0][-1]          # (y=[y_aux, y_main], raw)
    b = single(x)[0]
    return (a - b).abs().max().item()


def convert_checkpoint(ckpt: dict, check: bool = True) -> Tuple[dict, Optional[float]]:
    """Checkpoint dict -> converted checkpoint dict (upstream converted layout), and the check diff."""
    src = (ckpt.get("ema") or ckpt["model"]).float()
    single = remove_aux(src)
    diff = max_diff(src, single) if check else None
    out = {k: v for k, v in ckpt.items() if k in ("kd_run", "provenance", "date")}
    out.update({"model": single.half(), "optimizer": None, "best_fitness": None, "ema": None, "updates": None,
                "opt": None, "git": None, "epoch": -1})
    for p in out["model"].parameters():
        p.requires_grad = False
    return out, diff


def load_for_inference(path, device="cpu", fuse: bool = True) -> nn.Module:
    """attempt_load() equivalent that strips a PGI auxiliary branch first (what gets deployed)."""
    from kd.teacher import checkpoint_model, load_checkpoint

    model = checkpoint_model(load_checkpoint(path))
    if isinstance(detect_layer(model), DUAL):
        model = remove_aux(model)
    if hasattr(model, "names") and isinstance(model.names, (list, tuple)):
        model.names = dict(enumerate(model.names))
    model = model.to(device).eval()
    if fuse:
        model.fuse()
    return model.eval()
