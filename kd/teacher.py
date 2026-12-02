"""Checkpoint loading for the teacher and the student init.

The teacher is deliberately not an nn.Module attribute of anything, so it never
ends up in the optimizer, the EMA or a saved checkpoint.
"""
import logging
from pathlib import Path

import torch
from torch import nn

from kd import _vendor
from kd.heads import detect_layer, main_branch
from models.yolo import Model
from utils.general import intersect_dicts

logger = logging.getLogger(__name__)

DEFAULT_TEACHER = "yolov9-c-converted.pt"
DEFAULT_STUDENT = "yolov9-s.pt"


def load_checkpoint(path) -> dict:
    return torch.load(str(path), map_location="cpu", weights_only=False)


def checkpoint_model(ckpt: dict) -> nn.Module:
    return (ckpt.get("ema") or ckpt["model"]).float()


def default_student_weight(cfg) -> str:
    """Release checkpoint matching a cfg name: yolov9-s.yaml -> yolov9-s.pt, gelan-c.yaml -> gelan-c.pt."""
    return Path(cfg).stem + ".pt" if cfg else DEFAULT_STUDENT


def build_student(cfg, weight, nc: int, device):
    """Same as the model setup in train.py / train_dual.py. Returns (model, load summary string).

    `weight` may be a checkpoint of a different but compatible architecture, e.g.
    yolov9-t-converted.pt into gelan-t.yaml: tensors are matched by name and shape.
    """
    path = _vendor.resolve_weight(weight, default_student_weight(cfg))
    if path is None:
        return Model(cfg, ch=3, nc=nc).to(device), "from scratch (no weights)"
    src = checkpoint_model(load_checkpoint(path))
    model = Model(cfg or src.yaml, ch=3, nc=nc).to(device)
    state = intersect_dicts(src.state_dict(), model.state_dict())
    model.load_state_dict(state, strict=False)
    missing = [k for k in model.state_dict() if k not in state]
    report = f"{len(state)}/{len(model.state_dict())} tensors from {path.name}"
    if missing:
        head = f"model.{len(model.model) - 1}."
        if all(k.startswith(head) for k in missing):
            why = f"class count {detect_layer(src).nc} -> {nc}, class branch re-initialised"
        else:
            why = "names/shapes differ, check student.cfg matches the checkpoint"
        report += f"; {len(missing)} not loaded ({why}): {missing[:4]}{' ...' if len(missing) > 4 else ''}"
    return model, report


class Teacher:
    """Frozen, fused teacher. Returns the raw main-branch head output, one [B, 4*reg_max+nc, H, W] per level."""

    def __init__(self, model: nn.Module, half: bool = True):
        model = model.float().eval()
        for p in model.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            model.fuse()
        for p in model.parameters():  # fuse() creates fresh Parameters
            p.requires_grad_(False)
        self.model = model
        self.half = half
        self.device = torch.device("cpu")

    def to(self, device):
        self.device = torch.device(device)
        self.model.to(self.device)
        if self.half and self.device.type == "cuda":
            self.model.half()
        return self

    @property
    def dtype(self):
        return next(self.model.parameters()).dtype

    @torch.no_grad()
    def __call__(self, images):
        self.model.eval()
        with torch.autocast(device_type=self.device.type, enabled=False):
            out = self.model(images.to(self.device, self.dtype))
        return main_branch(out)


def load_teacher(weight, nc: int, half: bool = True, device="cpu") -> Teacher:
    path = _vendor.resolve_weight(weight, DEFAULT_TEACHER)
    model = checkpoint_model(load_checkpoint(path))
    t_nc = detect_layer(model).nc
    if t_nc != nc:
        raise ValueError(
            f"teacher {path.name} predicts {t_nc} classes but the dataset has {nc}. The COCO release weights "
            "only fit COCO-80 data: fine-tune a teacher on your dataset first (configs/teacher_v9c_finetune.yaml) "
            "and point teacher.weight at its best.pt.")
    teacher = Teacher(model, half=half).to(device)
    teacher.path = path
    return teacher
