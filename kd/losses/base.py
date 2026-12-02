"""KD loss base class and registry.

A loss is built as LossClass(ctx, **args) and returns {term: scalar} from
forward(). Each term is logged as KD/<name>/<term> (or KD/<name> if term == "").
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Type

from torch import Tensor, nn

_REGISTRY: Dict[str, Type["KDLoss"]] = {}


def register(name: str):
    def deco(cls):
        if name in _REGISTRY:
            raise ValueError(f"KD loss {name!r} registered twice ({_REGISTRY[name].__name__}, {cls.__name__})")
        if cls.kind not in ("logit", "feature"):
            raise ValueError(f"{cls.__name__}.kind must be 'logit' or 'feature', got {cls.kind!r}")
        cls.registry_name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def get_loss_class(name: str) -> Type["KDLoss"]:
    if name not in _REGISTRY:
        raise KeyError(f"unknown KD loss type {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def registered_losses() -> Dict[str, Type["KDLoss"]]:
    return dict(_REGISTRY)


@dataclass
class BuildContext:
    num_classes: int
    reg_max: int = 16                     # DFL bins per box side
    num_levels: int = 3
    student_branches: int = 1             # 2 for PGI (DualDDetect) students
    student_layers: List = field(default_factory=list)
    teacher_layers: List = field(default_factory=list)
    student_channels: List[int] = field(default_factory=list)
    teacher_channels: List[int] = field(default_factory=list)


@dataclass
class KDInputs:
    student_heads: Sequence               # main branch, per level [B, 4*reg_max + nc, H, W]
    teacher_heads: Sequence               # teacher main branch, same layout
    student_feats: Dict                   # layer ref -> [B, C, H, W]
    teacher_feats: Dict
    targets: Optional[Tensor] = None      # [n, 6] img, cls, xywh (normalized)
    student_aux: Sequence = ()            # PGI students: aux branch(es), each per level like student_heads


class KDLoss(nn.Module):
    kind: str = "feature"                 # "logit" or "feature"
    registry_name: str = ""

    def __init__(self, ctx: BuildContext):
        super().__init__()
        self.ctx = ctx

    def forward(self, inputs: KDInputs) -> Dict[str, Tensor]:  # pragma: no cover - interface
        raise NotImplementedError
