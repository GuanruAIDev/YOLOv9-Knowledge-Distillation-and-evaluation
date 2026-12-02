"""Run config loading and validation. See configs/base.yaml for the full key list.

Validation is strict on purpose (unknown keys, bad loss args, missing files all
raise ConfigError) so typos show up before a job sits in the queue.
"""
import copy
import dataclasses
import inspect
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import yaml

from kd._vendor import REPO_ROOT


class ConfigError(ValueError):
    pass


class _Loader(yaml.SafeLoader):
    """SafeLoader that parses 1e-8 as float (plain PyYAML returns a str)."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
                   |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
                   |\.[0-9_]+(?:[eE][-+][0-9]+)?
                   |[-+]?\.(?:inf|Inf|INF)
                   |\.(?:nan|NaN|NAN))$""", re.X),
    list("-+0123456789."),
)


def _yaml(text: str):
    return yaml.load(text, Loader=_Loader)


@dataclass
class StudentConfig:
    cfg: Optional[str] = "yolov9/models/detect/yolov9-s.yaml"
    weight: Union[str, bool, None] = True   # True -> weights/<cfg stem>.pt, None -> from scratch


@dataclass
class TeacherConfig:
    weight: Union[str, bool, None] = True   # True -> weights/yolov9-c-converted.pt
    half: bool = True


OPTIMIZERS = ("SGD", "Adam", "AdamW", "LION")
LR_SCHEDULES = ("linear", "cos", "flat_cos", "fixed")


@dataclass
class TrainConfig:
    # mirrors yolov9 train.py / train_dual.py CLI args
    epochs: int = 300
    batch_size: int = 32                    # global, split across GPUs
    img_size: List[int] = field(default_factory=lambda: [640, 640])   # [train, test]
    device: str = "0"
    workers: int = 8
    optimizer: str = "SGD"                  # SGD | Adam | AdamW | LION
    lr_schedule: str = "linear"             # linear | cos | flat_cos | fixed
    close_mosaic: int = 15                  # turn mosaic off for the last N epochs (0: never)
    label_smoothing: float = 0.0
    cache_images: bool = False
    rect: bool = False
    multi_scale: bool = False
    sync_bn: bool = False
    freeze: Union[int, List[int]] = 0
    warmup_min_iters: int = 100
    clip_grad_norm: float = 10.0            # 0 disables
    deterministic: bool = True              # upstream default; non-deterministic ops only warn
    test_every: int = 1
    seed: int = 0
    resume: Optional[str] = None            # path to last.pt


@dataclass
class LossSpec:
    type: str
    weight: float = 1.0
    name: Optional[str] = None              # defaults to type
    student_layers: List[Union[str, int]] = field(default_factory=list)
    teacher_layers: List[Union[str, int]] = field(default_factory=list)
    args: Dict[str, Any] = field(default_factory=dict)

    @property
    def log_name(self) -> str:
        return self.name or self.type


@dataclass
class KDConfig:
    enable: bool = True
    warmup_epochs: float = 3.0              # linear ramp of the KD weight
    log_every_n_steps: int = 10
    losses: List[LossSpec] = field(default_factory=list)


@dataclass
class RunConfig:
    name: str
    data: str
    hyp: str
    out_dir: str
    student: StudentConfig
    teacher: TeacherConfig
    train: TrainConfig
    kd: KDConfig
    hyp_overrides: Dict[str, Any] = field(default_factory=dict)
    source: Optional[Path] = None
    merged: Dict[str, Any] = field(default_factory=dict)  # raw dict after _base_ + overrides

    def load_hyp(self) -> dict:
        # returns a new dict each time; the trainer mutates it
        hyp = _yaml(Path(self.hyp).read_text())
        hyp.update(copy.deepcopy(self.hyp_overrides))
        return hyp

    @property
    def uses_logit_kd(self) -> bool:
        from kd.losses import get_loss_class

        return self.kd.enable and any(get_loss_class(s.type).kind == "logit" for s in self.kd.losses)

    def to_dict(self) -> dict:
        return {
            "name": self.name, "data": self.data, "hyp": self.hyp, "hyp_overrides": self.hyp_overrides,
            "hyp_resolved": self.load_hyp(), "out_dir": self.out_dir,
            "student": dataclasses.asdict(self.student), "teacher": dataclasses.asdict(self.teacher),
            "train": dataclasses.asdict(self.train), "kd": dataclasses.asdict(self.kd),
            "source_config": str(self.source) if self.source else None,
            "user_config": self.merged,
        }


def _strict(cls, data: Any, where: str):
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    allowed = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(allowed)}")
    return cls(**data)


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_with_bases(path: Path, _seen=()) -> dict:
    path = path.resolve()
    if path in _seen:
        raise ConfigError(f"_base_ cycle: {' -> '.join(map(str, (*_seen, path)))}")
    if not path.is_file():
        raise ConfigError(f"config not found: {path}")
    data = _yaml(path.read_text()) or {}
    base = data.pop("_base_", None)
    if base is None:
        return data
    bases = [base] if isinstance(base, str) else list(base)
    merged = {}
    for b in bases:
        merged = _deep_merge(merged, _load_with_bases(path.parent / b, (*_seen, path)))
    return _deep_merge(merged, data)


def _apply_overrides(data: dict, overrides: Sequence[str]) -> dict:
    """Apply `a.b.c=value` overrides. Values are parsed as YAML; lists are replaced whole."""
    for item in overrides or ():
        if "=" not in item:
            raise ConfigError(f"override {item!r} is not key=value")
        key, raw = item.split("=", 1)
        value = _yaml(raw)
        node = data
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ConfigError(f"override {key!r}: {p!r} is not a mapping")
        node[parts[-1]] = value
    return data


def repo_path(value: Optional[str]) -> Optional[str]:
    if value in (None, ""):
        return value
    p = Path(str(value))
    return str(p if p.is_absolute() else REPO_ROOT / p)


def _validate_layers(layers, where):
    for ref in layers:
        ok = isinstance(ref, int) or (isinstance(ref, str) and re.fullmatch(r"P[3-6]", ref))
        if not ok:
            raise ConfigError(f"{where}: layer {ref!r} must be a layer index (int, as in the model yaml) "
                              "or P3/P4/P5/P6 (the feature map feeding that level of the main head branch)")


def _validate_loss(spec: LossSpec, where: str):
    from kd.losses import get_loss_class

    try:
        cls = get_loss_class(spec.type)
    except KeyError as e:
        raise ConfigError(f"{where}: {e.args[0]}") from None
    params = list(inspect.signature(cls.__init__).parameters.values())[2:]  # drop self, ctx
    allowed = {p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    unknown = set(spec.args) - allowed
    if unknown:
        raise ConfigError(f"{where} ({spec.type}): unknown args {sorted(unknown)}; allowed: {sorted(allowed)}")
    if cls.kind == "logit" and (spec.student_layers or spec.teacher_layers):
        raise ConfigError(f"{where} ({spec.type}): logit losses read the detection heads; remove *_layers")
    if cls.kind == "feature":
        if not spec.student_layers or not spec.teacher_layers:
            raise ConfigError(f"{where} ({spec.type}): set student_layers and teacher_layers (P3/P4/P5 or indices)")
        if len(spec.student_layers) != len(spec.teacher_layers):
            raise ConfigError(f"{where} ({spec.type}): student_layers and teacher_layers must pair up one-to-one "
                              f"(got {len(spec.student_layers)} vs {len(spec.teacher_layers)})")
        _validate_layers(spec.student_layers, f"{where}.student_layers")
        _validate_layers(spec.teacher_layers, f"{where}.teacher_layers")
    if not isinstance(spec.weight, (int, float)) or spec.weight < 0:
        raise ConfigError(f"{where}: weight must be a non-negative number")
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", spec.log_name):
        raise ConfigError(f"{where}: name {spec.log_name!r} may only use letters, digits, '_' and '-'")


def _validate_train(t: TrainConfig):
    t.device = str(t.device).replace(" ", "")
    if not re.fullmatch(r"cpu|\d+(,\d+)*", t.device):
        raise ConfigError(f"train.device={t.device!r}: use 'cpu', a GPU index like '0', or a list like '0,1'")
    if isinstance(t.img_size, int):
        t.img_size = [t.img_size]
    t.img_size = list(t.img_size)
    if not 1 <= len(t.img_size) <= 2 or any(not isinstance(x, int) or x % 32 for x in t.img_size):
        raise ConfigError(f"train.img_size={t.img_size}: one or two multiples of 32 ([train, test])")
    if len(t.img_size) == 1:
        t.img_size.append(t.img_size[0])
    if t.epochs < 1 or t.batch_size < 1:
        raise ConfigError("train.epochs and train.batch_size must be >= 1")
    if t.test_every < 1:
        raise ConfigError("train.test_every must be >= 1")
    if t.optimizer not in OPTIMIZERS:
        raise ConfigError(f"train.optimizer={t.optimizer!r}: one of {list(OPTIMIZERS)}")
    if t.lr_schedule not in LR_SCHEDULES:
        raise ConfigError(f"train.lr_schedule={t.lr_schedule!r}: one of {list(LR_SCHEDULES)}")
    if t.close_mosaic < 0 or t.clip_grad_norm < 0:
        raise ConfigError("train.close_mosaic and train.clip_grad_norm must be >= 0")
    t.resume = repo_path(t.resume)


TOP_LEVEL = {"name", "data", "hyp", "hyp_overrides", "out_dir", "student", "teacher", "train", "kd"}


def load_run_config(path: Union[str, Path, None] = None, overrides: Sequence[str] = (),
                    data: Optional[dict] = None) -> RunConfig:
    """`data` lets tests pass a dict instead of a file."""
    source = Path(path) if path is not None else None
    raw = _load_with_bases(source) if source is not None else copy.deepcopy(data or {})
    raw = _apply_overrides(raw, overrides)

    unknown = set(raw) - TOP_LEVEL
    if unknown:
        raise ConfigError(f"unknown top-level key(s) {sorted(unknown)}; allowed: {sorted(TOP_LEVEL)}")
    for key in ("name", "data", "hyp"):
        if not raw.get(key):
            raise ConfigError(f"`{key}:` is required (see configs/base.yaml)")

    student = _strict(StudentConfig, raw.get("student"), "student")
    student.cfg = repo_path(student.cfg)
    if student.cfg and not Path(student.cfg).is_file():
        raise ConfigError(f"student.cfg not found: {student.cfg}")
    if not student.cfg and student.weight in (None, False):
        raise ConfigError("student: give a cfg (model yaml), a weight, or both")
    teacher = _strict(TeacherConfig, raw.get("teacher"), "teacher")
    train = _strict(TrainConfig, raw.get("train"), "train")
    _validate_train(train)

    kd_raw = dict(raw.get("kd") or {})
    losses_raw = kd_raw.pop("losses", []) or []
    kd = _strict(KDConfig, kd_raw, "kd")
    if not isinstance(losses_raw, list):
        raise ConfigError("kd.losses must be a list of {type: ..., weight: ..., args: {...}}")
    kd.losses = [_strict(LossSpec, item, f"kd.losses[{i}]") for i, item in enumerate(losses_raw)]
    for i, spec in enumerate(kd.losses):
        _validate_loss(spec, f"kd.losses[{i}]")
    names = [s.log_name for s in kd.losses]
    if len(set(names)) != len(names):
        raise ConfigError(f"kd.losses: duplicate names {names}; give repeated types a distinct `name:`")
    if kd.enable and not kd.losses:
        raise ConfigError("kd.enable is true but kd.losses is empty")
    if kd.warmup_epochs < 0:
        raise ConfigError("kd.warmup_epochs must be >= 0")
    if kd.enable and teacher.weight in (None, False):
        raise ConfigError("kd.enable is true: teacher.weight must be a checkpoint path or true")

    hyp = repo_path(raw["hyp"])
    if not Path(hyp).is_file():
        raise ConfigError(f"hyp file not found: {hyp}")
    hyp_overrides = raw.get("hyp_overrides") or {}
    if not isinstance(hyp_overrides, dict):
        raise ConfigError("hyp_overrides must be a mapping, e.g. {lr0: 0.005}")
    known = set(_yaml(Path(hyp).read_text()))
    bad = set(hyp_overrides) - known
    if bad:
        raise ConfigError(f"hyp_overrides: unknown key(s) {sorted(bad)}; keys in {Path(hyp).name}: {sorted(known)}")

    data_path = raw["data"]
    data_path = data_path if data_path == "mock" else repo_path(data_path)  # "mock" is for unit tests
    if data_path != "mock" and not Path(data_path).is_file():
        raise ConfigError(f"data yaml not found: {data_path} (run `make data` for coco128)")

    return RunConfig(name=str(raw["name"]), data=data_path, hyp=hyp, out_dir=repo_path(raw.get("out_dir") or "runs/train"),
                     student=student, teacher=teacher, train=train, kd=kd, hyp_overrides=hyp_overrides,
                     source=source.resolve() if source else None, merged=raw)
