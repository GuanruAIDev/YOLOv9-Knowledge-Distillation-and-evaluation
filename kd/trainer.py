"""Training loop, ported from yolov9/train.py and train_dual.py with a teacher added.

Upstream train() is one long function with no hook for KD, so the loop is
re-implemented here on top of the upstream building blocks (Model, dataloader,
TAL ComputeLoss, ModelEMA, val.run ...). loggers/wandb, evolve, image-weights,
quad and early stopping are not ported. With kd.enable=false this is the stock
recipe (used for baselines).

Single-head students (gelan-*, DDetect) use utils/loss_tal.py and val.py like
train.py; PGI students (yolov9-*, DualDDetect) use utils/loss_tal_dual.py and
val_dual.py like train_dual.py.

KD loss: det_loss + ramp * sum(w_i * kd_i) * bs. The det loss from upstream
is already scaled by bs, so the KD weights end up relative to it.
"""
import csv
import json
import logging
import math
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import lr_scheduler
from tqdm import tqdm

from kd import _vendor
from kd.compat import PROBE_SIZE, Report, check_heads, check_layers, head_info
from kd.config import ConfigError, RunConfig
from kd.heads import branches, is_dual
from kd.hooks import FeatureHooks, probe_layers, strip_hooks
from kd.losses import BuildContext, KDInputs, get_loss_class
from kd.teacher import Teacher, build_student, load_checkpoint, load_teacher

from models.yolo import Model  # noqa: E402
from utils.callbacks import Callbacks
from utils.dataloaders import create_dataloader
from utils.general import (check_dataset, check_img_size, colorstr, init_seeds, labels_to_class_weights, one_cycle,
                           one_flat_cycle)
from utils.lion import Lion
from utils.loss_tal import ComputeLoss as ComputeLossSingle
from utils.loss_tal_dual import ComputeLoss as ComputeLossDual
from utils.metrics import fitness
from utils.torch_utils import ModelEMA, torch_distributed_zero_first

logger = logging.getLogger("kd")
NBS = 64  # nominal batch size


def setup_logging(main: bool):
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(logging.INFO if main else logging.WARNING)


def load_data(path) -> dict:
    # relative paths: try the yaml's dir first, then repo root, then cwd
    path = Path(path)
    data = yaml.safe_load(path.read_text())

    def fix(p):
        p = Path(p)
        if p.is_absolute():
            return str(p)
        roots = [Path(data["path"])] if data.get("path") else []
        roots = [r if r.is_absolute() else path.parent / r for r in roots]
        for root in (*roots, path.parent, _vendor.REPO_ROOT, Path.cwd()):
            if (root / p).exists():
                return str((root / p).resolve())
        return str(p)

    for split in ("train", "val", "test"):
        v = data.get(split)
        if v:
            data[split] = [fix(x) for x in v] if isinstance(v, list) else fix(v)
    data.pop("path", None)
    names = data.get("names")
    if not isinstance(names, (list, tuple, dict)) or not names:
        raise ConfigError(f"{path}: needs a `names` list (or {{index: name}} mapping)")
    if "nc" in data and int(data["nc"]) != len(names):
        raise ConfigError(f"{path}: nc={data['nc']} but {len(names)} names")
    check_dataset(data)  # names -> {i: name}, sets nc
    return data


def next_run_dir(out_dir: Path, name: str) -> Path:
    path, n = out_dir / name, 2
    while path.exists():
        path, n = out_dir / f"{name}_{n}", n + 1
    return path


def kd_ramp(epoch: int, i: int, nb: int, warmup_epochs: float) -> float:
    if warmup_epochs <= 0:
        return 1.0
    return min(1.0, (epoch + i / max(nb, 1)) / warmup_epochs)


def kd_key(loss_name: str, term: str) -> str:
    return f"KD/{loss_name}" + (f"/{term}" if term else "")


def lr_lambda(schedule: str, lrf: float, epochs: int):
    """Same schedules as yolov9 train.py (--cos-lr, --flat-cos-lr, --fixed-lr, default linear)."""
    if schedule == "cos":
        return one_cycle(1, lrf, epochs)
    if schedule == "flat_cos":
        return one_flat_cycle(1, lrf, epochs)
    if schedule == "fixed":
        return lambda x: 1.0
    return lambda x: (1 - x / epochs) * (1.0 - lrf) + lrf


def param_groups(modules):
    """g0: weights (decayed), g1: norm weights + leftovers (no decay), g2: biases. Same split as smart_optimizer."""
    norm = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
    g0, g1, g2 = [], [], []
    for module in modules:
        for m in module.modules():
            if hasattr(m, "bias") and isinstance(m.bias, nn.Parameter):
                g2.append(m.bias)
            if isinstance(m, norm):
                g1.append(m.weight)
            elif hasattr(m, "weight") and isinstance(m.weight, nn.Parameter):
                g0.append(m.weight)
    seen = {id(p) for p in g0 + g1 + g2}
    for module in modules:
        for p in module.parameters():   # implicit layers etc. (smart_optimizer enumerates these by hand)
            if id(p) not in seen:
                g1.append(p)
                seen.add(id(p))
    return g0, g1, g2


def build_optimizer(name: str, modules, lr: float, momentum: float, decay: float):
    """utils.torch_utils.smart_optimizer, over several modules (student + KD adapters).

    Group order matters: group 0 is the biases (warmup_bias_lr), then decayed weights, then the rest.
    """
    g0, g1, g2 = param_groups(modules)
    if name == "Adam":
        opt = torch.optim.Adam(g2, lr=lr, betas=(momentum, 0.999))
    elif name == "AdamW":
        opt = torch.optim.AdamW(g2, lr=lr, betas=(momentum, 0.999), weight_decay=0.0, amsgrad=True)
    elif name == "SGD":
        opt = torch.optim.SGD(g2, lr=lr, momentum=momentum, nesterov=True)
    elif name == "LION":
        opt = Lion(g2, lr=lr, betas=(momentum, 0.99), weight_decay=0.0)
    else:
        raise ConfigError(f"optimizer {name!r} not supported")
    opt.add_param_group({"params": g0, "weight_decay": decay})
    opt.add_param_group({"params": g1, "weight_decay": 0.0})
    return opt


def provenance() -> dict:
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    return {"git": _vendor.git_info(), "time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "argv": sys.argv,
            "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": gpu, "host": platform.node()}


def clean_copy(model) -> nn.Module:
    model = model.module if isinstance(model, DDP) else model
    return strip_hooks(deepcopy(model)).half()


def strip_checkpoint(path: Path):
    """Like utils.general.strip_optimizer, but keeps kd_run / provenance."""
    ckpt = load_checkpoint(path)
    if ckpt.get("ema"):
        ckpt["model"] = ckpt["ema"]
    for k in ("optimizer", "ema", "updates", "kd_state"):
        ckpt[k] = None
    ckpt["epoch"] = -1
    ckpt["model"].half()
    for p in ckpt["model"].parameters():
        p.requires_grad = False
    torch.save(ckpt, path)


@dataclass
class DistInfo:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def main(self) -> bool:
        return self.rank in (-1, 0)

    @property
    def ddp(self) -> bool:
        return self.world_size > 1


def init_device(device: str, total_batch: int) -> DistInfo:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if device == "cpu":
        if world > 1:
            raise ConfigError("DDP needs GPUs; train.device is cpu")
        return DistInfo(-1, -1, 1, torch.device("cpu"))
    if not torch.cuda.is_available():
        raise ConfigError(f"train.device={device!r} but CUDA is not available; use train.device=cpu")
    ids = [int(x) for x in device.split(",")]
    if world > 1:
        if len(ids) != world:
            raise ConfigError(f"train.device={device!r} lists {len(ids)} GPU(s) but {world} processes were launched")
        if total_batch % world:
            raise ConfigError(f"train.batch_size={total_batch} must be a multiple of the GPU count {world}")
        local = int(os.environ["LOCAL_RANK"])
        dev = torch.device("cuda", ids[local])
        torch.cuda.set_device(dev)
        dist.init_process_group(backend="nccl", device_id=dev)
        return DistInfo(int(os.environ["RANK"]), local, world, dev)
    if len(ids) > 1:
        raise ConfigError(f"train.device={device!r} lists {len(ids)} GPUs: launch with "
                          f"`make train GPUS={len(ids)} CFG=...` (torchrun), or give one GPU")
    dev = torch.device("cuda", ids[0])
    torch.cuda.set_device(dev)
    return DistInfo(-1, -1, 1, dev)


def build_kd_losses(student, teacher: Teacher, run: RunConfig, device):
    losses, weights = nn.ModuleDict(), {}
    if teacher is None:
        return losses, weights
    s = head_info(student)
    for spec in run.kd.losses:
        s_shapes = probe_layers(student, spec.student_layers, PROBE_SIZE, device)
        t_shapes = probe_layers(teacher.model, spec.teacher_layers, PROBE_SIZE, device)
        ctx = BuildContext(num_classes=s.nc, reg_max=s.reg_max, num_levels=s.nl, student_branches=s.branches,
                           student_layers=list(spec.student_layers), teacher_layers=list(spec.teacher_layers),
                           student_channels=[s_shapes[r][0] for r in spec.student_layers],
                           teacher_channels=[t_shapes[r][0] for r in spec.teacher_layers])
        losses[spec.log_name] = get_loss_class(spec.type)(ctx, **spec.args)
        weights[spec.log_name] = float(spec.weight)
    return losses.to(device), weights


class Trainer:
    def __init__(self, run: RunConfig, dry_run: bool = False):
        self.run = run
        self.dry = dry_run

    def setup(self):
        run, t = self.run, self.run.train
        self.dist = d = init_device(t.device, t.batch_size)
        setup_logging(d.main)
        self.device, self.cuda = d.device, d.device.type == "cuda"
        init_seeds(t.seed + 1 + d.rank, deterministic=t.deterministic)  # same offset as train.py
        if t.deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
        self.hyp = hyp = run.load_hyp()
        with torch_distributed_zero_first(d.local_rank):
            self.data = load_data(run.data)
        nc = self.nc = int(self.data["nc"])
        self.batch_size = t.batch_size // d.world_size
        say = logger.info if d.main else (lambda *_: None)

        ckpt = None
        if t.resume:
            ckpt = load_checkpoint(t.resume)
            if ckpt.get("optimizer") is None:
                raise ConfigError(f"{t.resume} has no optimizer state (a finished, stripped run): nothing to resume")
            self.save_dir = Path(t.resume).parent.parent
        elif self.dry:
            self.save_dir = None
        else:
            self.save_dir = next_run_dir(Path(run.out_dir), run.name)

        with torch_distributed_zero_first(d.local_rank):
            model, load_report = build_student(run.student.cfg, run.student.weight, nc, self.device)
        if ckpt is not None:
            src = ckpt["model"].float()
            model = Model(src.yaml, ch=3, nc=nc).to(self.device)
            model.load_state_dict(src.state_dict())
            load_report = f"resumed from {t.resume} (epoch {ckpt['epoch']})"
        say(f"{colorstr('student: ')}{run.student.cfg or 'from checkpoint'} -- {load_report}")
        self.dual = is_dual(model)

        self.teacher = None
        if run.kd.enable:
            with torch_distributed_zero_first(d.local_rank):
                self.teacher = load_teacher(run.teacher.weight, nc, half=run.teacher.half, device=self.device)
            say(f"{colorstr('teacher: ')}{self.teacher.path} ({'fp16' if self.teacher.dtype == torch.half else 'fp32'})")
            rep = Report(printer=None if self.dry else say)  # check_compat prints its own report
            check_heads(rep, head_info(model), head_info(self.teacher.model), nc, run.uses_logit_kd)
            check_layers(rep, run, model, self.teacher.model, self.device)
            if rep.errors:
                raise ConfigError("teacher/student incompatible:\n  " + "\n  ".join(rep.errors))
        elif head_info(model).branches == 3:
            raise ConfigError("triple-head students (train_triple.py models) are not supported")
        self.kd_losses, self.kd_weights = build_kd_losses(model, self.teacher, run, self.device)
        if ckpt is not None and ckpt.get("kd_state"):
            self.kd_losses.load_state_dict(ckpt["kd_state"])

        freeze = t.freeze if isinstance(t.freeze, list) else list(range(t.freeze))
        frozen = [f"model.{x}." for x in freeze]
        for k, v in model.named_parameters():
            v.requires_grad = not any(x in k for x in frozen)

        self.accumulate = max(round(NBS / t.batch_size), 1)
        hyp["weight_decay"] *= t.batch_size * self.accumulate / NBS
        opt = build_optimizer(t.optimizer, [model, self.kd_losses], hyp["lr0"], hyp["momentum"], hyp["weight_decay"])
        self.optimizer = opt
        n_kd = sum(p.numel() for p in self.kd_losses.parameters())
        say(f"{colorstr('optimizer: ')}{type(opt).__name__}(lr={hyp['lr0']}) groups "
            f"{len(opt.param_groups[0]['params'])} bias, {len(opt.param_groups[1]['params'])} weight "
            f"(decay={hyp['weight_decay']:.3g}), {len(opt.param_groups[2]['params'])} other"
            + (f"; {n_kd} adapter params included" if n_kd else ""))
        epochs = t.epochs
        self.lf = lr_lambda(t.lr_schedule, hyp["lrf"], epochs)
        self.scheduler = lr_scheduler.LambdaLR(opt, lr_lambda=self.lf)

        self.gs = gs = max(int(model.stride.max()), 32)
        self.imgsz, self.imgsz_test = [check_img_size(x, gs, floor=gs * 2) for x in t.img_size]
        self.dataloader, self.dataset = create_dataloader(
            self.data["train"], self.imgsz, self.batch_size, gs, False, hyp=hyp, augment=True,
            cache=t.cache_images, rect=t.rect, rank=d.local_rank, workers=t.workers, image_weights=False,
            close_mosaic=t.close_mosaic != 0, quad=False, prefix=colorstr("train: "), shuffle=True)
        mlc = int(np.concatenate(self.dataset.labels, 0)[:, 0].max())
        if mlc >= nc:
            raise ConfigError(f"label class {mlc} exceeds nc={nc} in {run.data}")
        self.testloader = None
        if d.main and not self.dry:
            self.testloader = create_dataloader(
                self.data["val"], self.imgsz_test, self.batch_size * 2, gs, False, hyp=hyp,
                cache=t.cache_images, rect=True, rank=-1, workers=t.workers * 2, pad=0.5,
                prefix=colorstr("val: "))[0]
        if d.main and ckpt is None:
            model.half().float()  # as upstream: pre-reduce precision

        hyp["label_smoothing"] = t.label_smoothing
        model.nc, model.hyp = nc, hyp
        model.class_weights = labels_to_class_weights(self.dataset.labels, nc).to(self.device) * nc
        model.names = self.data["names"]

        self.ema = ModelEMA(model) if d.main else None
        self.start_epoch, self.best_fitness = 0, 0.0
        if ckpt is not None:
            opt.load_state_dict(ckpt["optimizer"])
            self.best_fitness = float(ckpt.get("best_fitness") or 0.0)
            if self.ema and ckpt.get("ema"):
                self.ema.ema.load_state_dict(ckpt["ema"].float().state_dict())
                self.ema.updates = ckpt["updates"]
            self.start_epoch = ckpt["epoch"] + 1
            if self.start_epoch >= epochs:
                raise ConfigError(f"{t.resume} already finished {epochs} epochs; raise train.epochs to continue")

        # register hooks only after ModelEMA has deep-copied the model
        s_refs = [r for s in run.kd.losses for r in s.student_layers] if self.teacher else []
        t_refs = [r for s in run.kd.losses for r in s.teacher_layers] if self.teacher else []
        self.s_hooks = FeatureHooks(model, s_refs)
        self.t_hooks = FeatureHooks(self.teacher.model, t_refs) if self.teacher else None

        if t.sync_bn and d.ddp:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model).to(self.device)
        self.student = model
        self.model = DDP(model, device_ids=[self.device.index], output_device=self.device.index) if d.ddp else model
        self.det_loss = (ComputeLossDual if self.dual else ComputeLossSingle)(model)
        say(f"{colorstr('loss: ')}{'dual (PGI aux 0.25 + main) ' if self.dual else ''}TAL box/cls/dfl"
            f"{', validation via val_dual.py (main branch)' if self.dual else ''}")
        return self

    def compute_losses(self, imgs, targets, ramp: float, with_kd: bool = True):
        bs = imgs.shape[0]
        with torch.autocast(device_type=self.device.type, enabled=self.cuda):
            with self.s_hooks.capture() as s_feats:
                pred = self.model(imgs)
            loss, items = self.det_loss(pred, targets)
        items = items.detach()
        logs = {"box": items[0], "cls": items[1], "dfl": items[2], "det": items.sum()}
        if with_kd and self.teacher is not None:
            with self.t_hooks.capture() as t_feats:
                t_heads = self.teacher(imgs)
            parts = branches(pred)
            inputs = KDInputs(parts[-1], t_heads, s_feats, t_feats, targets, student_aux=parts[:-1])
            kd_total = 0.0
            for name, module in self.kd_losses.items():
                for term, value in module(inputs).items():
                    value = value * self.kd_weights[name]
                    logs[kd_key(name, term)] = value.detach()
                    kd_total = kd_total + value
            logs["kd"] = kd_total.detach()
            loss = loss + kd_total * ramp * bs
        logs["total"] = loss.detach() / bs
        return loss, logs

    def dry_step(self) -> dict:
        """Used by check_compat: one batch with/without KD, reports losses and peak memory."""
        imgs, targets, _, _ = next(iter(self.dataloader))
        imgs = imgs.to(self.device, non_blocking=True).float() / 255.0
        targets = targets.to(self.device)
        stats = {"batch": imgs.shape[0], "img_size": self.imgsz, "device": str(self.device)}
        self.model.train()

        def step(with_kd):
            loss, logs = self.compute_losses(imgs, targets, 1.0, with_kd=with_kd)
            loss.backward()
            return logs

        if self.cuda:
            # the first pass autotunes and allocates scratch space, which would inflate the peak. Run once first.
            for with_kd in (False, True):
                step(with_kd)
                self.optimizer.zero_grad(set_to_none=True)
            for with_kd, key in ((False, "peak_student"), (True, "peak_kd")):
                self.optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                logs = step(with_kd)
                torch.cuda.synchronize()
                stats[key] = torch.cuda.max_memory_allocated()
        else:
            logs = step(True)
        # grads from the last (KD) pass are still populated
        missing = [n for n, p in self.kd_losses.named_parameters() if p.requires_grad and p.grad is None]
        if all(p.grad is None for p in self.student.parameters()):
            missing.append("student")
        stats["missing_grads"] = missing
        stats.update({k: float(v) for k, v in logs.items()})
        self.optimizer.zero_grad(set_to_none=True)
        return stats

    def _write_run_files(self):
        self.wdir = self.save_dir / "weights"
        self.wdir.mkdir(parents=True, exist_ok=True)
        self.provenance = provenance()
        cfg_text = yaml.safe_dump(self.run.to_dict(), sort_keys=False)
        prov_text = json.dumps(self.provenance, indent=2)
        for folder in (self.save_dir, self.wdir):
            (folder / "run_config.yaml").write_text(cfg_text)
            (folder / "provenance.json").write_text(prov_text)
        (self.save_dir / "hyp.yaml").write_text(yaml.safe_dump(self.run.load_hyp(), sort_keys=False))

    def _save(self, epoch, fi):
        ckpt = {"epoch": epoch, "best_fitness": self.best_fitness,
                "model": clean_copy(self.model), "ema": clean_copy(self.ema.ema), "updates": self.ema.updates,
                "optimizer": self.optimizer.state_dict(), "opt": None, "git": None,
                "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "kd_state": {k: v.cpu() for k, v in self.kd_losses.state_dict().items()},
                "kd_run": self.run.to_dict(), "provenance": self.provenance}
        torch.save(ckpt, self.wdir / "last.pt")
        if fi == self.best_fitness:
            torch.save(ckpt, self.wdir / "best.pt")

    def _log_epoch(self, epoch, means, results, lr):
        p, r, map50, map5095, vbox, vcls, vdfl = results
        row = {"epoch": epoch, **{f"train/{k}": v for k, v in means.items()},
               "metrics/precision": p, "metrics/recall": r, "metrics/mAP_0.5": map50, "metrics/mAP_0.5:0.95": map5095,
               "val/box_loss": vbox, "val/cls_loss": vcls, "val/dfl_loss": vdfl,
               **{f"x/lr{j}": v for j, v in enumerate(lr)}}
        path = self.save_dir / "results.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
        if self.tb:
            for k, v in row.items():
                if k != "epoch":
                    self.tb.add_scalar(k.replace("train/", "epoch/"), v, epoch)

    def _clip_params(self):
        return [p for p in self.student.parameters() if p.grad is not None] + \
               [p for p in self.kd_losses.parameters() if p.grad is not None]

    def fit(self) -> dict:
        run, t, d, hyp = self.run, self.run.train, self.dist, self.hyp
        epochs, nb = t.epochs, len(self.dataloader)
        nw = max(round(hyp["warmup_epochs"] * nb), t.warmup_min_iters)
        self.tb = None
        if d.main:
            self._write_run_files()
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(str(self.save_dir))
            logger.info(f"{colorstr('run dir: ')}{self.save_dir}   (tensorboard --logdir {self.save_dir.parent})")
        val = _vendor.official_val(self.dual)
        results = (0.0,) * 7
        self.scheduler.last_epoch = self.start_epoch - 1
        scaler = torch.amp.GradScaler("cuda", enabled=self.cuda)
        kd_params = [p for p in self.kd_losses.parameters() if p.requires_grad]
        close_at = epochs - t.close_mosaic if t.close_mosaic and epochs >= t.close_mosaic else None
        last_opt_step = -1
        t0 = time.time()
        epoch = self.start_epoch
        for epoch in range(self.start_epoch, epochs):
            self.model.train()
            if close_at is not None and epoch >= close_at and self.dataset.mosaic:
                if d.main:
                    logger.info(f"closing dataloader mosaic (last {epochs - epoch} epochs)")
                self.dataset.mosaic = False
            if d.ddp:
                self.dataloader.sampler.set_epoch(epoch)
            sums, count = {}, 0
            pbar = enumerate(self.dataloader)
            if d.main:
                cols = ["box", "cls", "dfl"] + (["kd"] if self.teacher else []) + ["total"]
                extra = ["kd_ramp"] if self.teacher else []
                logger.info(("\n" + "%10s" * (len(cols) + 4 + len(extra))) % (
                    "Epoch", "gpu_mem", *cols, "labels", "img_size", *extra))
                pbar = tqdm(pbar, total=nb)
            self.optimizer.zero_grad()
            for i, (imgs, targets, _paths, _) in pbar:
                ni = i + nb * epoch
                imgs = imgs.to(self.device, non_blocking=True).float() / 255.0
                targets = targets.to(self.device)

                if ni <= nw:  # warmup
                    xi = [0, nw]
                    self.accumulate = max(1, np.interp(ni, xi, [1, NBS / t.batch_size]).round())
                    for j, x in enumerate(self.optimizer.param_groups):
                        # bias lr (group 0) falls from warmup_bias_lr, all other lrs rise from 0
                        x["lr"] = np.interp(ni, xi, [hyp["warmup_bias_lr"] if j == 0 else 0.0,
                                                     x["initial_lr"] * self.lf(epoch)])
                        if "momentum" in x:
                            x["momentum"] = np.interp(ni, xi, [hyp["warmup_momentum"], hyp["momentum"]])
                if t.multi_scale:
                    sz = random.randrange(int(self.imgsz * 0.5), int(self.imgsz * 1.5) + self.gs) // self.gs * self.gs
                    sf = sz / max(imgs.shape[2:])
                    if sf != 1:
                        ns = [math.ceil(x * sf / self.gs) * self.gs for x in imgs.shape[2:]]
                        imgs = nn.functional.interpolate(imgs, size=ns, mode="bilinear", align_corners=False)

                ramp = kd_ramp(epoch, i, nb, run.kd.warmup_epochs)
                loss, logs = self.compute_losses(imgs, targets, ramp)
                if d.ddp:
                    loss = loss * d.world_size
                scaler.scale(loss).backward()

                if ni - last_opt_step >= self.accumulate:
                    if d.ddp and kd_params:  # adapters aren't wrapped by DDP, sync manually
                        for p in kd_params:
                            if p.grad is not None:
                                dist.all_reduce(p.grad)
                                p.grad /= d.world_size
                    scaler.unscale_(self.optimizer)
                    if t.clip_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(self._clip_params(), max_norm=t.clip_grad_norm)
                    scaler.step(self.optimizer)
                    scaler.update()
                    self.optimizer.zero_grad()
                    if self.ema:
                        self.ema.update(self.model)
                    last_opt_step = ni

                if d.main:
                    count += 1
                    for k, v in logs.items():
                        sums[k] = sums.get(k, 0.0) + v
                    mem = f"{torch.cuda.memory_reserved() / 1e9 if self.cuda else 0:.3g}G"
                    vals = [float(sums[c]) / count for c in cols]
                    desc = ("%10s" * 2 + "%10.4g" * (len(cols) + 2)) % (
                        f"{epoch}/{epochs - 1}", mem, *vals, targets.shape[0], imgs.shape[-1])
                    pbar.set_description(desc + (f"{ramp:10.2f}" if self.teacher else ""))
                    if self.tb and ni % max(run.kd.log_every_n_steps, 1) == 0:
                        for k, v in logs.items():
                            tag = k if k.startswith("KD/") else f"Loss/{k}"
                            self.tb.add_scalar(tag, float(v), ni)
                        self.tb.add_scalar("KD/ramp", ramp, ni)
                        self.tb.add_scalar("x/lr0", self.optimizer.param_groups[0]["lr"], ni)

            lr = [x["lr"] for x in self.optimizer.param_groups]
            self.scheduler.step()

            if d.main:
                self.ema.update_attr(self.student, include=["yaml", "nc", "hyp", "names", "stride", "class_weights"])
                final = epoch + 1 == epochs
                if final or (epoch + 1 - self.start_epoch) % t.test_every == 0:
                    results, _maps, _ = val.run(self.data, batch_size=self.batch_size * 2, imgsz=self.imgsz_test,
                                                half=self.cuda, model=self.ema.ema, single_cls=False,
                                                dataloader=self.testloader, save_dir=self.save_dir,
                                                verbose=self.nc < 50 and final, plots=final,
                                                callbacks=Callbacks(), compute_loss=self.det_loss)
                fi = float(fitness(np.array(results).reshape(1, -1))[0])
                if fi > self.best_fitness:
                    self.best_fitness = fi
                means = {k: float(v) / max(count, 1) for k, v in sums.items()}
                self._log_epoch(epoch, means, results, lr)
                self._save(epoch, fi)

        summary = {}
        if d.main:
            hours = (time.time() - t0) / 3600
            logger.info(f"{epoch - self.start_epoch + 1} epochs completed in {hours:.3f} hours.")
            for f in (self.wdir / "last.pt", self.wdir / "best.pt"):
                if f.exists():
                    strip_checkpoint(f)
            if self.tb:
                self.tb.close()
            summary = self._summary()
            logger.info(f"{colorstr('done: ')}best mAP@.5:.95 {summary['best_map50_95']:.4f} "
                        f"(epoch {summary['best_epoch']}) -> {self.wdir / 'best.pt'}")
            if self.dual:
                logger.info("PGI student: `make reparam WEIGHTS=...` strips the auxiliary branch for deployment "
                            "(make eval / make export do it on the fly)")
        if d.ddp:
            dist.destroy_process_group()
        if self.cuda:
            torch.cuda.empty_cache()
        return summary

    def _summary(self) -> dict:
        with (self.save_dir / "results.csv").open() as f:
            rows = list(csv.DictReader(f))
        best = max(rows, key=lambda r: 0.1 * float(r["metrics/mAP_0.5"]) + 0.9 * float(r["metrics/mAP_0.5:0.95"]))
        summary = {"run": self.run.name, "dir": str(self.save_dir), "kd": self.run.kd.enable,
                   "epochs": len(rows), "best_epoch": int(best["epoch"]),
                   "best_map50_95": float(best["metrics/mAP_0.5:0.95"]), "best_map50": float(best["metrics/mAP_0.5"]),
                   "final_map50_95": float(rows[-1]["metrics/mAP_0.5:0.95"]), "best_pt": str(self.wdir / "best.pt")}
        (self.save_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary


def train(run: RunConfig) -> dict:
    return Trainer(run).setup().fit()
