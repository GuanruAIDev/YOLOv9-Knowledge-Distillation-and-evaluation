"""Teacher/student compatibility checks (scripts/check_compat.py).

check_heads / check_layers also run at the start of training. dry_run is
check_compat only: one real batch, prints loss magnitudes and peak memory.

YOLOv9 heads are anchor-free, so logit KD only needs the same levels/strides,
the same DFL bin count (reg_max) and the same classes. Locations line up 1:1.
"""
from dataclasses import dataclass
from typing import Callable, List, Optional

from kd.heads import detect_layer, main_sources, num_branches
from kd.hooks import probe_layers, resolve_layer

PROBE_SIZE = [256, 256]
BRANCH_NAMES = {1: "single", 2: "dual (PGI aux + main)", 3: "triple"}


@dataclass
class HeadInfo:
    kind: str
    nc: int
    nl: int
    reg_max: int
    strides: List[int]
    branches: int                # 1 = DDetect, 2 = DualDDetect (PGI), 3 = TripleDDetect
    sources: List[int]           # layers feeding the main branch


class Report:
    def __init__(self, printer: Optional[Callable[[str], None]] = print):
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.printer = printer or (lambda _line: None)

    def say(self, line=""):
        self.printer(line)

    def error(self, msg):
        self.errors.append(msg)
        self.say(f"  ERROR  {msg}")

    def warn(self, msg):
        self.warnings.append(msg)
        self.say(f"  WARN   {msg}")

    def ok(self, msg):
        self.say(f"  ok     {msg}")


def head_info(model) -> HeadInfo:
    det = detect_layer(model)
    return HeadInfo(kind=type(det).__name__, nc=det.nc, nl=det.nl, reg_max=int(getattr(det, "reg_max", 1)),
                    strides=[int(s) for s in det.stride.tolist()], branches=num_branches(det),
                    sources=main_sources(det))


def check_heads(rep: Report, s: HeadInfo, t: HeadInfo, nc: int, needs_logit: bool):
    for who, h in (("student", s), ("teacher", t)):
        rep.say(f"{who} head  {h.kind:<13} nc={h.nc} levels={h.nl} strides={h.strides} reg_max={h.reg_max} "
                f"branches={BRANCH_NAMES.get(h.branches, h.branches)}")
    if t.nc != nc:
        rep.error(f"teacher predicts {t.nc} classes, dataset has {nc}: fine-tune a teacher on this dataset "
                  "(configs/teacher_v9c_finetune.yaml)")
    if s.branches == 3:
        rep.error("student has a triple head (train_triple.py model); use a single (gelan-*) or dual (yolov9-*) model")
    if s.branches == 2:
        rep.ok("student has a PGI auxiliary branch: trained with the dual TAL loss, KD targets its main branch "
               "(aux branch optionally via the logit loss `aux` arg)")
    if t.branches > 1:
        rep.ok("teacher has auxiliary branches; only its main branch is distilled "
               "(a -converted checkpoint is the same thing, cheaper)")
    if not needs_logit:
        rep.ok("no logit loss configured: heads may differ")
        return
    if s.nl != t.nl or s.strides != t.strides:
        rep.error(f"logit KD needs the same detection levels: student strides {s.strides}, teacher {t.strides}. "
                  "Use feature losses on matching strides instead")
        return
    if s.reg_max != t.reg_max:
        rep.error(f"logit KD needs the same DFL bin count: student reg_max {s.reg_max}, teacher {t.reg_max}")
        return
    rep.ok("levels, strides and reg_max match (anchor-free: locations line up 1:1)")


def check_layers(rep: Report, run, student, teacher_model, device="cpu"):
    out = {}
    for spec in run.kd.losses:
        if not spec.student_layers:
            continue
        rep.say(f"{spec.log_name} ({spec.type}, weight {spec.weight}):")
        try:
            s_shapes = probe_layers(student, spec.student_layers, PROBE_SIZE, device)
            t_shapes = probe_layers(teacher_model, spec.teacher_layers, PROBE_SIZE, device=device)
        except (KeyError, IndexError) as e:
            rep.error(f"{spec.log_name}: {e}")
            continue
        for s_ref, t_ref in zip(spec.student_layers, spec.teacher_layers):
            (sc, sh, sw), (tc, th, tw) = s_shapes[s_ref], t_shapes[t_ref]
            si, ti = resolve_layer(student, s_ref)[0], resolve_layer(teacher_model, t_ref)[0]
            adapter = "1x1 adapter" if (sc != tc or spec.type == "cwd") else "no adapter"
            line = (f"student {str(s_ref):>3} (layer {si:>3}) {sc:>4}x{sh}x{sw}  ->  "
                    f"teacher {str(t_ref):>3} (layer {ti:>3}) {tc:>4}x{th}x{tw}   {adapter} {sc}->{tc}")
            if (sh, sw) != (th, tw):
                rep.error(f"{line}: spatial sizes differ; pair layers with the same stride")
            else:
                rep.ok(line)
        out[spec.log_name] = (s_shapes, t_shapes)
    return out


def _gb(x):
    return f"{x / 2**30:.2f} GB"


def dry_run(rep: Report, run):
    from kd.trainer import Trainer

    trainer = Trainer(run, dry_run=True)
    trainer.setup()
    stats = trainer.dry_step()
    rep.say()
    rep.say(f"dry run: one batch of {stats['batch']} at {stats['img_size']}px on {stats['device']}")
    det = stats["det"]
    rep.say(f"  detection loss (box+cls+dfl, per image) {det:.4f}   "
            f"[box {stats['box']:.4f}  cls {stats['cls']:.4f}  dfl {stats['dfl']:.4f}]")
    kd_terms = {k: v for k, v in stats.items() if k.startswith("KD/")}
    for k, v in kd_terms.items():
        ratio = v / max(det, 1e-9)
        rep.say(f"  {k:<28} {v:.4f}   ({ratio:.2f}x detection loss, at full KD ramp)")
        if ratio > 1.0:
            target = 0.5 * det / max(v, 1e-12)
            spec_name = k.split("/")[1]
            weight = next(s.weight for s in run.kd.losses if s.log_name == spec_name)
            rep.warn(f"{k} is {ratio:.1f}x the detection loss; it will dominate training. "
                     f"Try weight ~{weight * target:.3g} for this loss (~0.5x).")
    if kd_terms:
        total = sum(kd_terms.values())
        if total > 2 * det:
            rep.warn(f"KD total is {total / det:.1f}x the detection loss; lower the weights")
    if stats.get("missing_grads"):
        rep.error(f"no gradient reached: {stats['missing_grads']}")
    else:
        rep.ok("backward OK: gradients reach the student and every adapter")
    if "peak_student" in stats:
        rep.say(f"  peak GPU memory  student only {_gb(stats['peak_student'])}   "
                f"student + teacher + KD {_gb(stats['peak_kd'])}   (batch {stats['batch']})")
    return stats


def run_checks(run, dry: bool = True) -> Report:
    from kd.teacher import build_student, load_teacher
    from kd.trainer import load_data

    rep = Report()
    rep.say(f"== {run.name}  ({run.source or 'inline config'})")
    data = load_data(run.data)
    nc = int(data["nc"])
    rep.say(f"dataset  {run.data}  nc={nc}")
    student, load_report = build_student(run.student.cfg, run.student.weight, nc, "cpu")
    rep.say(f"student  {run.student.cfg}  ({load_report})")
    if not run.kd.enable:
        rep.ok("KD disabled (baseline config): nothing to check against a teacher")
    else:
        try:
            teacher = load_teacher(run.teacher.weight, nc, half=False, device="cpu")
        except (ValueError, FileNotFoundError) as e:
            rep.error(str(e))
            return rep
        rep.say(f"teacher  {teacher.path}")
        rep.say()
        rep.say("heads:")
        check_heads(rep, head_info(student), head_info(teacher.model), nc, run.uses_logit_kd)
        if any(s.student_layers for s in run.kd.losses):
            rep.say()
            rep.say("feature layers:")
            check_layers(rep, run, student, teacher.model)
    if dry and not rep.errors:
        dry_run(rep, run)
    rep.say()
    rep.say(f"{'FAILED' if rep.errors else 'PASSED'}: {len(rep.errors)} error(s), {len(rep.warnings)} warning(s)")
    return rep
