"""Full KD forward/backward on CPU (gelan-c teacher -> yolov9-s PGI / gelan-t students, TAL losses)."""
from copy import deepcopy

import pytest
import torch

from conftest import GELAN_T, REPO, RELEASE_TESTS, V9_S, attach_hyp, build, make_cfg
from kd.compat import HeadInfo, Report, check_heads, head_info
from kd.config import load_run_config
from kd.heads import branches
from kd.hooks import FeatureHooks
from kd.losses import KDInputs
from kd.trainer import build_kd_losses, build_optimizer, kd_ramp, lr_lambda

IMAGES = torch.rand(2, 3, 128, 128)
TARGETS = torch.tensor([[0, 5, 0.5, 0.5, 0.4, 0.3], [1, 0, 0.3, 0.4, 0.2, 0.5]])  # (img, cls, xywh)


def det_loss(model, dual):
    from utils.loss_tal import ComputeLoss as Single
    from utils.loss_tal_dual import ComputeLoss as Dual

    attach_hyp(model)
    return (Dual if dual else Single)(model)


def test_full_kd_step_dual_student(student, teacher_c):
    cfg = make_cfg()
    cfg["kd"]["losses"] += [
        {"type": "mgd", "student_layers": ["P5"], "teacher_layers": ["P5"]},
        {"type": "mimic", "student_layers": [12], "teacher_layers": [12]},   # by layer index (stride 16 both)
    ]
    run = load_run_config(data=cfg)
    losses, weights = build_kd_losses(student, teacher_c, run, "cpu")
    assert set(losses) == {"logit", "cwd", "mgd", "mimic"} and set(weights) == set(losses)

    refs = [r for s in run.kd.losses for r in s.student_layers]
    t_refs = [r for s in run.kd.losses for r in s.teacher_layers]
    s_hooks, t_hooks = FeatureHooks(student, refs), FeatureHooks(teacher_c.model, t_refs)
    det = det_loss(student, dual=True)

    student.train()
    with s_hooks.capture() as s_feats:
        pred = student(IMAGES)
    with t_hooks.capture() as t_feats:
        t_heads = teacher_c(IMAGES)
    assert not teacher_c.model.training
    parts = branches(pred)
    assert len(parts) == 2                               # PGI: [aux, main]
    shapes = [(2, 64 + 80, 16, 16), (2, 64 + 80, 8, 8), (2, 64 + 80, 4, 4)]
    assert [p.shape for p in parts[1]] == [t.shape for t in t_heads] == shapes

    det_value, items = det(pred, TARGETS)
    assert items.shape == (3,)                           # box, cls, dfl
    inputs = KDInputs(parts[-1], t_heads, s_feats, t_feats, TARGETS, student_aux=parts[:-1])
    terms = {f"{n}/{k}": v for n, m in losses.items() for k, v in m(inputs).items()}
    assert len(terms) == 5  # logit cls/box + cwd + mgd + mimic
    total = det_value + sum(terms.values()) * IMAGES.shape[0]
    assert torch.isfinite(total)
    total.backward()
    assert all(p.grad is not None for p in student.parameters() if p.requires_grad)
    assert all(p.grad is not None for p in losses.parameters()), "every adapter must get a gradient"
    assert all(p.grad is None and not p.requires_grad for p in teacher_c.model.parameters()), "teacher frozen"


def test_logit_kd_reaches_aux_branch_only_with_aux_weight(student, teacher_c):
    """The PGI aux head (cv2/cv3) only gets a KD gradient when the logit `aux` arg is > 0."""
    head = len(student.model) - 1
    for aux, expect in ((0.0, False), (0.25, True)):
        cfg = make_cfg()
        cfg["kd"]["losses"] = [{"type": "logit", "args": {"aux": aux}}]
        losses, _ = build_kd_losses(student, teacher_c, load_run_config(data=cfg), "cpu")
        student.zero_grad(set_to_none=True)
        parts = branches(student.train()(IMAGES))
        terms = losses["logit"](KDInputs(parts[-1], teacher_c(IMAGES), {}, {}, student_aux=parts[:-1]))
        sum(terms.values()).backward()
        aux_grad = student.model[head].cv3[0][-1].weight.grad
        main_grad = student.model[head].cv5[0][-1].weight.grad
        assert main_grad is not None and main_grad.abs().sum() > 0
        assert (aux_grad is not None and aux_grad.abs().sum() > 0) == expect


def test_kd_step_single_head_student(student_single, teacher_c):
    run = load_run_config(data=make_cfg(student={"cfg": GELAN_T, "weight": None}))
    losses, _ = build_kd_losses(student_single, teacher_c, run, "cpu")
    det = det_loss(student_single, dual=False)
    student_single.train()
    pred = student_single(IMAGES)
    parts = branches(pred)
    assert len(parts) == 1
    s_hooks = FeatureHooks(student_single, ["P3", "P4", "P5"])
    t_hooks = FeatureHooks(teacher_c.model, ["P3", "P4", "P5"])
    with s_hooks.capture() as s_feats:
        pred = student_single(IMAGES)
    with t_hooks.capture() as t_feats:
        t_heads = teacher_c(IMAGES)
    inputs = KDInputs(branches(pred)[-1], t_heads, s_feats, t_feats, TARGETS)
    total = det(pred, TARGETS)[0] + sum(v for m in losses.values() for v in m(inputs).values()) * 2
    total.backward()
    assert all(p.grad is not None for p in student_single.parameters() if p.requires_grad)


def test_optimizer_groups_match_smart_optimizer(student):
    losses = torch.nn.ModuleDict({"a": torch.nn.Sequential(torch.nn.Conv2d(4, 8, 1), torch.nn.BatchNorm2d(8))})
    opt = build_optimizer("SGD", [student, losses], 0.01, 0.937, 5e-4)
    groups = [g["params"] for g in opt.param_groups]
    ids = [id(p) for g in groups for p in g]
    everything = list(student.parameters()) + list(losses.parameters())
    assert len(ids) == len(set(ids)) == len(everything)
    biases = {id(m.bias) for m in list(student.modules()) + list(losses.modules())
              if isinstance(getattr(m, "bias", None), torch.nn.Parameter)}
    assert {id(p) for p in groups[0]} == biases           # group 0 = biases (warmup_bias_lr)
    assert opt.param_groups[1]["weight_decay"] == 5e-4 and opt.param_groups[2]["weight_decay"] == 0.0
    assert all(p.ndim > 1 for p in groups[1])             # decayed: conv weights only
    for name in ("Adam", "AdamW", "LION"):
        assert len(build_optimizer(name, [student], 0.001, 0.9, 0.0).param_groups) == 3


def test_lr_schedules():
    assert lr_lambda("linear", 0.01, 100)(0) == 1.0 and abs(lr_lambda("linear", 0.01, 100)(100) - 0.01) < 1e-9
    assert abs(lr_lambda("cos", 0.01, 100)(100) - 0.01) < 1e-9
    assert lr_lambda("fixed", 0.01, 100)(50) == 1.0
    assert lr_lambda("flat_cos", 0.01, 100)(10) == 1.0


def info(**kw):
    base = dict(kind="DDetect", nc=80, nl=3, reg_max=16, strides=[8, 16, 32], branches=1, sources=[15, 18, 21])
    base.update(kw)
    return HeadInfo(**base)


@pytest.mark.parametrize("student_kw, message", [
    ({"nl": 4, "strides": [8, 16, 32, 64]}, "same detection levels"),
    ({"reg_max": 8}, "DFL bin count"),
    ({"branches": 3, "kind": "TripleDDetect"}, "triple head"),
])
def test_incompatible_heads_refused_for_logit(student_kw, message):
    rep = Report(printer=None)
    check_heads(rep, info(**student_kw), info(), 80, needs_logit=True)
    assert any(message in e for e in rep.errors), rep.errors


def test_feature_only_kd_allows_different_heads():
    rep = Report(printer=None)
    check_heads(rep, info(reg_max=8), info(), 80, needs_logit=False)
    assert not rep.errors


def test_class_count_mismatch_refused(student, teacher_c):
    rep = Report(printer=None)
    check_heads(rep, head_info(student), head_info(teacher_c.model), 3, needs_logit=True)
    assert any("teacher predicts 80 classes" in e for e in rep.errors)


def test_head_info(student, teacher_c):
    s, t = head_info(student), head_info(teacher_c.model)
    assert (s.kind, s.branches, s.sources, s.reg_max) == ("DualDDetect", 2, [15, 18, 21], 16)
    assert (t.kind, t.branches, t.strides) == ("DDetect", 1, [8, 16, 32])
    rep = Report(printer=None)
    check_heads(rep, s, t, 80, needs_logit=True)
    assert not rep.errors


@pytest.mark.parametrize("cfg", [GELAN_T, V9_S], ids=["gelan-t", "yolov9-s"])
def test_official_fuse_keeps_outputs(cfg):
    model = build(cfg).eval()
    for m in model.modules():  # randomize BN stats so fusing isn't a no-op
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.1, 0.1)
            m.running_var.uniform_(0.5, 1.5)
    x = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        ref = branches(model(x)[1])                      # raw head outputs, all branches
        fused = deepcopy(model)
        fused.fuse()
        out = branches(fused(x)[1])
    for a, b in zip(sum(ref, []), sum(out, [])):
        assert (a - b).abs().max() < 1e-3 * max(1.0, a.abs().max().item())


@pytest.mark.skipif(not (RELEASE_TESTS and (REPO / "weights" / "yolov9-s.pt").is_file()),
                    reason="set KD_TEST_RELEASE_WEIGHTS=1 (needs weights/yolov9-s.pt)")
def test_release_student_loads_into_training_cfg():
    from kd.teacher import build_student

    model, report = build_student(V9_S, True, 80, "cpu")
    assert report.startswith(f"{len(model.state_dict())}/{len(model.state_dict())} tensors"), report
    _, report3 = build_student(V9_S, True, 3, "cpu")
    assert "class branch re-initialised" in report3
    model, report = build_student(GELAN_T, "yolov9-t-converted.pt", 80, "cpu")
    assert "not loaded" not in report, report


def test_kd_ramp():
    assert kd_ramp(0, 0, 100, 3) == 0
    assert abs(kd_ramp(1, 50, 100, 3) - 0.5) < 1e-9
    assert kd_ramp(5, 0, 100, 3) == 1
    assert kd_ramp(0, 0, 100, 0) == 1
