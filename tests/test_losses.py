"""Generic checks run against every registered loss."""
import pytest
import torch

from kd.losses import BuildContext, KDInputs, KDLoss, get_loss_class, register, registered_losses
from kd.losses import base as losses_base

NC, REG_MAX = 3, 16


def dfl_heads(B=2, sizes=((16, 16), (8, 8), (4, 4)), requires_grad=False):
    """Official YOLOv9 training-mode head output: per level [B, 4 * reg_max + nc, H, W]."""
    return [torch.randn(B, 4 * REG_MAX + NC, h, w, requires_grad=requires_grad) for h, w in sizes]


FEATURE_LOSSES = [n for n, c in registered_losses().items() if c.kind == "feature"]


def logit_loss(**args):
    return get_loss_class("logit")(BuildContext(num_classes=NC, reg_max=REG_MAX), **args)


def test_registry_has_the_three_families():
    assert {"logit", "cwd", "mgd", "mimic"} <= set(registered_losses())


def test_duplicate_registration_rejected():
    with pytest.raises(ValueError, match="registered twice"):
        @register("cwd")
        class Dup(KDLoss):
            pass


def test_unknown_kind_rejected():
    with pytest.raises(ValueError, match="kind"):
        @register("bad_kind_loss")
        class Bad(KDLoss):
            kind = "pixels"
    losses_base._REGISTRY.pop("bad_kind_loss", None)


def test_logit_shapes_grad_and_zero():
    loss = logit_loss()
    s, t = dfl_heads(requires_grad=True), dfl_heads()
    terms = loss(KDInputs(s, t, {}, {}))
    assert set(terms) == {"cls", "box"}
    total = sum(terms.values())
    assert total.ndim == 0 and torch.isfinite(total) and total > 0
    total.backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in s)

    same = dfl_heads()
    zero = loss(KDInputs(same, same, {}, {}))
    assert all(v.abs() < 1e-5 for v in zero.values()), zero


def test_logit_temperature_keeps_zero_at_match():
    same = dfl_heads()
    terms = logit_loss(temperature=3.0, box_temperature=5.0)(KDInputs(same, same, {}, {}))
    assert all(v.abs() < 1e-4 for v in terms.values()), terms


def test_logit_box_term_follows_teacher_confidence():
    """LD is weighted by teacher class confidence: box errors on background locations barely count."""
    t = dfl_heads()
    for x in t:
        x[:, 4 * REG_MAX:] = -12.0                      # teacher: background everywhere ...
    t[0][:, 4 * REG_MAX:, :2, :2] = 6.0                  # ... except a few confident locations
    s_fg, s_bg = [x.clone() for x in t], [x.clone() for x in t]
    s_fg[0][:, :4 * REG_MAX, :2, :2] = torch.randn(2, 4 * REG_MAX, 2, 2) * 3   # wrong boxes where teacher is sure
    s_bg[0][:, :4 * REG_MAX, 8:10, 8:10] = torch.randn(2, 4 * REG_MAX, 2, 2) * 3  # wrong boxes on background
    loss = logit_loss()
    fg, bg = loss(KDInputs(s_fg, t, {}, {}))["box"], loss(KDInputs(s_bg, t, {}, {}))["box"]
    assert fg > 100 * bg


def test_logit_aux_branch():
    t = dfl_heads()
    main = [x.clone() for x in t]                        # main branch already matches
    aux = [dfl_heads(requires_grad=True)]
    with_aux = logit_loss(aux=0.25)(KDInputs(main, t, {}, {}, student_aux=aux))
    no_aux = logit_loss(aux=0.0)(KDInputs(main, t, {}, {}, student_aux=aux))
    assert all(v.abs() < 1e-5 for v in no_aux.values())
    assert sum(with_aux.values()) > 0
    sum(with_aux.values()).backward()
    assert all(x.grad is not None for x in aux[0])


def test_logit_level_mismatch_is_loud():
    loss = logit_loss()
    with pytest.raises(ValueError, match="levels"):
        loss(KDInputs(dfl_heads(), dfl_heads(sizes=((16, 16), (8, 8), (4, 4), (2, 2))), {}, {}))
    with pytest.raises(ValueError, match="channels"):
        other_nc = [torch.randn(2, 4 * REG_MAX + NC + 1, 4, 4)] * 3
        loss(KDInputs(other_nc, other_nc, {}, {}))


def feature_ctx(s_ch=(8, 16), t_ch=(16, 32)):
    return BuildContext(num_classes=NC, student_layers=["P3", "P4"], teacher_layers=["P3", "P4"],
                        student_channels=list(s_ch), teacher_channels=list(t_ch))


def feats(channels, sizes=((16, 16), (8, 8)), requires_grad=False):
    return {ref: torch.randn(2, c, h, w, requires_grad=requires_grad)
            for ref, c, (h, w) in zip(["P3", "P4"], channels, sizes)}


@pytest.mark.parametrize("name", FEATURE_LOSSES)
def test_feature_losses_shapes_and_grad(name):
    loss = get_loss_class(name)(feature_ctx())
    s, t = feats((8, 16), requires_grad=True), feats((16, 32))
    terms = loss(KDInputs([], [], s, t))
    assert set(terms) == {""}
    value = terms[""]
    assert value.ndim == 0 and torch.isfinite(value)
    value.backward()
    assert all(x.grad is not None for x in s.values())
    assert any(p.grad is not None for p in loss.parameters()), "adapters must train"


@pytest.mark.parametrize("name", FEATURE_LOSSES)
def test_feature_spatial_mismatch_is_loud(name):
    loss = get_loss_class(name)(feature_ctx())
    with pytest.raises(ValueError, match="same stride"):
        loss(KDInputs([], [], feats((8, 16)), feats((16, 32), sizes=((8, 8), (4, 4)))))


def test_cwd_zero_when_identical_after_identity_adapter():
    loss = get_loss_class("cwd")(feature_ctx(s_ch=(8, 16), t_ch=(8, 16)))
    for a in loss.adapters:  # make the adapter an exact identity
        torch.nn.init.dirac_(a.conv.weight)
        a.bn.eval()
    x = feats((8, 16))
    assert loss(KDInputs([], [], x, x))[""].abs() < 1e-5


def test_adapters_built_from_channels():
    mimic = get_loss_class("mimic")(feature_ctx(s_ch=(16, 16), t_ch=(16, 32)))
    assert isinstance(mimic.adapters[0], torch.nn.Identity)      # same channels -> identity
    assert mimic.adapters[1].conv.weight.shape == (32, 16, 1, 1)  # 16 -> 32
