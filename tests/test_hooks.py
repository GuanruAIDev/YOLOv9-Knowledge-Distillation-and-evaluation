import pytest
import torch

from kd.hooks import FeatureHooks, probe_layers, resolve_layer, strip_hooks


def test_level_aliases_follow_the_main_branch(student, student_single, teacher_c):
    # yolov9-s: DualDDetect from [28, 25, 22, 15, 18, 21] -> aux first, main (15, 18, 21) last
    assert resolve_layer(student, "P3")[0] == 15
    assert resolve_layer(student, "P5")[0] == 21
    assert resolve_layer(student_single, "P3")[0] == 15        # gelan-t: DDetect from [15, 18, 21]
    assert resolve_layer(teacher_c.model, "P4")[0] == 18        # gelan-c
    idx, module = resolve_layer(student, "P4")
    assert resolve_layer(student, idx)[1] is module


def test_bad_refs_list_the_options(student):
    with pytest.raises(KeyError, match="detection levels are"):
        resolve_layer(student, "P6")
    with pytest.raises(KeyError, match="P3/P4/P5"):
        resolve_layer(student, "neck")
    with pytest.raises(IndexError):
        resolve_layer(student, 29)  # the head itself
    with pytest.raises(IndexError):
        resolve_layer(student, 10_000)


def test_hooks_capture_only_inside_context(student):
    hooks = FeatureHooks(student, ["P3", "P4", "P5", "P3"])
    assert hooks.refs == ["P3", "P4", "P5"]
    x = torch.zeros(1, 3, 128, 128)
    student(x)
    assert hooks.features == {}
    with hooks.capture() as feats:
        student(x)
    assert set(feats) == {"P3", "P4", "P5"}
    assert feats["P3"].shape == (1, 128, 16, 16)
    hooks.remove()
    with hooks.capture() as feats:
        student(x)
    assert feats == {}


def test_strip_hooks_makes_a_hooked_model_picklable(student, tmp_path):
    FeatureHooks(student, ["P3"])
    with pytest.raises(Exception):
        torch.save(student, tmp_path / "x.pt")
    torch.save(strip_hooks(student), tmp_path / "x.pt")


def test_probe_shapes_s_vs_c(student, teacher_c):
    s = probe_layers(student, ["P3", "P4", "P5"], [128, 128])
    t = probe_layers(teacher_c.model, ["P3", "P4", "P5"], [128, 128])
    assert s == {"P3": (128, 16, 16), "P4": (192, 8, 8), "P5": (256, 4, 4)}
    assert t == {"P3": (256, 16, 16), "P4": (512, 8, 8), "P5": (512, 4, 4)}
    assert not any(m._forward_hooks for m in student.modules()), "probe must clean up its hooks"
