"""PGI auxiliary-branch removal (kd/reparam.py) against the official gelan-* architectures."""
import pytest
import torch

from conftest import DETECT, build
from kd.heads import detect_layer
from kd.reparam import convert_checkpoint, load_for_inference, max_diff, remove_aux


def randomize_bn(model):
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.1, 0.1)
            m.running_var.uniform_(0.5, 1.5)
    return model.eval()


# t/s: no Silence layer; c: leading Silence dropped (index shift, like the notebook);
# e: Silence kept because the second backbone re-reads the image through it
@pytest.mark.parametrize("size", ["t", "s", "c", "e"])
def test_remove_aux_gives_gelan_layout_and_same_output(size):
    dual = randomize_bn(build(str(DETECT / f"yolov9-{size}.yaml")))
    single = remove_aux(dual)
    gelan = build(str(DETECT / f"gelan-{size}.yaml"))
    a, b = single.state_dict(), gelan.state_dict()
    assert a.keys() == b.keys() and all(a[k].shape == b[k].shape for k in a)
    assert type(detect_layer(single)).__name__ == "DDetect"
    assert max_diff(dual, single) < 1e-5


def test_remove_aux_refuses_single_head():
    with pytest.raises(ValueError, match="no auxiliary branch"):
        remove_aux(build(str(DETECT / "gelan-t.yaml")))


def test_converted_checkpoint_loads_like_upstream(tmp_path):
    dual = randomize_bn(build(str(DETECT / "yolov9-t.yaml"), nc=3))
    dual.names = ["a", "b", "c"]
    ckpt = {"model": dual.half(), "ema": None, "kd_run": {"name": "x"}}
    out, diff = convert_checkpoint(ckpt)
    assert diff < 1e-2 and out["kd_run"] == {"name": "x"} and out["optimizer"] is None
    torch.save(out, tmp_path / "c.pt")

    from models.experimental import attempt_load   # what upstream detect.py / val.py / export.py use

    model = attempt_load(str(tmp_path / "c.pt"), device="cpu")
    y = model(torch.zeros(1, 3, 64, 64))[0]
    assert y.shape[1] == 4 + 3 and model.names == {0: "a", 1: "b", 2: "c"}

    torch.save(ckpt, tmp_path / "dual.pt")
    deploy = load_for_inference(tmp_path / "dual.pt")    # what make eval uses
    assert type(detect_layer(deploy)).__name__ == "DDetect"
