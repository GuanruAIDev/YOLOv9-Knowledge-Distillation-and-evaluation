import pytest

from conftest import REPO, make_cfg
from kd.config import ConfigError, load_run_config


def load(cfg, **kw):
    return load_run_config(data=cfg, **kw)


def test_minimal_config_parses():
    run = load(make_cfg())
    assert run.name == "unit"
    assert [s.type for s in run.kd.losses] == ["logit", "cwd"]
    assert run.out_dir.endswith("runs/train")
    assert run.train.img_size == [640, 640] and run.train.device == "cpu"
    assert run.train.optimizer == "SGD" and run.train.lr_schedule == "linear" and run.train.close_mosaic == 15
    assert run.uses_logit_kd


@pytest.mark.parametrize("name", ["yolov9c_to_s.yaml", "yolov9c_to_s_logit_cwd.yaml", "yolov9c_to_t.yaml",
                                  "smoke_coco128.yaml", "teacher_v9c_finetune.yaml"])
def test_shipped_configs_parse(name):
    run = load_run_config(REPO / "configs" / name, overrides=["data=mock"])
    assert run.student.cfg.endswith(".yaml")
    assert "yolov9/data/hyps" in run.hyp


def test_base_alone_is_a_baseline():
    # base.yaml lists no KD losses; on its own it is only valid as a baseline config
    run = load_run_config(REPO / "configs" / "base.yaml", overrides=["data=mock", "kd.enable=false"])
    assert not run.kd.enable and not run.uses_logit_kd


def test_base_inheritance_and_overrides():
    run = load_run_config(REPO / "configs" / "yolov9c_to_s.yaml",
                          overrides=["data=mock", "kd.warmup_epochs=7", "train.epochs=11", "train.device=1",
                                     "hyp_overrides={lr0: 0.005}", "train.lr_schedule=cos"])
    assert run.kd.warmup_epochs == 7
    assert run.train.epochs == 11
    assert run.train.device == "1"                       # ints become device strings
    assert run.train.batch_size == 32                    # from base.yaml
    assert run.train.lr_schedule == "cos"
    assert run.name == "v9c_to_s_logit"
    hyp = run.load_hyp()
    assert hyp["lr0"] == 0.005 and hyp["mosaic"] == 1.0  # override + the official file
    assert run.load_hyp() is not hyp                     # fresh copy each time


def test_chained_base():
    run = load_run_config(REPO / "configs" / "yolov9c_to_s_logit_cwd.yaml", overrides=["data=mock"])
    assert [s.type for s in run.kd.losses] == ["logit", "cwd"]
    assert run.kd.losses[1].weight == 0.05
    assert run.train.warmup_min_iters == 100             # two levels down, from base.yaml
    assert run.teacher.weight == "yolov9-c-converted.pt"  # one level down


@pytest.mark.parametrize("mutate, message", [
    (lambda c: c.update(bogus=1), "unknown top-level"),
    (lambda c: c["kd"].update(warmup=3), "unknown key"),
    (lambda c: c["teacher"].update(halfprecision=True), "unknown key"),
    (lambda c: c["train"].update(epoch=3), "unknown key"),
    (lambda c: c["train"].update(autoanchor=True), "unknown key"),        # v7 key, anchor-free now
    (lambda c: c["train"].update(optimizer="RMSprop"), "train.optimizer"),
    (lambda c: c["train"].update(lr_schedule="step"), "train.lr_schedule"),
    (lambda c: c["train"].update(close_mosaic=-1), "close_mosaic"),
    (lambda c: c["kd"]["losses"][0].update(type="nope"), "unknown KD loss type"),
    (lambda c: c["kd"]["losses"][0].update(args={"obj": 1.0}), "unknown args"),  # v7 arg, no objectness now
    (lambda c: c["kd"]["losses"][1].update(args={"temperature": 2}), "unknown args"),
    (lambda c: c["kd"]["losses"][1].update(teacher_layers=["P3"]), "pair up"),
    (lambda c: c["kd"]["losses"][1].update(student_layers=[]), "student_layers"),
    (lambda c: c["kd"]["losses"][1].update(student_layers=["B4", "P4", "P5"]), "layer 'B4'"),
    (lambda c: c["kd"]["losses"][0].update(student_layers=["P3"]), "logit losses"),
    (lambda c: c["kd"]["losses"][0].update(name="my.loss"), "may only use"),
    (lambda c: c["kd"]["losses"].append({"type": "logit"}), "duplicate names"),
    (lambda c: c["kd"].update(losses=[]), "empty"),
    (lambda c: c["train"].update(device="cuda:0"), "train.device"),
    (lambda c: c["train"].update(img_size=[600]), "multiples of 32"),
    (lambda c: c.update(hyp_overrides={"learning_rate": 1}), "hyp_overrides"),
    (lambda c: c.update(hyp_overrides={"anchors": 3}), "hyp_overrides"),
    (lambda c: c.update(hyp="nope.yaml"), "hyp file not found"),
    (lambda c: c.update(data="nope.yaml"), "data yaml not found"),
    (lambda c: c["student"].update(cfg="nope.yaml"), "student.cfg not found"),
    (lambda c: c.pop("name"), "name"),
])
def test_bad_configs_fail_fast(mutate, message):
    cfg = make_cfg()
    mutate(cfg)
    with pytest.raises(ConfigError, match=message):
        load(cfg)


def test_kd_needs_teacher_weight():
    cfg = make_cfg()
    cfg["teacher"]["weight"] = None
    with pytest.raises(ConfigError, match="teacher.weight"):
        load(cfg)


def test_baseline_needs_no_teacher_weight():
    cfg = make_cfg()
    cfg["kd"]["enable"] = False
    cfg["teacher"]["weight"] = None
    assert load(cfg).kd.enable is False


def test_repeated_type_with_names():
    cfg = make_cfg()
    cfg["kd"]["losses"].append({"type": "cwd", "name": "cwd_p5", "student_layers": ["P5"], "teacher_layers": [21]})
    assert [s.log_name for s in load(cfg).kd.losses] == ["logit", "cwd", "cwd_p5"]


def test_scientific_notation_is_a_float():
    run = load_run_config(REPO / "configs" / "yolov9c_to_s.yaml",
                          overrides=["data=mock", "kd.losses=[{type: mgd, student_layers: [P5], "
                                     "teacher_layers: [P5], args: {alpha: 2e-5}}]"])
    assert run.kd.losses[0].args["alpha"] == 2e-5


def test_to_dict_is_yaml_safe():
    import yaml

    text = yaml.safe_dump(load(make_cfg()).to_dict())
    assert "hyp_resolved" in text
