import logging
import os
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import kd  # noqa: E402,F401  (puts the official yolov9/ code on sys.path)

DETECT = REPO / "yolov9" / "models" / "detect"
V9_S = str(DETECT / "yolov9-s.yaml")     # PGI student: DualDDetect
V9_T = str(DETECT / "yolov9-t.yaml")     # PGI, small (e2e tests)
GELAN_T = str(DETECT / "gelan-t.yaml")   # single-head student: DDetect
GELAN_S = str(DETECT / "gelan-s.yaml")
GELAN_C = str(DETECT / "gelan-c.yaml")   # = yolov9-c-converted architecture (default teacher)
HYP = str(REPO / "yolov9" / "data" / "hyps" / "hyp.scratch-high.yaml")

# tests that load the downloaded release checkpoints are opt-in
RELEASE_TESTS = os.environ.get("KD_TEST_RELEASE_WEIGHTS") == "1"

from utils.general import LOGGER  # noqa: E402

LOGGER.setLevel(logging.WARNING)  # model summaries


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def make_cfg(**over):
    """A minimal valid run-config dict (data "mock": no files touched)."""
    cfg = {
        "name": "unit",
        "data": "mock",
        "hyp": HYP,
        "student": {"cfg": V9_S, "weight": None},
        "teacher": {"weight": True, "half": False},
        "train": {"device": "cpu"},
        "kd": {
            "enable": True,
            "losses": [
                {"type": "logit"},
                {"type": "cwd", "student_layers": ["P3", "P4", "P5"], "teacher_layers": ["P3", "P4", "P5"]},
            ],
        },
    }
    cfg.update(over)
    return cfg


def build(cfg_path, nc=80):
    from models.yolo import Model

    return Model(cfg_path, ch=3, nc=nc)


def attach_hyp(model, nc=80):
    import yaml

    hyp = yaml.safe_load(open(HYP))
    hyp["label_smoothing"] = 0.0
    model.nc, model.hyp = nc, hyp
    return model


@pytest.fixture
def student():
    return build(V9_S)


@pytest.fixture
def student_single():
    return build(GELAN_T)


@pytest.fixture(scope="session")
def teacher_c():
    from kd.teacher import Teacher

    torch.manual_seed(0)
    return Teacher(build(GELAN_C), half=False)
