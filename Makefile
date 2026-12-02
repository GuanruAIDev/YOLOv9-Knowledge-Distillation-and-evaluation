# Run `make help` for targets.
# e.g. make train CFG=configs/yolov9c_to_s.yaml ARGS="train.epochs=100" GPUS=2

SHELL       := /bin/bash
ENV_NAME    ?= yolov9kd
CONDA       ?= $(shell command -v conda 2>/dev/null || echo $(HOME)/miniconda3/bin/conda)
# prefer the conda env's python, fall back to PATH (docker / CI)
ENV_PY      := $(shell $(CONDA) run -n $(ENV_NAME) which python 2>/dev/null)
PY          ?= $(if $(ENV_PY),$(ENV_PY),python)
CFG         ?= configs/yolov9c_to_s.yaml
ARGS        ?=
GPUS        ?= 1
DEVICES     ?= $(shell seq -s, 0 $$(($(GPUS) - 1)))
WEIGHTS     ?=
IMAGE       ?= yolov9-kd
LAUNCH      := $(if $(filter 1,$(GPUS)),$(PY),$(PY) -m torch.distributed.run --nproc_per_node $(GPUS))
DEV_ARG     := $(if $(filter 1,$(GPUS)),,train.device=$(DEVICES))

.PHONY: help env env-cpu data check smoke train baseline eval reparam export test tb docker docker-shell clean-smoke

help:  ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-14s %s\n", $$1, $$2}'

env:  ## create/update conda env
	$(CONDA) env update -n $(ENV_NAME) -f environment.yml --prune
	$(CONDA) run -n $(ENV_NAME) pip install --no-deps -e .
	$(CONDA) run -n $(ENV_NAME) python -c "import torch, kd; print(torch.__version__, torch.cuda.is_available())"

env-cpu:  ## CPU-only install into current python
	sed -E 's/^(torch|torchvision)==([0-9.]+)$$/\1==\2+cpu/' requirements.txt > /tmp/req-cpu.txt
	pip install -r /tmp/req-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu
	pip install --no-deps -e .

data:  ## download coco128 + release weights
	$(PY) scripts/get_assets.py

check:  ## compatibility check + dry run
	$(PY) scripts/check_compat.py --config $(CFG) $(ARGS)

smoke: data clean-smoke  ## 2-epoch end-to-end run on coco128
	$(PY) scripts/check_compat.py --config configs/smoke_coco128.yaml $(ARGS)
	$(PY) scripts/train_kd.py --config configs/smoke_coco128.yaml $(ARGS)
	$(PY) scripts/train_baseline.py --config configs/smoke_coco128.yaml $(ARGS)
	$(PY) scripts/eval.py --config configs/smoke_coco128.yaml $(ARGS)
	@echo -e "\n\033[32mSMOKE PASSED\033[0m"

train:  ## KD training
	$(LAUNCH) scripts/train_kd.py --config $(CFG) $(DEV_ARG) $(ARGS)

baseline:  ## same config, KD off
	$(LAUNCH) scripts/train_baseline.py --config $(CFG) $(DEV_ARG) $(ARGS)

eval:  ## teacher / baseline / KD comparison table
	$(PY) scripts/eval.py --config $(CFG) $(ARGS)

reparam:  ## remove the PGI aux branch (deploy form), WEIGHTS=path/to/best.pt
	@test -n "$(WEIGHTS)" || (echo "usage: make reparam WEIGHTS=runs/train/<name>/weights/best.pt"; exit 1)
	$(PY) scripts/reparam.py --weights $(WEIGHTS) $(ARGS)

export:  ## ONNX export (reparam first if needed), WEIGHTS=path/to/best.pt
	@test -n "$(WEIGHTS)" || (echo "usage: make export WEIGHTS=runs/train/<name>/weights/best.pt"; exit 1)
	$(PY) scripts/export.py --weights $(WEIGHTS) $(ARGS)

test:  ## run tests on CPU
	CUDA_VISIBLE_DEVICES="" $(PY) -m pytest tests -q

tb:  ## tensorboard
	$(PY) -m tensorboard.main --logdir runs/train --bind_all

docker:  ## build image
	docker build -f docker/Dockerfile -t $(IMAGE) .

docker-shell:
	docker run --rm -it --gpus all --ipc=host -v $(CURDIR):/workspace -w /workspace $(IMAGE) bash

clean-smoke:
	rm -rf runs/train/smoke_coco128 runs/train/smoke_coco128_[0-9]* runs/train/smoke_coco128_baseline* runs/eval/smoke_coco128
