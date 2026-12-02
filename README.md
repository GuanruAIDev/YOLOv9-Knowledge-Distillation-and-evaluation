# yolov9-kd

Knowledge distillation for YOLOv9 (yolov9-c → yolov9-s / yolov9-t), built on the official
[WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) code vendored under `yolov9/`.
KD code is in `kd/`. Checkpoints use the upstream format, so `yolov9/detect.py`, `val.py` and
`export.py` (or their `_dual` variants) work on them as usual.

## Setup

```bash
make env      # conda env "yolov9kd" (torch 2.5.1 / CUDA 12.4)
make smoke    # downloads coco128 + weights, 2-epoch run, ~2 min
```

## Usage

```bash
make check    CFG=configs/yolov9c_to_s.yaml   # compatibility + loss scale + memory
make train    CFG=configs/yolov9c_to_s.yaml   # -> runs/train/<name>/
make baseline CFG=configs/yolov9c_to_s.yaml   # KD off -> runs/train/<name>_baseline/
make eval     CFG=configs/yolov9c_to_s.yaml   # teacher / baseline / KD table
make reparam  WEIGHTS=runs/train/<name>/weights/best.pt   # drop the PGI aux branch -> best-converted.pt
make export   WEIGHTS=runs/train/<name>/weights/best.pt   # ONNX (reparam first if needed)
```

Any config key can be overridden with `ARGS`, e.g. `ARGS="train.epochs=100 train.batch_size=64"`.
Multi-GPU: `GPUS=2` (torchrun / DDP).

To resume an interrupted run: `ARGS="train.resume=runs/train/<name>/weights/last.pt"`.

## Models

| role | config | checkpoint | head | trained like |
|---|---|---|---|---|
| teacher (default) | - | `yolov9-c-converted.pt` | DDetect (gelan-c) | - |
| student (default) | `yolov9-s.yaml` | `yolov9-s.pt` | DualDDetect (PGI) | `train_dual.py` |
| student (tiny) | `gelan-t.yaml` | `yolov9-t-converted.pt` | DDetect | `train.py` |

Configs: `yolov9c_to_s.yaml` (logit), `yolov9c_to_s_logit_cwd.yaml` (logit + CWD),
`yolov9c_to_t.yaml` (logit, tiny single-head student), `teacher_v9c_finetune.yaml`.

PGI (programmable gradient information): `yolov9-*` training models have an auxiliary reversible
branch next to the main branch (`DualDDetect`), which is removed for deployment. Here:
- PGI students are trained with the dual TAL loss (aux 0.25 + main) and validated on the main branch
  (`val_dual.py`), as upstream `train_dual.py` does.
- KD targets the main branch. The logit loss also distils the aux branch at `aux` × its weight
  (default 0.25, 0 to disable). Feature-loss levels `P3/P4/P5` are the main branch's neck outputs.
- A teacher can be a converted (`-converted.pt`) or a dual checkpoint; only its main branch is used.
  The converted form gives the same outputs at roughly half the cost.
- `make reparam` removes the aux branch. It does what upstream `tools/reparameterization.ipynb`
  does, but works out the architecture from the model graph, so it works for any dual model
  (t/s/m/c/e and custom). The output is checked numerically against the original main branch.
  `make eval` and `make export` do this on the fly.

Only the deploy form of yolov9-t was released, so the tiny student is `gelan-t` without PGI. For a PGI
tiny student from scratch: `ARGS="student.cfg=yolov9/models/detect/yolov9-t.yaml student.weight=null"`.

## Results

Not measured yet. Repro on coco128 (300 epochs, bs 16):
```bash
A="name=s300 train.epochs=300 train.batch_size=16"
make baseline CFG=configs/yolov9c_to_s.yaml ARGS="$A"
make train    CFG=configs/yolov9c_to_s.yaml ARGS="$A"
make eval     CFG=configs/yolov9c_to_s.yaml ARGS="name=s300"
```
coco128 uses the same images for train and val, and the COCO teacher has seen them, so treat it
as a sanity check, not a benchmark. The pretrained `yolov9-s.pt` student has also seen them; use
`student.weight=null` to measure KD from scratch.

TODO: coco128 / full COCO numbers, and a custom dataset.

## Custom dataset

1. Prepare a yolov9-format `data.yaml` (`train`, `val`, `names`; optional `path`) and set `data:`
   in the config.
2. The teacher must be trained on the same classes. The COCO release weights only work for COCO
   classes (training will refuse a class-count mismatch). Fine-tune one first:
   ```bash
   make baseline CFG=configs/teacher_v9c_finetune.yaml ARGS="data=path/to/data.yaml"
   make reparam  WEIGHTS=runs/train/teacher_v9c_finetune/weights/best.pt
   ```
   and set `teacher.weight` to the resulting `best-converted.pt`.
3. The student starts from `yolov9-s.pt` by default (class branch re-initialised for your `nc`);
   `student.weight: null` trains from scratch.
4. `make check`, then `make baseline` / `make train`.

## KD losses

| type | description | constraint |
|---|---|---|
| `logit` | cls: Bernoulli KL on class logits; box: localization distillation (KL on DFL bins) | same levels, strides, reg_max, nc |
| `cwd` | channel-wise distillation (Shu et al. 2021) | paired layers with the same stride |
| `mgd` | masked generative distillation (Yang et al. 2022) | same as cwd |
| `mimic` | MSE after 1x1 adapter | same as cwd |

`logit` (anchor-free, `kd/losses/logit.py`). Student and teacher locations line up 1:1:
- `cls`: per-class Bernoulli KL(teacher‖student) over all locations, normalised by the teacher's
  score mass (sum of max class probabilities). This mirrors how the TAL cls loss is normalised by
  `target_scores_sum`. Zero at a perfect match.
- `box`: Localization Distillation (Zheng et al., CVPR 2022), KL between the teacher's and the
  student's 16-bin DFL distributions per box side, weighted by the teacher's max class probability.
- args: `cls`, `box` (term weights), `temperature` (cls), `box_temperature` (LD; the LD paper uses
  larger values with GFL heads, worth tuning), `aux` (PGI aux branch weight).

Feature layers can be given as `P3/P4/P5` (the main-branch inputs of the head: yolov9-s 15/18/21,
gelan-c / yolov9-c-converted 15/18/21, yolov9-c 16/19/22) or as layer indices. Adapters are created
automatically when channels differ.

Notes:
- Logit KD needs the same strides and DFL bins. Use feature losses for mismatched heads.
- Feature losses can easily be 10x+ larger than the detection loss at weight 1.0. `make check`
  prints the ratio and suggests a weight; aim for roughly 0.5x the det loss.

### Adding a loss

Add a module under `kd/losses/`, register it, and import it in `kd/losses/__init__.py`:

```python
from kd.losses.base import KDLoss, register
from kd.losses.adapters import build_adapters

@register("my_loss")
class MyLoss(KDLoss):
    kind = "feature"

    def __init__(self, ctx, beta: float = 1.0):
        super().__init__(ctx)
        self.beta = beta
        self.adapters = build_adapters(ctx.student_channels, ctx.teacher_channels)

    def forward(self, inputs):
        ...
        return {"": loss}
```

Constructor kwargs map to `args:` in the config. For feature losses, subclassing `FeatureKDLoss`
and implementing `pair_loss(i, s, t)` is usually easier. `inputs.student_heads` is the student's
main branch, `inputs.student_aux` its PGI aux branch(es), if any.

## GPU memory

The teacher runs online on the same augmented batch (fused, fp16, no_grad). Peak memory per step,
yolov9-s (PGI) ← gelan-c / yolov9-c-converted at 640, logit + cwd + mgd (`make check`, RTX 5000 Ada):

| batch | baseline | KD (fp16 teacher) |
|---|---|---|
| 16 | 6.28 GB | 7.08 GB |

If you OOM, lower `train.batch_size` (gradient accumulation keeps the effective batch at 64).

## Implementation notes

- `kd/trainer.py` is a port of the `train()` loop from `yolov9/train.py` / `train_dual.py`, which have
  no extension point for a teacher. Everything else (model, dataloader, TAL loss, EMA, val) is
  upstream code. Same recipe: `hyp.scratch-high.yaml`, SGD with smart_optimizer param groups,
  linear LR (or `train.lr_schedule: cos | flat_cos | fixed`), warmup ≥ 100 iters, grad clip 10,
  `close_mosaic: 15`, deterministic seeding. Not ported: loggers/wandb, `--evolve`,
  `--image-weights`, `--quad`, early stopping.
- Single-head students use `utils/loss_tal.py` + `val.py`; dual (PGI) students use
  `utils/loss_tal_dual.py` + `val_dual.py`. Triple-head students are not supported.
- KD loss: `det + ramp * sum(w_i * kd_i) * bs`, ramp goes 0→1 over `kd.warmup_epochs`.
- Grad clipping covers the student and the KD adapters. Adapter grads are all-reduced manually under
  DDP since they're outside the DDP wrapper.
- Checkpoints additionally store `kd_run` (resolved config) and `provenance` (git commit etc.).
- `make eval` measures deploy models (aux branch removed, fused). mAP uses `val.py` with
  conf 0.001 / iou 0.7.

## Known issues

- Requires torch<2.6 because upstream's `torch.load` calls rely on `weights_only=False`, and
  setuptools<81 because upstream imports `pkg_resources` (see `requirements.txt`).
- As in upstream `train.py`, validation runs the EMA model in fp16 on GPU.
- One local patch to `yolov9/`, see `patches/`.

## Tests

```bash
make test   # CPU only, ~1 min
KD_TEST_RELEASE_WEIGHTS=1 make test   # also check loading the release checkpoints in weights/
```

CI runs the same tests on every push and PR (`.github/workflows/ci.yml`).

## License

GPL-3.0, same as upstream YOLOv9. See `LICENSE`.
