"""Output (logit) KD for anchor-free YOLOv9 heads (DDetect / DualDDetect).

Per level the raw head output is [B, 4*reg_max + nc, H, W]. Student and teacher
share strides, so every location lines up 1:1 (no anchors to match).

cls: Bernoulli KL(teacher || student) per class on all locations, sum-reduced and
     normalised by the teacher's score mass (sum over locations of the max class
     probability), the same way the TAL cls loss is normalised by target_scores_sum.
box: Localization Distillation (Zheng et al., CVPR 2022): KL between the teacher's
     and the student's DFL bin distributions, per box side, weighted by the
     teacher's max class probability so background locations don't dominate.

For PGI students (DualDDetect) the main branch is always distilled; the auxiliary
branch can be distilled too (`aux` weight, 0 to disable). Upstream's dual TAL loss
weights the aux branch 0.25, which is the default here.
"""
import torch
import torch.nn.functional as F

from kd.losses.base import BuildContext, KDLoss, register


def soft_bce(student_logits, teacher_logits, temperature: float = 1.0):
    """Bernoulli KL(teacher || student) * T^2. Same grads as BCE, but 0 at a perfect match."""
    T = temperature
    p = torch.sigmoid(teacher_logits / T)
    bce = F.binary_cross_entropy_with_logits(student_logits / T, p, reduction="none")
    entropy = F.binary_cross_entropy_with_logits(teacher_logits / T, p, reduction="none")
    return (bce - entropy) * T * T


def split_levels(levels, reg_max: int, nc: int):
    """List of [B, 4*reg_max + nc, H, W] -> box [B, 4, reg_max, N], cls [B, nc, N] (N = all locations)."""
    boxes, classes = [], []
    for x in levels:
        B, C, H, W = x.shape
        if C != 4 * reg_max + nc:
            raise ValueError(f"logit KD: head has {C} channels, expected 4*{reg_max} + {nc}")
        x = x.float().reshape(B, C, H * W)
        boxes.append(x[:, : 4 * reg_max].reshape(B, 4, reg_max, H * W))
        classes.append(x[:, 4 * reg_max:])
    return torch.cat(boxes, -1), torch.cat(classes, -1)


@register("logit")
class LogitKD(KDLoss):
    kind = "logit"

    def __init__(self, ctx: BuildContext, cls: float = 1.0, box: float = 1.0, temperature: float = 1.0,
                 box_temperature: float = 1.0, aux: float = 0.25):
        super().__init__(ctx)
        self.w_cls, self.w_box, self.w_aux = cls, box, aux
        self.T, self.T_box = temperature, box_temperature
        self.reg_max, self.nc = ctx.reg_max, ctx.num_classes

    def branch_terms(self, s_levels, t_box, t_cls, weight, norm):
        if len(s_levels) != self.n_levels:
            raise ValueError(f"logit KD: student has {len(s_levels)} detection levels, teacher {self.n_levels}")
        s_box, s_cls = split_levels(s_levels, self.reg_max, self.nc)
        if s_cls.shape != t_cls.shape:
            raise ValueError(f"logit KD: head shape mismatch student {tuple(s_cls.shape)} vs teacher "
                             f"{tuple(t_cls.shape)} (same strides and input size needed)")
        cls = soft_bce(s_cls, t_cls, self.T).sum() / norm
        Tb = self.T_box
        t_dist = F.softmax(t_box / Tb, dim=2)
        kl = (t_dist * (F.log_softmax(t_box / Tb, dim=2) - F.log_softmax(s_box / Tb, dim=2))).sum(2)  # [B, 4, N]
        box = (kl.mean(1) * weight).sum() / norm * Tb * Tb
        return cls, box

    def forward(self, inputs):
        s_heads, t_heads = inputs.student_heads, inputs.teacher_heads
        self.n_levels = len(t_heads)
        with torch.autocast(device_type="cuda", enabled=False):
            t_box, t_cls = split_levels([t.detach() for t in t_heads], self.reg_max, self.nc)
            weight = torch.sigmoid(t_cls).amax(1)                  # [B, N] teacher confidence
            norm = weight.sum().clamp(min=1.0)
            cls, box = self.branch_terms(s_heads, t_box, t_cls, weight, norm)
            if self.w_aux > 0 and len(inputs.student_aux):
                aux = [self.branch_terms(a, t_box, t_cls, weight, norm) for a in inputs.student_aux]
                cls = cls + self.w_aux * sum(a[0] for a in aux) / len(aux)
                box = box + self.w_aux * sum(a[1] for a in aux) / len(aux)
        return {"cls": self.w_cls * cls, "box": self.w_box * box}
