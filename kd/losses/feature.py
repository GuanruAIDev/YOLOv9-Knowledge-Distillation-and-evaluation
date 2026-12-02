"""Feature-map KD losses.

mimic: MSE after adapter
cwd:   Channel-wise Distillation, Shu et al. ICCV 2021
mgd:   Masked Generative Distillation, Yang et al. ECCV 2022
"""
import torch
import torch.nn.functional as F
from torch import nn

from kd.losses.adapters import build_adapters
from kd.losses.base import BuildContext, KDLoss, register


class FeatureKDLoss(KDLoss):
    """Averages pair_loss() over the (student, teacher) layer pairs."""

    kind = "feature"

    def __init__(self, ctx: BuildContext):
        super().__init__(ctx)
        self.pairs = list(zip(ctx.student_layers, ctx.teacher_layers))
        if not self.pairs:
            raise ValueError(f"{type(self).__name__} needs student_layers/teacher_layers")

    def forward(self, inputs):
        total = 0.0
        with torch.autocast(device_type="cuda", enabled=False):
            for i, (s_ref, t_ref) in enumerate(self.pairs):
                s = inputs.student_feats[s_ref].float()
                t = inputs.teacher_feats[t_ref].float().detach()
                if s.shape[-2:] != t.shape[-2:]:
                    raise ValueError(
                        f"{self.registry_name}: student {s_ref} is {tuple(s.shape[-2:])} but teacher {t_ref} "
                        f"is {tuple(t.shape[-2:])}; paired layers must have the same stride")
                total = total + self.pair_loss(i, s, t)
        return {"": total / len(self.pairs)}

    def pair_loss(self, i, s, t):  # pragma: no cover - interface
        raise NotImplementedError


@register("mimic")
class MimicKD(FeatureKDLoss):
    def __init__(self, ctx: BuildContext, normalize: bool = False):
        super().__init__(ctx)
        self.normalize = normalize
        self.adapters = build_adapters(ctx.student_channels, ctx.teacher_channels)

    def pair_loss(self, i, s, t):
        s = self.adapters[i](s)
        if self.normalize:
            s = F.layer_norm(s, s.shape[1:])
            t = F.layer_norm(t, t.shape[1:])
        return F.mse_loss(s, t)


@register("cwd")
class ChannelWiseKD(FeatureKDLoss):
    def __init__(self, ctx: BuildContext, tau: float = 1.0):
        super().__init__(ctx)
        self.tau = tau
        # always use an adapter, even if C matches: channels aren't aligned between the two nets
        self.adapters = build_adapters(ctx.student_channels, ctx.teacher_channels, always=True)

    def pair_loss(self, i, s, t):
        s = self.adapters[i](s)
        N, C, H, W = t.shape
        s = s.reshape(N * C, H * W) / self.tau
        t = t.reshape(N * C, H * W) / self.tau
        t_prob = F.softmax(t, dim=1)
        kl = (t_prob * (F.log_softmax(t, dim=1) - F.log_softmax(s, dim=1))).sum(1)
        return kl.mean() * self.tau**2


@register("mgd")
class MaskedGenerativeKD(FeatureKDLoss):
    def __init__(self, ctx: BuildContext, alpha: float = 2e-5, mask_ratio: float = 0.65):
        super().__init__(ctx)
        self.alpha, self.mask_ratio = alpha, mask_ratio
        self.adapters = build_adapters(ctx.student_channels, ctx.teacher_channels, bn=False)
        self.generators = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(c, c, 3, padding=1))
            for c in ctx.teacher_channels
        )

    def pair_loss(self, i, s, t):
        s = self.adapters[i](s)
        N, _, H, W = t.shape
        keep = (torch.rand(N, 1, H, W, device=s.device) > self.mask_ratio).to(s.dtype)
        generated = self.generators[i](s * keep)
        # sum-reduced per image, as in the reference impl
        return F.mse_loss(generated, t, reduction="sum") / N * self.alpha
