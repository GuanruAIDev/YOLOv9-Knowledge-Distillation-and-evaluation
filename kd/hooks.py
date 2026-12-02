"""Forward hooks for feature KD.

Layers can be given as P3..P6 (the inputs of the main branch of the detection
head, e.g. yolov9-s P3 = 15, gelan-c P3 = 15, yolov9-c P3 = 16) or as a raw
layer index from the model yaml.

Hooks hold closures, so strip them before pickling (see strip_hooks).
"""
from contextlib import contextmanager
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from kd.heads import detect_layer, main_sources

LayerRef = Union[str, int]


def resolve_layer(model, ref: LayerRef) -> Tuple[int, nn.Module]:
    layers = model.model
    if isinstance(ref, str):
        if len(ref) != 2 or ref[0] != "P" or not ref[1].isdigit():
            raise KeyError(f"layer {ref!r}: use P3/P4/P5/P6 or a layer index")
        det = detect_layer(model)
        sources = main_sources(det)                       # dual heads: [aux..., main...]
        levels = {f"P{int(round(torch.log2(s).item()))}": f for s, f in zip(det.stride, sources)}
        if ref not in levels:
            raise KeyError(f"layer {ref!r}: this model's detection levels are {sorted(levels)}")
        index = levels[ref]
    else:
        index = int(ref)
        if not 0 <= index < len(layers) - 1:
            raise IndexError(f"layer index {index} out of range 0..{len(layers) - 2} (the last layer is the head)")
    return index, layers[index]


class FeatureHooks:
    """Records outputs only inside `with hooks.capture():`, so eval passes are unaffected."""

    def __init__(self, model, refs: Iterable[LayerRef]):
        self.refs: List[LayerRef] = list(dict.fromkeys(refs))
        self.features: Dict[LayerRef, Tensor] = {}
        self._active = False
        self._handles = []
        for ref in self.refs:
            _, module = resolve_layer(model, ref)
            self._handles.append(module.register_forward_hook(self._make_hook(ref)))

    def _make_hook(self, ref):
        def hook(_module, _inputs, output):
            if self._active:
                self.features[ref] = output

        return hook

    @contextmanager
    def capture(self):
        self.features = {}
        self._active = True
        try:
            yield self.features
        finally:
            self._active = False

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []


def strip_hooks(model: nn.Module) -> nn.Module:
    for m in model.modules():
        m._forward_hooks.clear()
    return model


@torch.no_grad()
def probe_layers(model, refs: Sequence[LayerRef], image_size: Sequence[int], device="cpu") -> Dict[LayerRef, tuple]:
    """(C, H, W) of each layer for a dummy input of size [H, W]."""
    if not refs:
        return {}
    H, W = image_size
    was_training = model.training
    model.eval()
    hooks = FeatureHooks(model, refs)
    try:
        param = next(model.parameters())
        with hooks.capture() as feats:
            model(torch.zeros(1, 3, H, W, device=device, dtype=param.dtype))
        return {ref: tuple(feats[ref].shape[1:]) for ref in hooks.refs}
    finally:
        hooks.remove()
        model.train(was_training)
