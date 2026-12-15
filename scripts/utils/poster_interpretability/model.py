import collections.abc
import ntpath
import os
import sys
import types
import warnings
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from torchvision import transforms

from scripts.utils.poster_interpretability.inputs import ROOT

BACKBONES = ("mobilefacenet_model_best.pth.tar", "ir50.pth")
LAYERS = ("ir_back.body1", "ir_back.body2", "ir_back.body3")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class RecorderMeter:
    pass


class RecorderMeter1:
    pass


@contextmanager
def upstream_path(directory):
    sys.path.insert(0, str(directory))
    try:
        yield
    finally:
        sys.path.remove(str(directory))


@contextmanager
def legacy_torch_import(legacy):
    if "torch._six" in sys.modules:
        yield
        return
    sys.modules["torch._six"] = legacy
    try:
        yield
    finally:
        del sys.modules["torch._six"]


def load_model(checkpoint, device):
    upstream = ROOT / "external/POSTER_V2"
    original_load = torch.load

    def redirect_backbones(path, *args, **kwargs):
        name = ntpath.basename(str(path))
        if name not in BACKBONES:
            raise ValueError(f"Unexpected path in the POSTER++ constructor: {path}")
        # The bundled MobileFaceNet uses the old tar serialization format.
        return original_load(upstream / "models/pretrain" / name, map_location="cpu",
                             weights_only=name == "ir50.pth")

    legacy = types.ModuleType("torch._six")
    legacy.container_abcs = collections.abc
    with upstream_path(upstream), legacy_torch_import(legacy), patch.object(torch, "load", redirect_backbones):
        from models.PosterV2_7cls import pyramid_trans_expr2

        model = pyramid_trans_expr2(img_size=224, num_classes=7)

    reconstruct = np._core.multiarray._reconstruct
    allowed = [
        (RecorderMeter, "__main__.RecorderMeter"),
        (RecorderMeter1, "__main__.RecorderMeter1"),
        (reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray, np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType,
        np.dtypes.Int64DType, np.dtypes.Int32DType,
    ]
    with torch.serialization.safe_globals(allowed):
        payload = original_load(checkpoint, map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload)
    state = {name.removeprefix("module."): value for name, value in state.items()}
    model.load_state_dict(state, strict=True)
    if model.VIT.head.linear.out_features != 7:
        raise ValueError("Checkpoint head does not have exactly seven outputs")
    model.eval().requires_grad_(False)
    return model.to(device)


def configure_device(requested, threads, seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        supported = any(arch.startswith(f"sm_{major}") for arch in torch.cuda.get_arch_list())
        if supported:
            return torch.device("cuda")
        reason = f"PyTorch build has no native kernels for CUDA architecture {major}.{minor}"
    else:
        reason = "CUDA is unavailable"
    if requested == "cuda":
        raise RuntimeError(reason)
    warnings.warn(f"{reason}. Running on CPU.")
    return torch.device("cpu")


def logits(model, batch):
    output = model(batch)
    if isinstance(output, tuple):
        output = output[0]
    if output.shape != (batch.shape[0], 7) or not torch.isfinite(output).all():
        raise ValueError(f"Invalid logits: {tuple(output.shape)}")
    return output


@torch.no_grad()
def predict(model, batch):
    return logits(model, batch)


def map_from_gradient(activation, gradient):
    if gradient is None or not torch.isfinite(gradient).all() or not torch.isfinite(activation).all():
        raise ValueError("missing gradient or non-finite tensor")
    weight = gradient.mean(dim=(-2, -1), keepdim=True)
    cam = (activation * weight).sum(dim=1).relu()[0].detach().cpu().numpy()
    if not np.isfinite(cam).all() or float(cam.max()) <= 0 or float(np.ptp(cam)) <= 0:
        raise ValueError("Empty, constant or non-finite Grad-CAM")
    return cam


@torch.enable_grad()
def gradcam(model, tensor, normal, layer, targets, atol, rtol):
    captured = []

    def capture(_module, _args, result):
        captured.append(result)
        # Re-enable gradients at this boundary, keeping model parameters frozen.
        result.requires_grad_(True)

    hook = model.get_submodule(layer).register_forward_hook(capture)
    try:
        traced = logits(model, tensor)
    finally:
        hook.remove()
    if len(captured) != 1 or captured[0].ndim != 4 or captured[0].shape[0] != 1:
        raise ValueError(f"Expected one spatial NCHW activation at {layer}")
    torch.testing.assert_close(traced.detach(), normal, atol=atol, rtol=rtol)
    activation = captured[0]
    maps, errors = {}, {}
    for i, target in enumerate(targets):
        try:
            gradient, = torch.autograd.grad(traced[0, target], activation, allow_unused=True,
                                            retain_graph=i + 1 < len(targets))
            maps[target] = map_from_gradient(activation.detach(), gradient)
        except (RuntimeError, ValueError) as exc:
            errors[target] = str(exc)
    return maps, errors, tuple(activation.shape), float((traced.detach() - normal).abs().max())




@torch.enable_grad()
def gradcam_batch(model, batch, normal, layer, target, alternate, atol, rtol):
    captured = []

    def capture(_module, _args, result):
        captured.append(result.requires_grad_(True))

    hook = model.get_submodule(layer).register_forward_hook(capture)
    try:
        traced = logits(model, batch)
    finally:
        hook.remove()
    if len(captured) != 1 or captured[0].ndim != 4 or captured[0].shape[0] != batch.shape[0]:
        raise ValueError(f"Expected one spatial NCHW activation at {layer}")
    torch.testing.assert_close(traced.detach(), normal, atol=atol, rtol=rtol)
    activation = captured[0]
    predicted = normal.argmax(dim=1)
    has_alternate = alternate and bool((predicted != target).any())

    def compute(scores, retain=False):
        # The model is in eval mode and each score depends only on its own batch item.
        gradient, = torch.autograd.grad(scores.sum(), activation, retain_graph=retain)
        result = (activation.detach() * gradient.mean(dim=(-2, -1), keepdim=True)).sum(dim=1).relu()
        finite = (torch.isfinite(activation).flatten(1).all(1)
                  & torch.isfinite(gradient).flatten(1).all(1)).cpu().tolist()
        return result.detach().cpu().numpy(), finite

    true_maps, true_finite = compute(traced[:, target], retain=has_alternate)
    extra_maps, extra_finite = (compute(traced.gather(1, predicted[:, None])) if has_alternate
                                else (None, None))
    shape = (1, *activation.shape[1:])
    diffs = (traced.detach() - normal).abs().max(dim=1).values.cpu().tolist()
    result = []
    for i, pred in enumerate(predicted.cpu().tolist()):
        candidates = [(target, true_maps[i], true_finite[i])]
        if has_alternate and pred != target:
            candidates.append((pred, extra_maps[i], extra_finite[i]))
        maps, errors = {}, {}
        for index, cam, finite in candidates:
            if not finite or not np.isfinite(cam).all() or float(np.ptp(cam)) <= 0:
                errors[index] = "Empty, constant or non-finite Grad-CAM"
            else:
                maps[index] = cam
        result.append((maps, errors, shape, diffs[i]))
    return result
