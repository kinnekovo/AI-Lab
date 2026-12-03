"""Deterministic case selection and true-class Grad-CAM for trained classifiers."""

import numpy as np
import torch
from torch.nn import functional as F


CASE_NAMES = ("all_correct", "m0_wrong_m2_correct", "m2_wrong_r2_correct", "all_wrong")


def select_cases(labels, predictions, seed: int = 2026):
    labels = np.asarray(labels)
    preds = {key: np.asarray(value) for key, value in predictions.items()}
    if set(preds) != {"m0", "m1", "m2", "r2"} or any(len(x) != len(labels) for x in preds.values()):
        raise ValueError("Need four aligned, full-length model predictions")
    correct = {key: value == labels for key, value in preds.items()}
    candidates = {
        "all_correct": np.flatnonzero(np.logical_and.reduce(list(correct.values()))),
        "m0_wrong_m2_correct": np.flatnonzero(~correct["m0"] & correct["m2"]),
        "m2_wrong_r2_correct": np.flatnonzero(~correct["m2"] & correct["r2"]),
        "all_wrong": np.flatnonzero(~np.logical_or.reduce(list(correct.values()))),
    }
    priority = candidates["all_wrong"][np.isin(labels[candidates["all_wrong"]], (3, 5))]
    if len(priority):
        candidates["all_wrong"] = priority
    missing = [name for name, indices in candidates.items() if len(indices) == 0]
    if missing:
        raise ValueError(f"No test sample qualifies for: {missing}")
    rng = np.random.default_rng(seed)
    selected = {name: int(rng.choice(candidates[name])) for name in CASE_NAMES}
    counts = {name: int(len(indices)) for name, indices in candidates.items()}
    return selected, counts


def gradcam(model, image: torch.Tensor, true_class: int, target_layer=None):
    """Return a [0,1] CAM at the input resolution, targeting the true class."""
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("Grad-CAM expects one image with shape [1,3,H,W]")
    activations = gradients = None

    def capture(_, __, output):
        nonlocal activations, gradients
        activations = output

        def capture_gradient(gradient):
            nonlocal gradients
            gradients = gradient

        output.register_hook(capture_gradient)

    model.eval()
    handle = (target_layer if target_layer is not None else model.gradcam_target_layer).register_forward_hook(capture)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(image)
            logits[0, true_class].backward()
        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM target layer did not produce activations and gradients")
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True).relu()
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach()
        maximum = cam.max()
        if maximum > 0:
            cam = cam / maximum
        return cam.cpu().numpy()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
