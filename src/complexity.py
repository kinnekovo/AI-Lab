"""One-image forward FLOPs under a documented analytical convention."""
import torch
from torch import nn


FLOP_CONVENTION = (
    "One multiply plus one add = 2 FLOPs. Counts Conv2d, Linear and Transformer "
    "QKV/output projections plus QK/AV matrix products for batch=1 at each model's recorded input size. "
    "Excludes pooling, normalization, activations, softmax, positional addition, "
    "attention gates and backward pass; these figures are approximate and not runtime predictors."
)


def profile_model(model: nn.Module, input_size: int = 32) -> tuple[int, int]:
    """Return (trainable parameters, forward FLOPs) for one input_size image."""
    if input_size < 1:
        raise ValueError("input_size must be positive")
    parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    flops = 0
    hooks = []

    def count_conv(module, inputs, output):
        nonlocal flops
        batch, channels, height, width = output.shape
        kernel_h, kernel_w = module.kernel_size
        flops += 2 * batch * channels * height * width * (module.in_channels // module.groups) * kernel_h * kernel_w

    def count_linear(module, inputs, output):
        nonlocal flops
        flops += 2 * output.numel() * module.in_features

    def count_attention(module, inputs, output):
        nonlocal flops
        batch, tokens, dim = inputs[0].shape
        flops += 2 * batch * tokens * (4 * dim * dim)  # Q, K, V and output projections
        flops += 4 * batch * tokens * tokens * dim      # QK^T and attention-weighted V

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(count_conv))
        elif isinstance(module, nn.MultiheadAttention):
            hooks.append(module.register_forward_hook(count_attention))
        elif isinstance(module, nn.Linear) and ".self_attn." not in name:
            hooks.append(module.register_forward_hook(count_linear))
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            model(torch.zeros(1, 3, input_size, input_size))
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)
    return parameters, flops
