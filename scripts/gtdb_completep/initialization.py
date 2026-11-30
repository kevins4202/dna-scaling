"""Explicit zero initialization of channelwise Hyena skip coefficients (D)."""
import torch


def initialize_hyena_skip_coefficients(model):
    """Initialize D in conv(u, h) + D * u to zero before FP32 masters are created.

    Native ParallelHyenaOperator allocates conv_bias with torch.empty.
    Zero starts this direct skip path disabled while preserving initialized
    convolution filters and block residual connections.
    """
    initialized = []
    with torch.no_grad():
        for name, module in model.named_modules():
            if module.__class__.__name__ != "ParallelHyenaOperator":
                continue
            p = module.conv_bias
            assert isinstance(p, torch.nn.Parameter) and p.ndim == 1 and p.requires_grad
            p.zero_()
            initialized.append(name + ".conv_bias")
    return initialized
