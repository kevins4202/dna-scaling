"""Explicit initialization of channelwise Hyena skip coefficients."""
import torch

def initialize_hyena_skip_coefficients(model):
    """Initialize D in conv(u,h)+D*u to zero before FP32 masters are created.

    Native ParallelHyenaOperator allocates this parameter with torch.empty.
    Zero starts this additional direct skip path disabled, while preserving the
    initialized convolution filter and the block's existing residual connection.
    No RNG is consumed and no other parameter is changed.
    """
    initialized=[]
    with torch.no_grad():
        for name,module in model.named_modules():
            if module.__class__.__name__!='ParallelHyenaOperator':continue
            p=module.conv_bias
            assert isinstance(p,torch.nn.Parameter) and p.ndim==1 and p.requires_grad
            p.zero_()
            initialized.append(name+'.conv_bias')
    return initialized
