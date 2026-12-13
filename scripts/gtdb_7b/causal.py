"""Causal reference for the released model's 128-tap medium convolution."""
import torch
import torch.nn.functional as F

def medium_fir(u,k,D,dropout_mask,gelu=True,k_rev=None,bidirectional=False,**kwargs):
    assert dropout_mask is None and k_rev is None and not bidirectional and not gelu
    kernel=k.squeeze()
    klen=kernel.shape[1]
    assert u.ndim==3 and kernel.ndim==2 and kernel.shape[0]==u.shape[1] and 1<=klen<=128, (u.shape, kernel.shape)
    with torch.autocast('cuda',enabled=False):
        # conv1d is cross-correlation: flip the kernel to equal causal FFT convolution.
        y=F.conv1d(u.double(),kernel[:,None,:].flip(-1).double(),padding=klen-1,groups=u.shape[1])[...,:u.shape[-1]]
        result=y+u.double()*D.double().unsqueeze(-1)
    return result.to(u.dtype)

def install():
    import vortex.model.engine as engine
    engine.fftconv_func=medium_fir
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return {'medium_filter':'same 128-tap weights, direct causal FP64 grouped convolution + FP64 D skip; cast to incoming dtype at operator boundary','long_filters':'reference FFT64 unchanged','reason':'FFT medium-filter path failed suffix invariance; direct convolution passed at unchanged 1e-6 limit','tf32':False}
