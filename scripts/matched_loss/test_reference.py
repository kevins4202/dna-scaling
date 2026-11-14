import torch
from common import reference_fft

def main():
    u = torch.tensor([[[1., -2., 3., 4.]]]); k = torch.tensor([[[.2, .3, -.4, .5]]])
    original = torch.fft.rfft
    with reference_fft() as calls:
        value = torch.fft.irfft(torch.fft.rfft(u, n=8) * torch.fft.rfft(k, n=8), n=8)[..., :4]
        direct = torch.tensor([[[sum(float(u[0,0,j])*float(k[0,0,i-j]) for j in range(i+1)) for i in range(4)]]], dtype=torch.float64)
        assert torch.allclose(value, direct, atol=1e-12, rtol=0)
        assert value.dtype == torch.float64 and calls['rfft'] == 2 and calls['irfft'] == 1
    assert torch.fft.rfft is original
    print('REFERENCE_FFT_DIRECT_CONV_AND_RESTORATION_PASS')

if __name__ == '__main__': main()
