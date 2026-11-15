"""Known convolution orientation, D skip, native dtype, and suffix invariance."""
import pathlib,sys,torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts/gtdb_7b'))
from causal import medium_fir
torch.manual_seed(6200);torch.set_num_threads(4)
u=torch.randn(1,4,192);k=torch.randn(4,1,128);D=torch.randn(4)
actual=medium_fir(u,k,D,None,gelu=False)
expected=u.double()*D.double()[None,:,None]
for lag in range(128):
 expected[:,:,lag:]+=u.double()[:,:,:192-lag]*k.double()[:,0,lag][None,:,None]
assert actual.dtype==u.dtype and actual.shape==u.shape
assert torch.allclose(actual,expected.float(),atol=1e-6,rtol=0)
changed=u.clone();changed[:,:,96:]=changed[:,:,96:].flip(-1)
other=medium_fir(changed,k,D,None,gelu=False)
assert torch.equal(actual[:,:,:96],other[:,:,:96])
print('PASS: direct FIR equals causal lag-sum + D skip and has exactly invariant prefixes.')
