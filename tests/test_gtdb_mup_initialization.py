"""Initialization regression: allocator poison, determinism and parameter isolation."""
from pathlib import Path
import sys,unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/gtdb_mup'))
from initialization import initialize_hyena_skip_coefficients
class ParallelHyenaOperator(torch.nn.Module):
 def __init__(self,width,poison):
  super().__init__();self.conv_bias=torch.nn.Parameter(torch.full((width,),poison));self.other=torch.nn.Parameter(torch.arange(width,dtype=torch.float32))
class Tests(unittest.TestCase):
 def test_ignores_allocator_contents_and_preserves_other_parameters(self):
  for width in [224,384,512]:
   outputs=[]
   for poison in [float('nan'),-1000.,1000.]:
    torch.manual_seed(6200);m=torch.nn.Sequential(ParallelHyenaOperator(width,poison),torch.nn.Linear(3,2));before={n:p.detach().clone() for n,p in m.named_parameters() if not n.endswith('conv_bias')};rng=torch.get_rng_state().clone()
    self.assertEqual(initialize_hyena_skip_coefficients(m),['0.conv_bias'])
    self.assertTrue(torch.equal(torch.get_rng_state(),rng))
    self.assertTrue(torch.equal(m[0].conv_bias,torch.zeros(width)))
    self.assertTrue(all(torch.equal(dict(m.named_parameters())[n],x) for n,x in before.items()))
    outputs.append(m.state_dict())
   for n in outputs[0]:self.assertTrue(all(torch.equal(outputs[0][n],s[n]) for s in outputs[1:]))
 def test_idempotent(self):
  m=ParallelHyenaOperator(224,float('nan'));initialize_hyena_skip_coefficients(m);initialize_hyena_skip_coefficients(m);self.assertTrue(bool((m.conv_bias==0).all()))
if __name__=='__main__':unittest.main()
