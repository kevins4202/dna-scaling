import os,sys
from pathlib import Path
sys.modules['transformer_engine']=None
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import ROOT,guard,run_evaluation
sys.path.insert(0,str(ROOT/'scripts/baseline'))
from compat import install
install()
from evo2 import Evo2
from vortex.model.model import StripedHyena
original=StripedHyena.custom_load_state_dict
load_evidence={}
def checked(self,state_dict,strict=True):
 expected=self.state_dict();missing=set(expected)-set(state_dict);extra=set(state_dict)-set(expected)
 assert not missing,missing
 tied=False
 if 'unembed.weight' in extra:
  assert self.config.tie_embeddings and torch.equal(state_dict['unembed.weight'],state_dict['embedding_layer.weight'])
  extra.remove('unembed.weight');tied=True
 assert all(k.endswith('._extra_state') for k in extra),extra
 for k,v in expected.items():
  if torch.is_tensor(v):assert v.shape==state_dict[k].shape,k
 load_evidence.update(strict=True,model_state_keys=len(expected),unused_fp8_metadata=sorted(extra),redundant_tied_unembed_verified=tied)
 return original(self,state_dict,strict=True)
StripedHyena.custom_load_state_dict=checked
assert os.environ['CUDA_VISIBLE_DEVICES']=='7' and torch.cuda.device_count()==1
torch.set_num_threads(4);torch.manual_seed(6200);torch.cuda.manual_seed_all(6200)
p=guard();checkpoint=ROOT/p['released_checkpoint']
wrapper=Evo2('evo2_7b_base',local_path=str(checkpoint),use_kernels=False)
model=wrapper.model.eval().requires_grad_(False)
assert wrapper.tokenizer.tokenize('ACGTN@K')==list(b'ACGTN@K')
assert not model.config.use_fp8_input_projections
for block in model.blocks:
 if hasattr(block,'filter') and hasattr(block.filter,'engine'):
  engine=block.filter.engine
  assert not any(getattr(engine,x) for x in ('use_hcs_kernel','use_hcm_kernel','use_hcl_kernel'))
def forward(x):return model(x,inference_params_dict=None)[0]
run_evaluation('evo2_7b_base',model,forward,'released',checkpoint,load_evidence)
