import os,sys
from pathlib import Path
import torch
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import get_model
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import ROOT,guard,run_evaluation
assert os.environ['CUDA_VISIBLE_DEVICES']=='7'
c=GlobalConfig.consume_global_config();c.configure_distributed_args();c.build_tokenizer();c.debug_print=False
initialize_megatron(global_config=c);torch.set_num_threads(4);guard()
name=Path(c.save).name
checkpoint=ROOT/f'checkpoints/{name}/global_step3051/mp_rank_00_model_states.pt'
state=torch.load(checkpoint,map_location='cpu',weights_only=False);assert state['iteration']==3051
model=get_model(global_config=c,use_cache=False)
model.load_state_dict(state['module'],strict=True,assign=True);model=model.cuda().eval().requires_grad_(False)
for key,value in model.named_parameters():assert torch.equal(value.detach().cpu(),state['module'][key]),key
del state

def forward(x):
 z=model((x,torch.arange(4096,device='cuda')[None,:],None))
 return z if isinstance(z,torch.Tensor) else z[0]
run_evaluation(name,model,forward,'small',checkpoint,{'strict':True,'saved_parameter_values_and_dtypes_preserved':True})
torch.distributed.destroy_process_group()
