import json,sys
from pathlib import Path
import torch
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import get_model
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import ROOT,OUT,DATA,sha,write,evaluate
c=GlobalConfig.consume_global_config();c.configure_distributed_args();c.build_tokenizer();c.iteration=0
initialize_megatron(global_config=c);torch.set_num_threads(4)
name=Path(c.save).name
r=json.loads((OUT/f'{name}.json').read_text())
path=ROOT/f'checkpoints/loss-budget-v1/{name}/global_step4051/mp_rank_00_model_states.pt'
state=torch.load(path,map_location='cpu',weights_only=False);assert state['iteration']==4051
model=get_model(global_config=c,use_cache=False)
model.load_state_dict(state['module'],strict=True,assign=True);model=model.cuda().eval()
for n,p in model.named_parameters():assert torch.equal(p.detach().cpu(),state['module'][n]),n
panels=json.loads((DATA/'panels.json').read_text())
actual=evaluate(model,panels['validation']);expected=r['history'][-1]['evaluation']['validation']
assert actual['tokens']==expected['tokens'] and len(actual['records'])==319
max_difference=max(abs(a['nll_sum']/a['tokens']-b['nll_sum']/b['tokens']) for a,b in zip(actual['records'],expected['records']))
assert max_difference<1e-6,max_difference
optimizer_path=path.with_name('bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt')
o=torch.load(optimizer_path,map_location='cpu',weights_only=False)['optimizer_state_dict']
steps=[float(x['step']) for x in o['base_optimizer_state']['state'].values() if 'step' in x]
assert steps and min(steps)==4051 and max(steps)==4051
assert all(x.dtype==torch.float32 for x in o['single_partition_of_fp32_groups'])
write(OUT/f'{name}-verification.json',{'strict_reload':True,'preserved_checkpoint_parameter_dtypes':True,'parameter_values_identical_to_saved_checkpoint':True,'full_validation_replay_max_record_mean_nll_difference':max_difference,'validation_nll':actual['ordinary_nll'],'native_optimizer_step_min':min(steps),'native_optimizer_step_max':max(steps),'fp32_master_weights_verified':True,'model_checkpoint_sha256':sha(path),'optimizer_checkpoint_sha256':sha(optimizer_path),'protocol_sha256':sha(OUT/'protocol.json')})
print('BUDGET_VERIFIED',name,actual['ordinary_nll'],max_difference,flush=True)
torch.distributed.destroy_process_group()
