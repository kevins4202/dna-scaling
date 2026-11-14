"""Checkpoint-only replay through the training layout; optimizer steps forbidden."""
import contextlib, json, os, sys
from pathlib import Path
import torch
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import setup_model_and_optimizer
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/loss_budget'))
from common import evaluate, sha, write
OUT=ROOT/'reports/checkpoint-audit-v1'

def main():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7'
 c=GlobalConfig.consume_global_config();c.configure_distributed_args();c.build_tokenizer();c.iteration=0
 initialize_megatron(global_config=c);torch.set_num_threads(4)
 name=Path(c.save).name
 registry=json.loads((OUT/'protocol.json').read_text())
 for relative,digest in registry['inputs_sha256'].items():
  assert sha(ROOT/relative)==digest,relative
 folder=ROOT/f'checkpoints/loss-budget-v1/{name}'
 path=folder/'global_step4051/mp_rank_00_model_states.pt'
 opath=path.with_name('bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt')
 hashes={str(p.relative_to(ROOT)):sha(p) for p in [path,opath]}
 original=json.loads((ROOT/f'reports/loss-budget-v1/{name}.json').read_text())
 expected=original['history'][-1]['evaluation']['validation']
 state=torch.load(path,map_location='cpu',weights_only=False)
 assert state['iteration']==4051
 for p,digest in json.loads((ROOT/f'reports/loss-budget-v1/{name}-step1000-checkpoint.json').read_text())['files_sha256'].items():
  assert sha(ROOT/p)==digest,p
 c.load=None;c.no_load_optim=False;c.no_load_rng=True
 with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
  engine,_,_=setup_model_and_optimizer(global_config=c,use_cache=False,iteration=0)
  loaded,_=engine.load_checkpoint(str(folder),tag='global_step4051',load_module_strict=True,load_optimizer_states=True,load_lr_scheduler_states=False)
  assert loaded
  for n,p in engine.module.state_dict().items():
   assert torch.equal(p.cpu(),state['module'][n]),n
   assert p.dtype==state['module'][n].dtype,n
  optimizer_before=engine.optimizer.state_dict()
  steps=[float(x['step']) for x in optimizer_before['base_optimizer_state']['state'].values() if 'step' in x]
  assert steps and min(steps)==4051 and max(steps)==4051
  assert all(x.dtype==torch.float32 for x in optimizer_before['single_partition_of_fp32_groups'])
  def forbid(*args,**kwargs):raise RuntimeError('Training is forbidden in checkpoint replay')
  engine.step=forbid;engine.optimizer.step=forbid
  panel=json.loads((ROOT/'data/loss-budget-v1/panels.json').read_text())['validation']
  actual=evaluate(engine,panel)
  repeated=evaluate(engine,panel)
  assert actual==repeated,'same-layout evaluation did not replay exactly'
  assert actual['tokens']==expected['tokens'] and len(actual['records'])==len(expected['records'])==319
  differences=[]
  for a,b in zip(actual['records'],expected['records']):
   for key in ['id','category','group','tokens']:assert a[key]==b[key],key
   differences.append(abs(a['nll_sum']/a['tokens']-b['nll_sum']/b['tokens']))
  maximum=max(differences)
  assert maximum<1e-6,maximum
  for n,p in engine.module.state_dict().items():assert torch.equal(p.cpu(),state['module'][n]),n
  after_steps=[float(x['step']) for x in engine.optimizer.state_dict()['base_optimizer_state']['state'].values() if 'step' in x]
  assert after_steps==steps
  for p,digest in hashes.items():assert sha(ROOT/p)==digest,p
 result={'branch':name,'strict_reload':True,'parameter_and_buffer_values_and_dtypes_match_saved_state':True,'preserved_training_optimizer_parameter_layout':True,'optimizer_updates':0,'optimizer_steps_forbidden':True,'native_optimizer_step_min':min(steps),'native_optimizer_step_max':max(steps),'fp32_master_weights_verified':True,'validation_records':319,'validation_tokens':actual['tokens'],'validation_nll':actual['ordinary_nll'],'full_validation_replay_max_record_mean_nll_difference':maximum,'original_limit':1e-6,'exact_repeat':True,'evaluation':actual,'checkpoint_files_sha256':hashes,'training_protocol_sha256':sha(ROOT/'reports/loss-budget-v1/protocol.json'),'audit_protocol_sha256':sha(OUT/'protocol.json'),'torch_version':torch.__version__,'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)}
 write(OUT/f'{name}-verification.json',result)
 print('CHECKPOINT_VERIFIED',name,'max_difference',maximum,'nll',actual['ordinary_nll'],flush=True)
 torch.distributed.destroy_process_group()
if __name__=='__main__':main()
