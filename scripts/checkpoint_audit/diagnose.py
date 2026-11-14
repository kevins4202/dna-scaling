import contextlib, json, os, sys, hashlib
from pathlib import Path
import torch
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import get_model, setup_model_and_optimizer
ROOT=Path('/home/ksong37/cis6200')
sys.path.insert(0,str(ROOT/'scripts/loss_budget'))
from common import evaluate, write, sha, reference_fft
c=GlobalConfig.consume_global_config(); c.configure_distributed_args(); c.build_tokenizer(); c.iteration=4051
initialize_megatron(global_config=c); torch.set_num_threads(4)
name=Path(c.save).name
folder=ROOT/f'checkpoints/loss-budget-v1/{name}'
path=folder/'global_step4051/mp_rank_00_model_states.pt'
saved=torch.load(path,map_location='cpu',weights_only=False)
panel=json.loads((ROOT/'data/loss-budget-v1/panels.json').read_text())['validation'][:3]
expected=json.loads((ROOT/f'reports/loss-budget-v1/{name}.json').read_text())['history'][-1]['evaluation']['validation']['records'][:3]
report={'branch':name,'checkpoint_sha256':sha(path),'torch':torch.__version__,'cuda':torch.version.cuda,'variants':{},'expected_records':expected}
sink=open(os.devnull,'w')
models={}
with contextlib.redirect_stdout(sink):
 for variant,assign in [('bare_assign',True)]:
  m=get_model(global_config=c,use_cache=False)
  # copy preserves construction dtypes, included only as a diagnostic control
  m.load_state_dict(saved['module'],strict=True,assign=assign);m=m.cuda().eval()
  models[variant]=m
  report['variants'][variant]={'evaluation':evaluate(m,panel),'parameter_dtypes':{n:str(p.dtype) for n,p in m.named_parameters()},'buffer_dtypes':{n:str(b.dtype) for n,b in m.named_buffers()}}
 c.load=None;c.iteration=0;c.no_load_optim=False;c.no_load_rng=True
 engine,_,_=setup_model_and_optimizer(global_config=c,use_cache=False,iteration=0)
 engine.load_checkpoint(str(folder),tag="global_step4051",load_module_strict=True,load_optimizer_states=True,load_lr_scheduler_states=False)
 models['engine']=engine
 report['variants']['engine']={'evaluation':evaluate(engine,panel),'parameter_dtypes':{n:str(p.dtype) for n,p in engine.module.named_parameters()},'buffer_dtypes':{n:str(b.dtype) for n,b in engine.module.named_buffers()}}
 report['variants']['engine_module']={'evaluation':evaluate(engine.module,panel)}
 write(ROOT/f'reports/checkpoint-audit-v1/{name}-diagnosis-partial.json',report)
 report['original_engine_layout']={n:{'stride':list(p.data.stride()),'offset':p.data.storage_offset(),'alignment256':p.data_ptr()%256,'bare_alignment256':dict(models['bare_assign'].named_parameters())[n].data_ptr()%256} for n,p in engine.module.named_parameters()}
 for p in engine.module.parameters():p.data=p.detach().clone()
 report['variants']['engine_cloned_parameters']={'evaluation':evaluate(engine,panel)}
 for variant,record in report['variants'].items():
  record['expected_mean_nll_differences']=[a['nll_sum']/a['tokens']-b['nll_sum']/b['tokens'] for a,b in zip(record['evaluation']['records'],expected)]
 report['parameter_comparison']={n:{'dtype':str(p.dtype),'equal_saved':torch.equal(p.cpu(),saved['module'][n]),'stride':list(p.data.stride()),'offset':p.data.storage_offset(),'alignment256':p.data_ptr()%256,'bare_alignment256':dict(models['bare_assign'].named_parameters())[n].data_ptr()%256} for n,p in engine.module.named_parameters()}
 report['buffer_comparison']={n:{'saved_dtype':str(saved['module'][n].dtype),'engine_dtype':str(b.dtype),'equal_saved':torch.equal(b.cpu(),saved['module'][n]),'bare_equal_engine':torch.equal(models['bare_assign'].state_dict()[n].cpu(),b.cpu())} for n,b in engine.module.named_buffers() if n in saved['module']}
write(ROOT/f'reports/checkpoint-audit-v1/{name}-diagnosis.json',report)
print('DIAGNOSIS',name,{k:v['expected_mean_nll_differences'] for k,v in report['variants'].items()},flush=True)
torch.distributed.destroy_process_group()
