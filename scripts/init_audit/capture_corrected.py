"""Observe native initialization; stop before receipts, logging or optimizer updates."""
import hashlib,importlib.util,json,os,pathlib
import torch
ROOT=pathlib.Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/gtdb-initialization-audit-v1'
REPORT.mkdir(parents=True,exist_ok=True)
label=os.environ['CIS6200_INIT_AUDIT_LABEL']
spec=importlib.util.spec_from_file_location('registered_100m_runner',ROOT/os.environ.get('CIS6200_INIT_AUDIT_RUNNER','scripts/gtdb_100m/run.py'))
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
if hasattr(runner,"runner"):runner=runner.runner
runner.OUT=REPORT/'scratch'/label;runner.OUT.mkdir(parents=True,exist_ok=True)
for name in ['run-protocol.json','dataset.json']:
 (runner.OUT/name).write_bytes((ROOT/'reports/gtdb-100m-v1'/name).read_bytes())
original_digest=runner.helpers.parameter_digest
engine_holder={}
original_setup=runner.setup_model_and_optimizer
def setup(*args,**kwargs):
 config=kwargs['global_config'];config.save=str(REPORT/'unused-checkpoints'/label)
 result=original_setup(*args,**kwargs);engine_holder['engine']=result[0]
 return result
runner.setup_model_and_optimizer=setup
class Captured(Exception):pass

def tensor_hashes(items):
 result={}
 for name,value in items:
  t=value.detach().cpu().contiguous()
  result[name]={'dtype':str(t.dtype),'shape':list(t.shape),'sha256':hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()}
 return result

def capture(module):
 if not engine_holder:return original_digest(module)
 digest=original_digest(module)
 params=dict(module.named_parameters(remove_duplicate=False));buffers=dict(module.named_buffers(remove_duplicate=False))
 state={n:t.detach().cpu().clone() for n,t in module.state_dict().items()}
 torch.save({'state':state,'parameter_names':list(params),'buffer_names':list(buffers)},REPORT/(label+'.pt'))
 record={'label':label,'combined_digest':digest,'parameters':tensor_hashes(params.items()),'buffers':tensor_hashes(buffers.items()),'state':tensor_hashes(state.items()),'torch_seed':torch.initial_seed(),'cuda_seed':torch.cuda.initial_seed(),'visible_gpu':os.environ['CUDA_VISIBLE_DEVICES'],'optimizer_updates':runner.helpers.counters(engine_holder['engine']),'capture_source_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()}
 assert not record['optimizer_updates'] or all(x==0 for x in record['optimizer_updates'])
 (REPORT/(label+'.json')).write_text(json.dumps(record,indent=2)+'\n')
 print('INITIALIZATION_CAPTURED',label,digest,flush=True)
 raise Captured()
runner.helpers.parameter_digest=capture
try:runner.main()
except Captured:
 if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
