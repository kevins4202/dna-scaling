"""Capture untouched native initialization before any records or optimizer updates."""
import hashlib,importlib.util,json,os,pathlib,torch
ROOT=pathlib.Path(__file__).resolve().parents[2];REPORT=ROOT/'reports/gtdb-5m-init-recovery-v1';REPORT.mkdir(parents=True,exist_ok=True)
label=os.environ['GTDB5M_CAPTURE_LABEL']
spec=importlib.util.spec_from_file_location('registered_5m_factorial',ROOT/'scripts/gtdb_lr_wd/run.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
runner.OUT=REPORT/'scratch'/label;runner.OUT.mkdir(parents=True,exist_ok=True)
for name in ['run-protocol.json','dataset.json','control.json']:(runner.OUT/name).write_bytes((ROOT/'reports/gtdb-5m-lr-wd-v1'/name).read_bytes())
original_digest=runner.helpers.parameter_digest;original_setup=runner.setup_model_and_optimizer;holder={}
def setup(*a,**kw):
 kw['global_config'].save=str(REPORT/'unused-checkpoints'/label);result=original_setup(*a,**kw);holder['engine']=result[0];return result
runner.setup_model_and_optimizer=setup
class Captured(Exception):pass
def capture(module):
 state={n:t.detach().cpu().clone() for n,t in module.state_dict().items()};digest=original_digest(module)
 steps=runner.helpers.counters(holder['engine']);assert not steps or all(x==0 for x in steps)
 torch.save({'state':state,'parameter_names':list(dict(module.named_parameters(remove_duplicate=False))),'buffer_names':list(dict(module.named_buffers(remove_duplicate=False)))},REPORT/(label+'.pt'))
 meta={'label':label,'digest':digest,'optimizer_steps':steps,'physical_gpu':os.environ['CUDA_VISIBLE_DEVICES'],'state':{n:{'dtype':str(t.dtype),'shape':list(t.shape),'sha256':hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()} for n,t in state.items()}}
 (REPORT/(label+'.json')).write_text(json.dumps(meta,indent=2)+'\n');print('CAPTURED',label,digest,flush=True);raise Captured()
runner.helpers.parameter_digest=capture
try:runner.main()
except Captured:
 if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
