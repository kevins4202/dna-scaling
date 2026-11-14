"""Fresh deterministic training, explicit warmup/cosine, and independent strict replay."""
import contextlib,os,sys,time
from pathlib import Path
import numpy as np
import torch
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import setup_model_and_optimizer,train_step
from savanna.checkpointing import save_ds_checkpoint,load_checkpoint
from savanna.utils import Timers
from savanna.profiler import EmptyProfiler
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
# Import the frozen numerical evaluator under a distinct module name.
import importlib.util
spec=importlib.util.spec_from_file_location('frozen_loss_evaluator',ROOT/'scripts/loss_budget/common.py');frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)

def parameter_digest(module):
 import hashlib
 h=hashlib.sha256()
 for n,t in module.state_dict().items():
  h.update(n.encode());h.update(str(t.dtype).encode());h.update(str(list(t.shape)).encode());h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def counters(engine):
 o=engine.optimizer.state_dict();steps=[float(x['step']) for x in o['base_optimizer_state']['state'].values() if 'step' in x]
 assert all(x.dtype==torch.float32 for x in o['single_partition_of_fp32_groups'])
 return steps

def main():
 guard();assert os.environ['CUDA_VISIBLE_DEVICES'] in [str(i) for i in range(8)]
 smoke=os.environ.get('CIS6200_SWEEP_SMOKE')=='1';verify=os.environ.get('CIS6200_SWEEP_VERIFY')=='1'
 c=GlobalConfig.consume_global_config();c.configure_distributed_args();c.build_tokenizer();c.iteration=0
 name=Path(c.save).name;size,label=name.split('-',1);peak=RATES[label];total=STEPS[size]
 assert c.load is None and c.gradient_accumulation_steps==8 and c.train_micro_batch_size_per_gpu==1
 assert c.train_iters==total and c.seq_length==4096
 out=ROOT/'reports/lr-sweep-smoke-v1' if smoke else OUT
 folder=ROOT/('checkpoints/lr-sweep-smoke-v1' if smoke else 'checkpoints/lr-sweep-v1')/name
 c.save=str(folder);c.load=None;c.log_dir=str(LOG/name);folder.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
 initialize_megatron(global_config=c);torch.set_num_threads(4)
 ph=sha(OUT/'protocol.json');sink=open(os.devnull,'w')
 with contextlib.redirect_stdout(sink):engine,optimizer,scheduler=setup_model_and_optimizer(global_config=c,use_cache=False,iteration=0)
 engine.lr_scheduler=None
 validation=read(ROOT/'data/loss-budget-v1/panels.json')['validation'];training=read(DATA/'training-panel.json')
 if smoke:validation=validation[:3];training=training[:3]
 progress_path=out/f'{name}-progress.json'
 progress=read(progress_path) if progress_path.exists() else {'trial':name,'size':size,'peak_lr':peak,'total_steps':2 if smoke else total,'protocol_sha256':ph,'history':[],'training':[]}
 assert progress['protocol_sha256']==ph
 checkpoints=[]
 for p in out.glob(f'{name}-step*-checkpoint.json'):
  r=read(p);assert r['protocol_sha256']==ph
  for n,h in r['files_sha256'].items():assert sha(ROOT/n)==h,n
  checkpoints.append(r['step'])
 resume=max(checkpoints,default=0)
 if resume:
  c.load=str(folder);c.iteration=resume
  with contextlib.redirect_stdout(sink):loaded=load_checkpoint(c,engine,optimizer,None,iteration=resume)
  assert loaded==resume
 else:
  digest=parameter_digest(engine.module)
  initial={'trial':name,'size':size,'fresh_seed':6200,'initial_parameter_buffer_sha256':digest,'protocol_sha256':ph}
  p=out/f'{name}-initial.json'
  if p.exists():assert read(p)==initial
  else:write(p,initial)
  for other in out.glob(f'{size}-*-initial.json'):assert read(other)['initial_parameter_buffer_sha256']==digest,'Initializations differ within size'
 def evaluation(step):
  with contextlib.redirect_stdout(sink):e={'validation':frozen.evaluate(engine,validation),'train_fixed':frozen.evaluate(engine,training)}
  item={'step':step,'processed_tokens':step*32768,'evaluation':e}
  progress['history']=[h for h in progress['history'] if h['step']!=step]+[item];progress['history'].sort(key=lambda h:h['step']);write(progress_path,progress)
  print('SWEEP_EVAL',name,step,{s:x['ordinary_nll'] for s,x in e.items()},flush=True)
  return e
 end=2 if smoke else total
 if verify:
  assert resume==end
  expected=next(h['evaluation']['validation'] for h in progress['history'] if h['step']==end)
  before=parameter_digest(engine.module);steps=counters(engine);assert steps and min(steps)==max(steps)==end
  def forbid(*args,**kwargs):raise RuntimeError('Optimizer updates forbidden in verification')
  engine.step=forbid;engine.optimizer.step=forbid
  with contextlib.redirect_stdout(sink):actual=frozen.evaluate(engine,validation)
  assert actual['tokens']==expected['tokens'] and len(actual['records'])==len(expected['records'])
  differences=[]
  for a,b in zip(actual['records'],expected['records']):
   for key in ['id','group','category','tokens']:assert a[key]==b[key]
   differences.append(abs(a['nll_sum']/a['tokens']-b['nll_sum']/b['tokens']))
  maximum=max(differences);assert maximum<1e-6,maximum
  assert before==parameter_digest(engine.module) and counters(engine)==steps
  receipt=out/f'{name}-step{end}-checkpoint.json';r=read(receipt)
  for n,h in r['files_sha256'].items():assert sha(ROOT/n)==h,n
  write(out/f'{name}-verification.json',{'trial':name,'complete':True,'strict_reload':True,'optimizer_managed_layout_preserved':True,'optimizer_step':end,'verification_optimizer_updates':0,'validation_records':len(validation),'max_record_mean_nll_difference':maximum,'limit':1e-6,'validation_nll':actual['ordinary_nll'],'checkpoint_receipt_sha256':sha(receipt),'protocol_sha256':ph})
  if not smoke:write(out/f'{name}-complete.json',{'trial':name,'complete':True,'steps':end,'processed_tokens':end*32768,'verification_sha256':sha(out/f'{name}-verification.json'),'progress_sha256':sha(progress_path),'protocol_sha256':ph})
  print('SWEEP_VERIFIED',name,end,maximum,flush=True)
 else:
  assert not (out/f'{name}-complete.json').exists(),'Completed trials are immutable'
  progress['history']=[h for h in progress['history'] if h['step']<=resume]
  progress['training']=[h for h in progress['training'] if h['step']<=resume]
  if not progress['history']:evaluation(0)
  stream=np.memmap(DATA/f'stream-{size}.bin',dtype=np.uint8,mode='r')
  def batches():
   for sample in range(resume*8,end*8):yield {'text':torch.from_numpy(np.array(stream[sample*4096:sample*4096+4097],dtype=np.int64))[None,:]}
  data=batches();timers=Timers(use_wandb=False,tensorboard_writer=None);profiler=EmptyProfiler();start=time.monotonic()
  for step in range(resume+1,end+1):
   c.iteration=step;lr=learning_rate(step,total,peak)
   for pg in engine.optimizer.param_groups:pg['lr']=lr
   assert engine.lr_scheduler is None
   with contextlib.redirect_stdout(sink):losses,skipped=train_step(c,timers,data,engine,optimizer,scheduler,None,profiler)
   assert skipped==0 and torch.isfinite(losses['lm_loss'])
   assert all(abs(pg['lr']-lr)<1e-12 for pg in engine.optimizer.param_groups)
   if step in [1,2,5,10] or step%25==0 or step==end:
    ss=counters(engine);assert ss and min(ss)==max(ss)==step
    progress['training'].append({'step':step,'processed_tokens':step*32768,'lr':lr,'weighted_batch_loss':float(losses['lm_loss']),'optimizer_step':step,'seconds_since_process_start':time.monotonic()-start});write(progress_path,progress)
    print('SWEEP_TRAIN',name,step,'lr',lr,'loss',float(losses['lm_loss']),flush=True)
   if step in EVAL[size] or step==end:evaluation(step)
   if step in EVAL[size] or step%2000==0 or step==end:
    with contextlib.redirect_stdout(sink):save_ds_checkpoint(step,engine,c)
    files=list((folder/f'global_step{step}').glob('*.pt'));assert len(files)>=2
    write(out/f'{name}-step{step}-checkpoint.json',{'step':step,'protocol_sha256':ph,'files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}})
  print('SWEEP_TRAINING_FINISHED',name,end,flush=True)
 sink.close();torch.distributed.destroy_process_group()
if __name__=='__main__':main()
