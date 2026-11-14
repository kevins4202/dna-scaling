import contextlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import setup_model_and_optimizer,train_step
from savanna.checkpointing import save_ds_checkpoint
from savanna.utils import Timers
from savanna.profiler import EmptyProfiler
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import ROOT,OUT,DATA,STEPS,sha,write,evaluate

def main():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7'
 c=GlobalConfig.consume_global_config();c.configure_distributed_args();c.build_tokenizer();c.iteration=3051
 initialize_megatron(global_config=c);torch.set_num_threads(4)
 name=Path(c.save).name;size,rate=name.split('-');assert size in ['5m','100m'] and rate in ['low','high']
 protocol=json.loads((OUT/'protocol.json').read_text());protocol_sha=sha(OUT/'protocol.json')
 for p in [DATA/'panels.json',DATA/'continuation-stream.npy',ROOT/f'configs/loss-budget-v1/{name}.yml']:
  assert sha(p)==protocol['inputs_sha256'][str(p.relative_to(ROOT))]
 progress_path=OUT/f'{name}-progress.json';progress=json.loads(progress_path.read_text()) if progress_path.exists() else {'branch':name,'history':[],'training':[],'protocol_sha256':protocol_sha}
 assert progress['protocol_sha256']==protocol_sha
 completed=[]
 for s in [250,500,1000]:
  p=OUT/f'{name}-step{s}-checkpoint.json'
  if p.exists():
   receipt=json.loads(p.read_text());assert receipt['protocol_sha256']==protocol_sha
   for n,h in receipt['files_sha256'].items():assert sha(ROOT/n)==h,n
   completed.append(s)
 resume=max(completed,default=0)
 if resume:
  c.load=c.save;c.iteration=3051+resume
 model,optimizer,scheduler=setup_model_and_optimizer(global_config=c,use_cache=False,iteration=3051+resume)
 assert c.iteration==3051+resume
 if not resume:
  source=torch.load(ROOT/f'checkpoints/{size}/global_step3051/mp_rank_00_model_states.pt',map_location='cpu',weights_only=False)
  assert all(torch.equal(v.detach().cpu(),source['module'][k].to(v.dtype)) for k,v in model.module.state_dict().items() if k in dict(model.module.named_parameters()))
  del source
 model.lr_scheduler=None
 assert model.optimizer is not None and c.gradient_accumulation_steps==8 and c.train_micro_batch_size_per_gpu==1
 panels=json.loads((DATA/'panels.json').read_text());stream=np.load(DATA/'continuation-stream.npy',mmap_mode='r')
 def batches(start):
  for sample in range(start*8,8000):yield {'text':torch.from_numpy(np.array(stream[sample*4096:sample*4096+4097],dtype=np.int64))[None,:]}
 data=batches(resume);timers=Timers(use_wandb=False,tensorboard_writer=None);profiler=EmptyProfiler();start=time.monotonic()
 sink=open(os.devnull,'w')
 def record(step):
  with contextlib.redirect_stdout(sink):result={split:evaluate(model,panel) for split,panel in panels.items()}
  item={'step':step,'extra_tokens':step*32768,'total_tokens':99975168+step*32768,'seconds_since_process_start':time.monotonic()-start,'evaluation':result}
  progress['history']=[x for x in progress['history'] if x['step']!=step]+[item];progress['history'].sort(key=lambda x:x['step'])
  write(progress_path,progress)
  print('BUDGET_EVAL',name,step,{k:v['ordinary_nll'] for k,v in result.items()},flush=True)
 if not progress['history']:record(0)
 progress['training']=[x for x in progress['training'] if x['step']<=resume]
 for step in range(resume+1,1001):
  c.iteration=3051+step
  lr=.00006 if rate=='low' else .00006+(.0003-.00006)*min(step/100,1.)
  for pg in model.optimizer.param_groups:pg['lr']=lr
  assert model.lr_scheduler is None
  with contextlib.redirect_stdout(sink):losses,skipped=train_step(c,timers,data,model,optimizer,scheduler,None,profiler)
  assert skipped==0 and torch.isfinite(losses['lm_loss'])
  assert all(abs(pg['lr']-lr)<1e-12 for pg in model.optimizer.param_groups)
  if step%25==0:
   progress['training'].append({'step':step,'lr':lr,'weighted_batch_loss':float(losses['lm_loss']),'seconds_since_process_start':time.monotonic()-start});write(progress_path,progress)
   print('BUDGET_TRAIN',name,step,lr,float(losses['lm_loss']),flush=True)
  if step in STEPS:
   record(step)
   with contextlib.redirect_stdout(sink):save_ds_checkpoint(3051+step,model,c)
   folder=ROOT/f'checkpoints/loss-budget-v1/{name}/global_step{3051+step}'
   files=list(folder.glob('*.pt'));assert len(files)>=2
   write(OUT/f'{name}-step{step}-checkpoint.json',{'step':step,'protocol_sha256':protocol_sha,'files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}})
 assert len(progress['history'])==4
 result=dict(progress,steps=1000,optimizer_state_restored=True,original_checkpoint_sha256_after=sha(ROOT/f'checkpoints/{size}/global_step3051/mp_rank_00_model_states.pt'))
 assert result['original_checkpoint_sha256_after']==protocol['inputs_sha256'][f'checkpoints/{size}/global_step3051/mp_rank_00_model_states.pt']
 write(OUT/f'{name}.json',result);print('BUDGET_COMPLETE',name,flush=True)
 sink.close();torch.distributed.destroy_process_group()
if __name__=='__main__':main()
