import contextlib,json,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import setup_model_and_optimizer,train_step
from savanna.utils import Timers
from savanna.profiler import EmptyProfiler
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare import ROOT,OUT,sha,write
c=GlobalConfig.consume_global_config();c.configure_distributed_args();c.build_tokenizer();c.iteration=0
initialize_megatron(global_config=c);torch.set_num_threads(4)
size=Path(c.save).name
assert c.load is None and c.train_iters==400 and c.gradient_accumulation_steps==2
model,optimizer,scheduler=setup_model_and_optimizer(global_config=c,use_cache=False)
panel=json.loads((OUT/'tiny-panel.json').read_text())
batches={k:[torch.tensor([list(r['text'].encode())+[0]],dtype=torch.long) for r in v] for k,v in panel.items()}
def iterator():
 while True:
  for r in batches['fit']:yield {'text':r.clone()}
def evaluate():
 model.eval();result={}
 with torch.no_grad():
  for split,rows in batches.items():
   values=[]
   for raw in rows:
    raw=raw.cuda();x=raw[:,:-1].clone();x[(x>=97)&(x<=122)]-=32
    y=raw[:,1:].clone();low=(y>=97)&(y<=122);y[low]-=32
    pos=torch.arange(4096,device='cuda')[None,:]
    z=model((x,pos,None));z=z if isinstance(z,torch.Tensor) else z[0]
    nll=F.cross_entropy(z.float().reshape(-1,z.shape[-1]),y.reshape(-1),reduction='none').reshape_as(y)
    assert torch.isfinite(nll).all()
    values.append({'ordinary_nll':float(nll.mean()),'weighted_nll':float((nll*torch.where(low,.1,1.)).mean()),'accuracy':float((z.argmax(-1)==y).float().mean())})
   result[split]={k:sum(v[k] for v in values)/len(values) for k in values[0]}
 model.train();return result
history=[];start=time.monotonic()
def record(step):
 r={'step':step,'seconds':time.monotonic()-start,'evaluation':evaluate()};history.append(r)
 write(OUT/f'tiny-{size}-progress.json',{'model':size,'history':history})
 print('TINY_EVAL',size,json.dumps(r),flush=True)
record(0);data=iterator();timers=Timers(use_wandb=False,tensorboard_writer=None);profiler=EmptyProfiler()
for step in range(1,401):
 c.iteration=step
 losses,skipped=train_step(c,timers,data,model,optimizer,scheduler,None,profiler)
 assert skipped==0 and torch.isfinite(losses['lm_loss'])
 if step in [10,25,50,100,200,400]:record(step)
path=ROOT/f'checkpoints/training-checks-v1/{size}/final.pt';path.parent.mkdir(parents=True,exist_ok=True)
assert not path.exists()
torch.save({'module':model.module.state_dict(),'steps':400,'protocol_sha256':sha(OUT/'protocol.json')},path)
result={'model':size,'initialization':'fresh, seed6200','upstream_training_functions':['setup_model_and_optimizer','train_step','forward_step','backward_step'],'history':history,'steps':400,'final_checkpoint_sha256':sha(path),'sanity_target_met':history[-1]['evaluation']['fit']['ordinary_nll']<.3,'original_checkpoint_sha256_after':sha(ROOT/f'checkpoints/{size}/global_step3051/mp_rank_00_model_states.pt'),'protocol_sha256':sha(OUT/'protocol.json')}
write(OUT/f'tiny-{size}.json',result);print('TINY_COMPLETE',size,result['sanity_target_met'],flush=True)
torch.distributed.destroy_process_group()
