"""Observe all initialization values, fixed-input coordinates and actual gradients."""
from pathlib import Path
import os,json,hashlib,contextlib
import torch,numpy as np
VARIANTS=['baseline','zero','poison','poison-zero','noclip-zero','fp32-zero','sdpa-zero','native-fp32-zero','untied-random','untied-zero','untied-zero-cold33-fa2']
VARIANTS.append('untied-zero-cold33-fa2-v2')
STEP=0;PARAMS={};PROBES=[];GRADS=[];HANDLES=[];INITIAL={};ACTIVE=False
ROOT=Path(__file__).resolve().parents[2]
def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def stats(t):
 x=t.detach().float();finite=bool(x.isfinite().all())
 return {'shape':list(x.shape),'dtype':str(t.dtype),'finite':finite,'mean_abs':float(x.abs().mean()) if finite else None,'std':float(x.std(unbiased=False)) if finite else None,'max_abs':float(x.abs().max()) if finite else None,'nonzero':int(x.count_nonzero())}
def digest(model):
 h=hashlib.sha256()
 for n,p in model.state_dict().items():h.update(n.encode());h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def install(variant,c,trial,ph):
 import savanna.training as training
 original=training.get_model
 if variant=='native-fp32-zero':
  import deepspeed
  initialize=deepspeed.initialize
  def explicit_fp32_initialize(*args,**kwargs):
   kwargs.pop('args',None);config=c.deepspeed_config
   config['bf16']={'enabled':False};config['fp16']={'enabled':False}
   kwargs['config']=config
   return initialize(*args,**kwargs)
  deepspeed.initialize=explicit_fp32_initialize
 if variant=='noclip-zero':c.gradient_clipping=0.
 def get_model(*args,**kwargs):
  empty=torch.empty
  def poisoned(*a,**kw):
   t=empty(*a,**kw)
   if t.is_floating_point():t.fill_(float('nan'))
   return t
  if variant.startswith('poison'):torch.empty=poisoned
  try:model=original(*args,**kwargs)
  finally:torch.empty=empty
  if variant=='native-fp32-zero':
   # Rebuild outside the BF16 engine, then restore exactly the same quantized initial values.
   with torch.no_grad():
    for n,p in model.named_parameters():
     if n.endswith('.conv_bias'):p.zero_()
   initial={n:x.detach().cpu().clone() for n,x in model.state_dict().items()}
   del model
   c.precision='fp32';c.bf16={'enabled':False};c.fp16={'enabled':False}
   model=original(*args,**kwargs);model.load_state_dict(initial,strict=True)
   assert all(p.dtype==torch.float32 and torch.equal(p.detach().cpu(),initial[n].float()) for n,p in model.named_parameters())
  before={n:stats(p) for n,p in model.named_parameters()}
  if variant.startswith('untied') or variant in ['zero','poison-zero','noclip-zero','fp32-zero','sdpa-zero','native-fp32-zero','untied-random','untied-zero','untied-zero-cold33-fa2']:
   with torch.no_grad():
    for n,p in model.named_parameters():
     if n.endswith('.conv_bias'):p.zero_()
  if variant.startswith('untied'):
   import mup,copy,math
   embedding=dict(model.named_parameters())['sequential.0.word_embeddings.weight']
   output=mup.MuReadout(c.hidden_size,512,bias=False,readout_zero_init=True,device=embedding.device,dtype=embedding.dtype)
   output.weight.infshape=copy.deepcopy(embedding.infshape)
   output.weight.model_parallel=True
   if variant=='untied-random':
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
     torch.manual_seed(c.seed+11117);torch.nn.init.normal_(output.weight,std=math.sqrt(2/(5*224)))
   model.sequential[-1]=output
   c.no_weight_tying=True
  after={n:stats(p) for n,p in model.named_parameters()}
  write(trial/'initialization.json',{'variant':variant,'before':before,'after':after,'parameter_buffer_sha256':digest(model),'protocol_sha256':ph,'nonfinite_after':[n for n,x in after.items() if not x['finite']]})
  if variant.startswith('poison'):
   torch.distributed.destroy_process_group();raise SystemExit(0)
  assert all(x['finite'] for x in after.values())
  return model
 training.get_model=get_model

def begin(engine,c,trial,ph):
 global RAW,MANUAL_NORM,TRIAL,PROTOCOL
 TRIAL=trial;PROTOCOL=ph
 MANUAL_NORM=None
 write(trial/'engine-dtypes.json',{'parameters':{n:str(p.dtype) for n,p in engine.module.named_parameters()},'bf16_enabled':engine.bfloat16_enabled(),'clipping':engine.gradient_clipping(),'optimizer_class':type(engine.optimizer).__name__})
 if os.environ['MUP_AUDIT_VARIANT']=='native-fp32-zero':assert all(p.dtype==torch.float32 for p in engine.module.parameters())
 data=np.memmap(ROOT/'data/gtdb-study-v1/train-5m.bin',dtype=np.uint8,mode='r').reshape((-1,4097))
 RAW=torch.tensor(np.array(data[0],dtype=np.int64)[None,:-1],device='cuda')
 if os.environ['MUP_AUDIT_VARIANT'] in ['fp32-zero','sdpa-zero','native-fp32-zero','untied-random','untied-zero']:
  import types
  from torch.nn.attention import sdpa_kernel,SDPBackend
  def attention(self,qkv,causal=None,cu_seqlens=None,max_seqlen=None):
   packed=qkv.ndim==4
   if packed:
    lengths=cu_seqlens[1:]-cu_seqlens[:-1];assert bool((lengths==max_seqlen).all())
    qkv=qkv.reshape(len(lengths),max_seqlen,*qkv.shape[1:])
   assert qkv.ndim==5
   q,k,v=qkv.unbind(dim=2)
   with sdpa_kernel(SDPBackend.MATH):
    out=torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),dropout_p=0.,is_causal=self.causal if causal is None else causal,scale=self.softmax_scale)
   out=out.transpose(1,2).contiguous()
   return out.flatten(0,1) if packed else out
  for m in engine.module.modules():
   if m.__class__.__name__=='FlashSelfAttention':m.forward=types.MethodType(attention,m)
 if os.environ['MUP_AUDIT_VARIANT']=='fp32-zero':
  # Start from identical BF16-quantized parameter values, then change arithmetic and update storage.
  names={n:p.detach().float().clone() for n,p in engine.module.named_parameters()}
  engine.module.float()
  assert all(torch.equal(p,names[n]) for n,p in engine.module.named_parameters())
  import adapter
  from deepspeed.ops.adam import FusedAdam
  import savanna.training as training
  raw=training.get_params_for_weight_decay_optimization(engine.module,c)
  for g in raw:g['params']=[p for p in g['params'] if p.requires_grad];g.setdefault('weight_decay',c.weight_decay)
  groups=adapter.groups_for_muadamw([g for g in raw if g['params']],c.lr)
  engine.optimizer=FusedAdam(groups,lr=c.lr,betas=(.9,.95),eps=1e-8,weight_decay=.1,adam_w_mode=True)
  write(trial/'precision-control.json',{'same_initial_quantized_parameter_values':True,'changes':['BF16 model and weight copies to FP32','manual equivalent8-microbatch CE accumulation','FA2 to SDPA math with same1/32 attention scale'],'not_a_bitwise_native_execution':True})
 for n,m in engine.module.named_modules():
  # Every block, and its projections/operators/norms, plus output.
  parts=n.split('.')
  if n=='' or (len(parts)>=2 and parts[0]=='sequential' and ((len(parts)==2) or n.endswith(('.mixer','.mlp','.dense_projection','.dense','.input_layernorm','.pre_mlp_layernorm')))):
   def capture(mod,args,out,name=n):
    if not ACTIVE:return
    x=out[0] if isinstance(out,(tuple,list)) else out
    if not isinstance(x,torch.Tensor) or not x.is_floating_point():return
    head=x.detach().float().reshape(-1,x.shape[-1])[:256].cpu()
    if STEP==0:INITIAL[name]=head
    delta=float((head-INITIAL[name]).square().mean().sqrt()) if name in INITIAL else None
    PROBES.append({'step':STEP,'module':name or 'logits','delta_from_init_rms':delta,**stats(x)})
   HANDLES.append(m.register_forward_hook(capture))
 for n,p in engine.module.named_parameters():
  def grad_hook(g,name=n):
   GRADS.append({'step':STEP,'parameter':name,**stats(g)});return g
  HANDLES.append(p.register_hook(grad_hook))
 probe(engine,0)

def probe(engine,step):
 global ACTIVE,STEP
 STEP=step;ACTIVE=True
 try:
  with torch.no_grad():engine.module((RAW,torch.arange(RAW.shape[-1],device='cuda')[None,:],None))
 finally:ACTIVE=False
 write(TRIAL/'fixed-probes.json',{'samples':PROBES,'protocol_sha256':PROTOCOL})

def finish(trial,ph):
 write(trial/'fixed-probes.json',{'samples':PROBES,'protocol_sha256':ph})
 write(trial/'gradients.json',{'samples':GRADS,'protocol_sha256':ph})
 for h in HANDLES:h.remove()

def train_step(c,timers,iterator,engine,optimizer,*rest):
 global MANUAL_NORM
 if os.environ['MUP_AUDIT_VARIANT']!='fp32-zero':
  import savanna.training as training
  return training.train_step(c,timers,iterator,engine,optimizer,*rest)
 engine.optimizer.zero_grad();loss=0.
 for _ in range(8):
  text=next(iterator)['text'].to('cuda');x=engine.module((text[:,:-1],torch.arange(text.shape[1]-1,device='cuda')[None,:],None))
  if isinstance(x,(tuple,list)):x=x[0]
  ce=torch.nn.functional.cross_entropy(x.float().reshape(-1,x.shape[-1]),text[:,1:].reshape(-1));(ce/8).backward();loss+=float(ce.detach())/8
 MANUAL_NORM=float(torch.nn.utils.clip_grad_norm_(engine.module.parameters(),1.))
 assert MANUAL_NORM>0.,"FP32 control produced no gradients"
 engine.optimizer.step()
 return {'lm_loss':torch.tensor(loss,device='cuda')},0

def norm(engine):
 if os.environ['MUP_AUDIT_VARIANT']=='fp32-zero':return MANUAL_NORM
 value=engine.get_global_grad_norm()
 return value if value is not None else 0.
