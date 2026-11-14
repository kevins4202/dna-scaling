import json,sys
from pathlib import Path
import torch
import torch.nn.functional as F
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import get_model
from savanna.model.operators.attention.flash import FlashSelfAttention
import savanna.model.operators.hyena.hyena as hyena
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare import ROOT,OUT,sha,write
c=GlobalConfig.consume_global_config();c.configure_distributed_args();c.build_tokenizer();c.debug_print=False
initialize_megatron(global_config=c);torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
size=Path(c.save).name
state=torch.load(ROOT/f'checkpoints/{size}/global_step3051/mp_rank_00_model_states.pt',map_location='cpu',weights_only=False)
original_fft=hyena.fftconv_func;original_attention=FlashSelfAttention.forward

def fft64(u,k,D,dropout_mask,gelu=True,k_rev=None,bidirectional=False):
 assert not bidirectional and k_rev is None and dropout_mask is None
 n=u.shape[-1];dt=u.dtype
 with torch.autocast('cuda',enabled=False):
  kf=torch.fft.rfft(k.double(),n=2*n)/(2*n)
  if u.ndim>3:kf=kf.unsqueeze(1)
  y=torch.fft.irfft(torch.fft.rfft(u.double(),n=2*n)*kf,n=2*n,norm='forward')[...,:n]
  z=y+u.double()*D.double().unsqueeze(-1)
  if gelu:z=F.gelu(z)
  return z.to(dt)

def sdpa(self,qkv,causal=None,cu_seqlens=None,max_seqlen=None):
 packed=cu_seqlens is not None
 if packed:
  assert cu_seqlens.numel()==2 and int(cu_seqlens[0])==0 and int(cu_seqlens[-1])==qkv.shape[0]
  qkv=qkv.unsqueeze(0)
 q,k,v=qkv.unbind(dim=2)
 z=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),dropout_p=0.,is_causal=self.causal if causal is None else causal,scale=self.softmax_scale)
 z=z.transpose(1,2)
 return z.squeeze(0) if packed else z
rows=json.loads((ROOT/'reports/training-audit-v1/validation-panel.json').read_text())
row=next(x for x in rows if len(x['text'])==4096)
tokens=torch.tensor([list(row['text'].upper().encode())],device='cuda')
modified=tokens.clone();modified[:,2048:]=tokens[:,2048:].flip(-1)
positions=torch.arange(4096,device='cuda')[None,:]
report=[]
for mode in ['bf16_fft32','bf16_fft64','fp32_sdpa_fft32','fp32_sdpa_fft64']:
 model=get_model(global_config=c,use_cache=False)
 model.load_state_dict(state['module'],strict=True)
 model=model.cuda().to(torch.bfloat16 if mode.startswith('bf16') else torch.float32).eval()
 hyena.fftconv_func=fft64 if mode.endswith('fft64') else original_fft
 FlashSelfAttention.forward=sdpa if mode.startswith('fp32') else original_attention
 captured={};handles=[]
 def hook(name):
  def fn(m,inp,out):
   z=out[0] if isinstance(out,tuple) else out
   if isinstance(z,torch.Tensor) and z.ndim==3 and z.shape[1]==4096:captured[name]=z[:,:2048].float().cpu()
  return fn
 for name,m in model.named_modules():
  if m.__class__.__name__ in ['ParallelBlock','ParallelHyenaOperator']:handles.append(m.register_forward_hook(hook(name)))
 with torch.no_grad():
  z=model((tokens,positions,None));a=(z if isinstance(z,torch.Tensor) else z[0]).float();first=captured.copy();captured.clear()
  z=model((modified,positions,None));b=(z if isinstance(z,torch.Tensor) else z[0]).float()
  diff=(a[:,:2048].softmax(-1)-b[:,:2048].softmax(-1)).abs().sum(-1)
  target=tokens[:,1:2048]
  na=F.cross_entropy(a[:,:2047].reshape(-1,a.shape[-1]),target.reshape(-1))
  nb=F.cross_entropy(b[:,:2047].reshape(-1,b.shape[-1]),target.reshape(-1))
  layers=[{'module':n,'prefix_max_abs':float((first[n]-v).abs().max())} for n,v in captured.items()]
  result={'mode':mode,'prefix_logit_max_abs':float((a[:,:2048]-b[:,:2048]).abs().max()),'prefix_probability_l1_mean':float(diff.mean()),'prefix_probability_l1_max':float(diff.max()),'prefix_mean_nll_change':float(nb-na),'layers':layers}
  report.append(result);print('PRECISION_MODE',size,mode,result['prefix_probability_l1_mean'],flush=True)
 for h in handles:h.remove()
write(OUT/f'precision-{size}.json',{'model':size,'checkpoint_sha256':sha(ROOT/f'checkpoints/{size}/global_step3051/mp_rank_00_model_states.pt'),'panel_id':row['id'],'results':report,'note':'Process-local diagnostic precision/operator changes only; converted from stored BF16 weights, not recovered original FP32 master weights.'})
torch.distributed.destroy_process_group()
