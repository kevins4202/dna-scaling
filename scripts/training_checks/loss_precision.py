import json,sys,os
from pathlib import Path
import torch
import torch.nn.functional as F
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import get_model
import savanna.model.operators.hyena.hyena as hyena
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare import ROOT,OUT,sha,write
c=GlobalConfig.consume_global_config();c.configure_distributed_args();c.build_tokenizer();c.debug_print=False
initialize_megatron(global_config=c);torch.set_num_threads(4)
size=Path(c.save).name
source=os.environ.get('CIS6200_CHECK_SOURCE','original')
assert source in ['original','tiny']
checkpoint=ROOT/(f'checkpoints/{size}/global_step3051/mp_rank_00_model_states.pt' if source=='original' else f'checkpoints/training-checks-v1/{size}/final.pt')
state=torch.load(checkpoint,map_location='cpu',weights_only=False)
original_fft=hyena.fftconv_func

def fft64(u,k,D,dropout_mask,gelu=True,k_rev=None,bidirectional=False):
 assert not bidirectional and k_rev is None and dropout_mask is None
 n=u.shape[-1]
 with torch.autocast('cuda',enabled=False):
  kf=torch.fft.rfft(k.double(),n=2*n)/(2*n)
  if u.ndim>3:kf=kf.unsqueeze(1)
  y=torch.fft.irfft(torch.fft.rfft(u.double(),n=2*n)*kf,n=2*n,norm='forward')[...,:n]
  z=y+u.double()*D.double().unsqueeze(-1)
  if gelu:z=F.gelu(z)
  return z.to(u.dtype)
if source=='original':
 rows=json.loads((ROOT/'reports/training-audit-v1/validation-panel.json').read_text())
else:
 panel=json.loads((OUT/'tiny-panel.json').read_text());rows=[dict(r,id=f'{split}-{i}',split=split) for split,rs in panel.items() for i,r in enumerate(rs)]
result={}
for mode in ['bf16_fft32','bf16_fft64']:
 hyena.fftconv_func=original_fft if mode.endswith('fft32') else fft64
 model=get_model(global_config=c,use_cache=False);model.load_state_dict(state['module'],strict=True);model=model.cuda().to(torch.bfloat16).eval()
 metrics=[]
 with torch.no_grad():
  for row in rows:
   chars=list(row['text'].upper().encode());raw=torch.tensor([chars+[0]*(4097-len(chars))],device='cuda');x=raw[:,:-1];y=raw[:,1:]
   z=model((x,torch.arange(4096,device='cuda')[None,:],None));z=z if isinstance(z,torch.Tensor) else z[0]
   end=len(chars)-1 if source=='original' else len(chars)
   n=F.cross_entropy(z.float().reshape(-1,z.shape[-1]),y.reshape(-1),reduction='none')[:end]
   assert torch.isfinite(n).all();metrics.append({'id':row['id'],'split':row.get('split','validation'),'ordinary_nll':float(n.mean()),'accuracy':float((z.argmax(-1)[:,:end]==y[:,:end]).float().mean())})
 result[mode]={'per_record':metrics,'mean_ordinary_nll':sum(x['ordinary_nll'] for x in metrics)/len(metrics)}
 print('PRECISION_LOSS',size,mode,result[mode]['mean_ordinary_nll'],flush=True)
write(OUT/f'precision-loss-{source}-{size}.json',{'model':size,'results':result,'supplement_protocol_sha256':sha(OUT/'loss-precision-protocol.json'),'checkpoint_sha256':sha(checkpoint)})
torch.distributed.destroy_process_group()
