import contextlib
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import savanna.model.operators.hyena.hyena as hyena
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/loss-budget-v1'
DATA=ROOT/'data/loss-budget-v1'
STEPS=[0,250,500,1000]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,r):
 p.parent.mkdir(parents=True,exist_ok=True)
 temporary=p.with_name(p.name+'.tmp');temporary.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');temporary.replace(p)
def group(r):return r['source_shard']+'::'+str(r['source_row'])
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
@contextlib.contextmanager
def reference_fft():
 original=hyena.fftconv_func
 hyena.fftconv_func=fft64
 try:yield
 finally:hyena.fftconv_func=original

def evaluate(model,panel):
 model.eval();results=[]
 with torch.no_grad(),reference_fft():
  for row in panel:
   chars=list(row['text'].encode('ascii'));length=len(chars)-1
   assert 0<length<=4095
   raw=torch.tensor([chars+[1]*(4097-len(chars))],device='cuda')
   x=raw[:,:-1].clone();x[(x>=97)&(x<=122)]-=32
   target=raw[:,1:].clone();lower=(target>=97)&(target<=122);target[lower]-=32
   output=model((x,torch.arange(4096,device='cuda')[None,:],None))
   z=output if isinstance(output,torch.Tensor) else output[0]
   nll=F.cross_entropy(z.float().reshape(-1,z.shape[-1]),target.reshape(-1),reduction='none')[:length]
   assert torch.isfinite(nll).all()
   weights=torch.where(lower[0,:length],.1,1.)
   results.append({'id':row['id'],'category':row['category'],'group':group(row),'tokens':length,'nll_sum':float(nll.double().sum()),'weighted_nll_sum':float((nll*weights).double().sum()),'correct':int((z[0,:length].argmax(-1)==target[0,:length]).sum())})
 model.train()
 total=sum(r['tokens'] for r in results)
 return {'tokens':total,'ordinary_nll':sum(r['nll_sum'] for r in results)/total,'weighted_nll':sum(r['weighted_nll_sum'] for r in results)/total,'accuracy':sum(r['correct'] for r in results)/total,'records':results}
