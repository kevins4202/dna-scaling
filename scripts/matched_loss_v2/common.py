import collections, contextlib, hashlib, json, math
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/matched-loss-v2'
DATA = ROOT / 'data/matched-loss-v2'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()

def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)

def guard():
 protocol=json.loads((OUT/'protocol.json').read_text())
 for name,digest in protocol['inputs_sha256'].items(): assert sha(ROOT/name)==digest,name
 return protocol

def tensors(row):
 chars=list(row['text'].encode('ascii'));length=len(chars)-1
 assert 0<length<=4095
 raw=torch.tensor([chars+[1]*(4097-len(chars))],device='cuda')
 x=raw[:,:-1].clone();x[(x>=97)&(x<=122)]-=32
 y=raw[:,1:].clone();lower=(y>=97)&(y<=122);y[lower]-=32
 return x,y,lower,length

def score(logits,y,lower,length):
 assert logits.shape[:2]==(1,4096) and logits.shape[-1]==512,logits.shape
 assert torch.isfinite(logits).all(),'Nonfinite logits, including padded positions'
 z=logits[0,:length].float();target=y[0,:length]
 nll=F.cross_entropy(z,target,reduction='none')
 independent=z.double().logsumexp(-1)-z.double().gather(-1,target[:,None]).squeeze(-1)
 difference=float((nll.double()-independent).abs().max())
 assert difference<2e-6,difference
 weights=torch.where(lower[0,:length],.1,1.)
 allowed=torch.tensor(list(b'ACGT'),device=z.device)
 canonical=(target[:,None]==allowed).any(-1)
 acgt=z[:,allowed].double().logsumexp(-1)-z.double().gather(-1,target[:,None]).squeeze(-1)
 return {'tokens':length,'nll_sum':float(nll.double().sum()),'weighted_nll_sum':float((nll*weights).double().sum()),'correct':int((z.argmax(-1)==target).sum()),'canonical_tokens':int(canonical.sum()),'canonical_full_vocab_nll_sum':float(nll[canonical].double().sum()),'acgt_conditional_nll_sum':float(acgt[canonical].sum()),'independent_ce_max_abs_difference':difference}

def aggregate(records):
 n=sum(r['tokens'] for r in records);c=sum(r['canonical_tokens'] for r in records)
 ordinary=sum(r['nll_sum'] for r in records)/n
 return {'record_count':len(records),'source_groups':len({r['group'] for r in records}),'tokens':n,'ordinary_nll':ordinary,'perplexity':math.exp(ordinary),'weighted_nll':sum(r['weighted_nll_sum'] for r in records)/n,'accuracy':sum(r['correct'] for r in records)/n,'canonical_tokens':c,'canonical_full_vocab_nll':sum(r['canonical_full_vocab_nll_sum'] for r in records)/c,'acgt_conditional_nll':sum(r['acgt_conditional_nll_sum'] for r in records)/c}

def fft64_small(u,k,D,dropout_mask,gelu=True,k_rev=None,bidirectional=False):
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
def fft_reference(kind):
 saved={name:getattr(torch.fft,name) for name in ('fft','ifft','rfft','irfft')}
 def promoted(fn):
  def call(x,*args,**kwargs):
   with torch.autocast('cuda',enabled=False):
    return fn(x.to(torch.complex128 if x.is_complex() else torch.float64),*args,**kwargs)
  return call
 for name,fn in saved.items():setattr(torch.fft,name,promoted(fn))
 try:yield
 finally:
  for name,fn in saved.items():setattr(torch.fft,name,fn)

@torch.no_grad()
def run_evaluation(name,model,forward,kind,checkpoint,load_evidence):
 protocol=guard();panels=json.loads((DATA/'panels.json').read_text())
 import os
 if os.environ.get('MATCHED_VERIFY')=='1':
  previous=json.loads((OUT/f'{name}.json').read_text());replay=[]
  with fft_reference(kind):
   for split,panel in panels.items():
    for i in (0,len(panel)//2,len(panel)-1):
     x,y,lower,length=tensors(panel[i]);record=score(forward(x),y,lower,length)
     old=previous['splits'][split]['records'][i]
     assert old['id']==panel[i]['id'] and old['tokens']==length
     difference=abs(record['nll_sum']-old['nll_sum'])/length
     assert difference<1e-6,difference
     replay.append({'split':split,'id':old['id'],'mean_nll_difference':difference})
  guard();write(OUT/f'{name}-verification.json',{'protocol_sha256':sha(OUT/'protocol.json'),'result_sha256':sha(OUT/f'{name}.json'),'strict_reload':load_evidence,'replay':replay})
  print('MATCHED_RELOAD_VERIFIED',name,replay,flush=True);return
 model.eval();results={};probes=[]
 chosen={}
 for row in panels['validation']:
  if len(row['text'])>=3072 and row['category'] not in chosen:chosen[row['category']]=row
 probe_ids={r['id'] for r in list(chosen.values())[:3]}
 with fft_reference(kind):
  for split,panel in panels.items():
   records=[]
   for i,row in enumerate(panel):
    x,y,lower,length=tensors(row);z=forward(x)
    record=dict(id=row['id'],group=row['source_shard']+'::'+str(row['source_row']),category=row['category'],**score(z,y,lower,length));records.append(record)
    if split=='validation' and row['id'] in probe_ids:
     repeat=forward(x.clone());exact=torch.equal(z,repeat);assert exact,'Nondeterministic exact replay'
     altered=x.clone();altered[:,2048:]=altered[:,2048:].flip(-1)
     changed=forward(altered);a=z[:,:2048].float().softmax(-1);b=changed[:,:2048].float().softmax(-1)
     probes.append({'id':row['id'],'exact_replay':exact,'prefix2048_max_probability_l1':float((a-b).abs().sum(-1).max()),'prefix2048_mean_probability_l1':float((a-b).abs().sum(-1).mean()),'prefix2048_mean_nll_delta':float((F.cross_entropy(changed[0,:2048].float(),y[0,:2048],reduction='none')-F.cross_entropy(z[0,:2048].float(),y[0,:2048],reduction='none')).mean())})
    if (i+1)%25==0: print('MATCHED_LOSS',name,split,i+1,'/',len(panel),flush=True)
   results[split]=dict(aggregate(records),categories={cat:aggregate([r for r in records if r['category']==cat]) for cat in sorted({r['category'] for r in records})},records=records)
   write(OUT/f'{name}-progress.json',{'model':name,'splits':results,'protocol_sha256':sha(OUT/'protocol.json')})
 assert len(probes)==3 and all(r['prefix2048_max_probability_l1']<=1e-6 for r in probes),probes
 assert sha(checkpoint)==protocol['inputs_sha256'][str(checkpoint.relative_to(ROOT))]
 guard()
 write(OUT/f'{name}.json',{'model':name,'parameters':sum(p.numel() for p in model.parameters()),'dtype_counts':dict(collections.Counter(str(p.dtype) for p in model.parameters())),'checkpoint_sha256':sha(checkpoint),'strict_reload':load_evidence,'settings':protocol['evaluation'],'probes':probes,'splits':results,'protocol_sha256':sha(OUT/'protocol.json'),'checkpoint_hash_unchanged':True})
 print('MATCHED_COMPLETE',name,{k:v['ordinary_nll'] for k,v in results.items()},flush=True)
