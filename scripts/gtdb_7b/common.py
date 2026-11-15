"""Fixed-window, full-vocabulary GTDB loss matching the small-model evaluator."""
import collections, contextlib, hashlib, json, math
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/gtdb-7b-reference-v1'
DATA=ROOT/'data/gtdb-7b-reference-v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,r):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');t.replace(p)
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def guard():
 p=read(OUT/'protocol.json')
 for n,h in p['inputs_sha256'].items():assert sha(ROOT/n)==h,n
 return p
@contextlib.contextmanager
def reference_fft():
 saved={n:getattr(torch.fft,n) for n in ['fft','ifft','rfft','irfft']}
 def promote(fn):
  def wrapped(x,*args,**kwargs):
   with torch.autocast('cuda',enabled=False):return fn(x.to(torch.complex128 if x.is_complex() else torch.float64),*args,**kwargs)
  return wrapped
 for n,fn in saved.items():setattr(torch.fft,n,promote(fn))
 try:yield
 finally:
  for n,fn in saved.items():setattr(torch.fft,n,fn)
def tensors(row):
 chars=list(row['text'].encode('ascii'));length=len(chars)-1
 assert length==4095 and set(row['text'])<=set('ACGT')
 raw=torch.tensor([chars+[1]*(4097-len(chars))],device='cuda')
 return raw[:,:-1].clone(),raw[:,1:].clone(),length

def score(z,target,length):
 assert z.shape==(1,4096,512),z.shape
 assert torch.isfinite(z).all(),'Nonfinite logits'
 # Identical flattening, FP32 CE, padding exclusion and FP64 summation as loss_budget/common.py.
 nll=F.cross_entropy(z.float().reshape(-1,z.shape[-1]),target.reshape(-1),reduction='none')[:length]
 assert torch.isfinite(nll).all()
 independent=z[0,:length].double().logsumexp(-1)-z[0,:length].double().gather(-1,target[0,:length,None]).squeeze(-1)
 difference=float((nll.double()-independent).abs().max());assert difference<2e-6,difference
 return {'tokens':length,'nll_sum':float(nll.double().sum()),'weighted_nll_sum':float(nll.double().sum()),'correct':int((z[0,:length].argmax(-1)==target[0,:length]).sum()),'independent_ce_max_abs_difference':difference}
def record(row,metrics):return {'id':row['id'],'category':row['category'],'group':row['source_shard']+'::'+str(row['source_row']),**metrics}
def aggregate(records,panel):
 n=sum(r['tokens'] for r in records);by_id={r['id']:r for r in panel};groups=collections.defaultdict(list);domains=collections.defaultdict(list)
 for r in records:
  loss=r['nll_sum']/r['tokens'];groups[r['group']].append(loss);domains[by_id[r['id']]['kingdom']].append(loss)
 means=[sum(v)/len(v) for v in groups.values()];macro=sum(means)/len(means)
 return {'tokens':n,'ordinary_nll':sum(r['nll_sum'] for r in records)/n,'genome_macro_nll':macro,'perplexity':math.exp(macro),'accuracy':sum(r['correct'] for r in records)/n,'genomes':len(groups),'domain_nll':{k:sum(v)/len(v) for k,v in domains.items()},'records':records}
