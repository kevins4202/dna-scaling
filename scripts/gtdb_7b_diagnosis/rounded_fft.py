"""Observe the first divergence without modifying the registered evaluator."""
import ast,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'scripts/gtdb_7b'))
p=root/'scripts/gtdb_7b/run.py';tree=ast.parse(p.read_text());tree.body=tree.body[:-1]
ns={'__file__':str(p),'__name__':'diagnosed_reference'};exec(compile(tree,str(p),'exec'),ns)
torch=ns['torch'];model=ns['model'];panel=ns['panel'];row=panel[0];x,y,n=ns['tensors'](row);changed=x.clone();changed[:,2048:]=changed[:,2048:].flip(-1)
saved={};reports=[];phase=[0]
import contextlib
@contextlib.contextmanager
def rounded_fft():
 with ns['reference_fft']():
  irfft=torch.fft.irfft;ifft=torch.fft.ifft
  torch.fft.irfft=lambda *a,**k:irfft(*a,**k).float()
  torch.fft.ifft=lambda *a,**k:ifft(*a,**k).to(torch.complex64)
  try:yield
  finally:torch.fft.irfft=irfft;torch.fft.ifft=ifft
def hook(index):
 def collect(module,args,output):
  v=output[0] if isinstance(output,tuple) else output
  v=v[:,:2048].detach().cpu()
  if phase[0]==0:saved[index]=v
  else:
   d=(saved[index].float()-v.float()).abs();flat=d.reshape(-1).argmax();pos=int(flat)//d.shape[-1]
   reports.append({'layer':index,'type':type(module).__name__,'max_abs':float(d.max()),'different':int((d>0).sum()),'max_position':pos,'first_different_position':int((d>0).any(-1).nonzero()[0,-1]) if (d>0).any() else None})
 return collect
handles=[b.register_forward_hook(hook(i)) for i,b in enumerate(model.blocks)]
with torch.no_grad(),rounded_fft():
 z=ns['forward'](x);phase[0]=1;other=ns['forward'](changed)
for h in handles:h.remove()
d=(z[:,:2048].float().softmax(-1)-other[:,:2048].float().softmax(-1)).abs().sum(-1)[0]
r={'layers':reports,'max_probability_l1':float(d.max()),'max_position':int(d.argmax()),'mean_probability_l1':float(d.mean()),'positions_above_limit':int((d>1e-6).sum()),'first_positions':d[:32].cpu().tolist(),'mean_nll_delta':float((torch.nn.functional.cross_entropy(other[0,:n].float(),y[0,:n],reduction='none')-torch.nn.functional.cross_entropy(z[0,:n].float(),y[0,:n],reduction='none')).mean())}
ns['write'](root/'reports/gtdb-7b-reference-v1/causality-rounded-fft-diagnosis.json',r)
print(json.dumps(r,indent=2),flush=True)
