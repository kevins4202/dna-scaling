"""Test the mathematically equivalent time-domain medium filter as a causal reference."""
import ast,sys,json,time
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'scripts/gtdb_7b'));p=root/'scripts/gtdb_7b/run.py';tree=ast.parse(p.read_text());tree.body=tree.body[:-1];ns={'__file__':str(p),'__name__':'direct_fir_diagnosis'};exec(compile(tree,str(p),'exec'),ns)
torch=ns['torch'];panel=ns['panel'];results=[]
import vortex.model.engine as engine
original=engine.fftconv_func
def direct(u,k,D,dropout_mask,gelu=True,k_rev=None,bidirectional=False,**kwargs):
 assert dropout_mask is None and k_rev is None and not bidirectional
 kernel=k.squeeze();assert kernel.ndim==2 and kernel.shape[0]==u.shape[1]
 with torch.autocast('cuda',enabled=False):
  y=torch.nn.functional.conv1d(u.double(),kernel[:,None,:].flip(-1).double(),padding=kernel.shape[-1]-1,groups=u.shape[1])[...,:u.shape[-1]]
  out=y+u.double()*D.double().unsqueeze(-1)
 return out.to(u.dtype)
engine.fftconv_func=direct
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
with torch.no_grad(),ns['reference_fft']():
 for i in [0,2048,4095]:
  start=time.monotonic();x,y,n=ns['tensors'](panel[i]);changed=x.clone();changed[:,2048:]=changed[:,2048:].flip(-1)
  z=ns['forward'](x);b=ns['forward'](changed);d=(z[:,:2048].float().softmax(-1)-b[:,:2048].float().softmax(-1)).abs().sum(-1)[0]
  r={'index':i,'max_probability_l1':float(d.max()),'max_position':int(d.argmax()),'mean_probability_l1':float(d.mean()),'positions_above_limit':int((d>1e-6).sum()),'seconds':time.monotonic()-start};results.append(r);print(json.dumps(r),flush=True)
ns['write'](root/'reports/gtdb-7b-reference-v1/direct-fir-diagnosis.json',results)
