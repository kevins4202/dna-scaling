"""Compare supported convolution backends on the unchanged causality probes."""
import ast,sys,json
from pathlib import Path
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'scripts/gtdb_7b'));p=root/'scripts/gtdb_7b/run.py';tree=ast.parse(p.read_text());tree.body=tree.body[:-1];ns={'__file__':str(p),'__name__':'convolution_diagnosis'};exec(compile(tree,str(p),'exec'),ns)
torch=ns['torch'];panel=ns['panel'];results=[]
with torch.no_grad(),ns['reference_fft']():
 for mode in ['cudnn_tf32_off','cudnn_off']:
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  torch.backends.cudnn.enabled=(mode!='cudnn_off')
  for i in [0,2048,4095]:
   x,y,n=ns['tensors'](panel[i]);changed=x.clone();changed[:,2048:]=changed[:,2048:].flip(-1)
   z=ns['forward'](x);b=ns['forward'](changed);d=(z[:,:2048].float().softmax(-1)-b[:,:2048].float().softmax(-1)).abs().sum(-1)[0]
   r={'mode':mode,'index':i,'max_probability_l1':float(d.max()),'max_position':int(d.argmax()),'mean_probability_l1':float(d.mean()),'positions_above_limit':int((d>1e-6).sum())};results.append(r);print(json.dumps(r),flush=True)
ns['write'](root/'reports/gtdb-7b-reference-v1/convolution-diagnosis.json',results)
