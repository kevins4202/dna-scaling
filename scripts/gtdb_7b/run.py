"""Evaluate the released checkpoint on the unmodified fixed GTDB validation panel."""
import collections,os,sys,time
from pathlib import Path
sys.modules['transformer_engine']=None
import torch
from common import ROOT,OUT,DATA,read,write,sha,rows,guard,reference_fft,tensors,score,record,aggregate
sys.path.insert(0,str(ROOT/'scripts/baseline'))
from compat import install
install()
from evo2 import Evo2
from vortex.model.model import StripedHyena
from causal import install as install_causal_reference
CAUSAL_REFERENCE=install_causal_reference()
assert os.environ['CUDA_VISIBLE_DEVICES'] in ['0','1','2','7'] and torch.cuda.device_count()==1
rank=int(os.environ.get('GTDB7B_SHARD','0'));workers=4
assert rank in range(workers)
protocol=guard();ph=sha(OUT/'protocol.json');torch.set_num_threads(4);torch.manual_seed(6200)
original=StripedHyena.custom_load_state_dict;evidence={}
def checked(self,state_dict,strict=True):
 expected=self.state_dict();missing=set(expected)-set(state_dict);extra=set(state_dict)-set(expected);assert not missing,missing
 tied=False
 if 'unembed.weight' in extra:
  assert self.config.tie_embeddings and torch.equal(state_dict['unembed.weight'],state_dict['embedding_layer.weight']);extra.remove('unembed.weight');tied=True
 assert all(k.endswith('._extra_state') for k in extra),extra
 for k,v in expected.items():
  if torch.is_tensor(v):assert v.shape==state_dict[k].shape,k
 result=original(self,state_dict,strict=True)
 permuted=[]
 for k,v in self.state_dict().items():
  if not torch.is_tensor(v):continue
  expected_value=state_dict[k]
  if self.config.get('column_split',True) and '.inner_mha_cls.Wqkv.' in k:
   block=self.blocks[int(k.split('.')[1])];assert type(block).__name__=='AttentionBlock'
   if k.endswith('.weight'):
    w=expected_value.permute(1,0).reshape(block.hidden_size,block.num_attention_heads,3,block.hidden_size_per_attention_head)
    expected_value=torch.cat([a.reshape(block.hidden_size,-1) for a in w.unbind(dim=-2)],dim=-1).permute(1,0)
   elif k.endswith('.bias'):
    b=expected_value.reshape(block.num_attention_heads,3,block.hidden_size_per_attention_head)
    expected_value=torch.cat([a.reshape(block.hidden_size) for a in b.unbind(dim=-2)],dim=0)
   else:raise AssertionError(k)
   permuted.append(k)
  assert torch.equal(v.cpu(),expected_value.cpu().to(v.dtype)),k
 evidence.update(strict=True,all_loaded_values_verified=True,redundant_tied_output_equal=tied,unused_fp8_metadata=sorted(extra),keys=len(expected),official_attention_column_split_permutations_verified=permuted)
 return result
StripedHyena.custom_load_state_dict=checked
wrapper=Evo2('evo2_7b_base',local_path=str(ROOT/protocol['checkpoint']),use_kernels=False)
model=wrapper.model.eval().requires_grad_(False)
assert wrapper.tokenizer.tokenize('ACGTN')==list(b'ACGTN') and not model.config.use_fp8_input_projections
metadata={'causal_reference':CAUSAL_REFERENCE,'load_evidence':evidence,'parameters':sum(p.numel() for p in model.parameters()),'dtype_counts':dict(collections.Counter(str(p.dtype) for p in model.parameters())),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'physical_gpu':int(os.environ['CUDA_VISIBLE_DEVICES']),'shard':rank,'protocol_sha256':ph}
panel=rows(DATA/'validation.jsonl');indices=[0,len(panel)//2,len(panel)-1]
def forward(x):return model(x,inference_params_dict=None)[0]
@torch.no_grad()
def run():
 if os.environ.get('GTDB7B_VERIFY')=='1':
  previous=read(OUT/'result.json');assert previous['protocol_sha256']==ph;checks=[]
  with reference_fft():
   for i in indices:
    row=panel[i];x,y,n=tensors(row);r=score(forward(x),y,n);old=previous['evaluation']['records'][i];assert old['id']==row['id'] and old['tokens']==n
    diff=abs(old['nll_sum']-r['nll_sum'])/n;assert diff<1e-6,diff;checks.append({'id':row['id'],'mean_nll_difference':diff})
  guard();write(OUT/'verification.json',{'strict_reload':metadata,'protocol_sha256':ph,'result_sha256':sha(OUT/'result.json'),'replay':checks,'optimizer_updates':0});print('FRESH_RELOAD_VERIFIED',checks,flush=True);return
 preflight=[]
 with reference_fft():
  for i in indices:
   x,y,n=tensors(panel[i]);z=forward(x);repeat=forward(x.clone());assert torch.equal(z,repeat),'Preflight exact replay failed'
   changed=x.clone();changed[:,2048:]=changed[:,2048:].flip(-1);other=forward(changed)
   delta=float((z[:,:2048].float().softmax(-1)-other[:,:2048].float().softmax(-1)).abs().sum(-1).max());assert delta<=1e-6,delta
   preflight.append({'id':panel[i]['id'],'exact_replay':True,'prefix2048_max_probability_l1':delta})
 write(OUT/f'preflight-shard{rank}.json',{'probes':preflight,'metadata':metadata,'protocol_sha256':ph})
 print('PREFLIGHT_PASSED',rank,preflight,flush=True)
 if os.environ.get('GTDB7B_PREFLIGHT')=='1':return
 records=[];start=time.monotonic()
 with reference_fft():
  for i,row in enumerate(panel):
   if i%workers!=rank:continue
   path=OUT/'windows'/f'{i:04d}.json'
   if path.exists():
    saved=read(path);assert saved['protocol_sha256']==ph;r=saved['record'];assert r['id']==row['id'] and r['tokens']==4095 and r['group']==row['source_shard']+'::'+str(row['source_row'])
   else:
    x,y,n=tensors(row);r=record(row,score(forward(x),y,n));write(path,{'protocol_sha256':ph,'record':r})
   records.append(r)
   if len(records)%25==0 or len(records)==1:
    write(OUT/f'progress-shard{rank}.json',{'windows_complete':len(records),'windows_total':len(panel)//workers,'shard':rank,'elapsed_seconds':time.monotonic()-start,'protocol_sha256':ph});print('GTDB7B',rank,len(records),'/',len(panel)//workers,'seconds',round(time.monotonic()-start,1),flush=True)
  probes=[]
  for i in indices:
   x,y,n=tensors(panel[i]);z=forward(x);repeat=forward(x.clone());assert torch.equal(z,repeat),'Exact replay failed'
   changed=x.clone();changed[:,2048:]=changed[:,2048:].flip(-1);other=forward(changed)
   delta=float((z[:,:2048].float().softmax(-1)-other[:,:2048].float().softmax(-1)).abs().sum(-1).max());assert delta<=1e-6,delta
   probes.append({'id':panel[i]['id'],'exact_replay':True,'prefix2048_max_probability_l1':delta,**score(z,y,n)})
 guard();assert len(records)==1024
 write(OUT/f'shard{rank}.json',{'records':records,'metadata':metadata,'probes':probes,'protocol_sha256':ph})
 print('SHARD_COMPLETE',rank,len(records),flush=True)
run()
