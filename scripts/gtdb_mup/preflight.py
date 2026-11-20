"""Assess finite-width coordinate diagnostics; this is not an empirical HP-transfer claim."""
from pathlib import Path
import json,math,statistics
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-5m-mup-v1'
def assess():
 from collections import defaultdict
 ph=__import__('hashlib').sha256((OUT/'protocol.json').read_bytes()).hexdigest();grouped=defaultdict(list);updates=[]
 for width in [224,384,512]:
  for seed in [6200,6201]:
   path=OUT/f'coord-w{width}-s{seed}';d=json.loads((path/'coordinates.json').read_text());f=json.loads((path/'forward-contract.json').read_text())
   history=[json.loads(line) for line in (path/'training.jsonl').read_text().splitlines()]
   assert len(history)==33 and [x['optimizer_step'] for x in history]==list(range(1,34))
   assert all(x['train/base_learning_rate']==.003 for x in history),'Coordinate preflight must use constant peak3e-3 without warmup'
   assert d['protocol_sha256']==ph and f['protocol_sha256']==ph and f['tied_readout_max_abs_difference']<1e-6
   for sample in d['samples']:
    x=sample['mean_abs'];assert math.isfinite(x) and x>0
    grouped[(sample['module'],sample['step'],width)].append(x)
   for sample in d['parameter_updates']:
    assert math.isfinite(sample['mean_abs_update']) and sample['mean_abs_update']>=0
    updates.append({'width':width,'seed':seed,**sample})
 means=[{'module':m,'step':s,'width':w,'mean_abs':statistics.mean(v)} for (m,s,w),v in grouped.items()]
 ratios=[]
 for module,step in sorted({(m,s) for m,s,w in grouped}):
  v=[r['mean_abs'] for r in means if r['module']==module and r['step']==step]
  assert len(v)==3
  ratio=max(v)/min(v);assert ratio<=4.,(module,step,ratio)
  ratios.append({'module':module,'step':step,'max_to_min_activation_ratio':ratio})
 assert len(ratios)==198,(len(ratios),ratios)
 matrix=[u['mean_abs_update'] for u in updates if u['parameter']=='sequential.2.mixer.dense_projection.weight']
 assert matrix and all(x>0 for x in matrix),'Matrix parameters did not change'
 smoke=OUT/'smoke-recipe33-5m-lr1e-3';v=json.loads((smoke/'verification.json').read_text());assert v['strict_reload'] and v['max_window_nll_difference']<1e-6
 result={'passed':True,'protocol_sha256':ph,'widths':[224,384,512],'seeds':[6200,6201],'steps':33,'learning_rate_mode':'constant_peak_no_warmup','coordinate_criterion':'each observed activation finite/positive; max/min across widths after seed and microbatch averaging <=4 at each of33 steps, using constant peak3e-3 from update1; no warmup; matrix updates nonzero','maximum_activation_ratio':max(r['max_to_min_activation_ratio'] for r in ratios),'ratios':ratios,'activation_means':means,'parameter_updates':updates,'native_smoke_strict_reload':True,'limits':'Coarse finite-width implementation sanity check, not proof of asymptotic muP behavior or learning-rate transfer. Does not choose science LR.'}
 (OUT/'preflight.json').write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':print(json.dumps(assess(),indent=2))
