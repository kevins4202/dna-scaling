"""Summarize the preregistered schedule A/B test without changing a gate."""
from pathlib import Path
from collections import defaultdict
import json,statistics,hashlib,math
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-mup-coordinate-diagnosis-v1'
def read(p):return json.loads(p.read_text())
def analyze():
 pooled=defaultdict(list);byseed=defaultdict(list);ends=[]
 for w in [224,384,512]:
  for seed in [6200,6201]:
   p=OUT/'recipe33'/f'coord-w{w}-s{seed}';d=read(p/'coordinates.json');history=[json.loads(x) for x in (p/'training.jsonl').read_text().splitlines()]
   assert len(history)==33 and history[-1]['optimizer_step']==33
   assert history[0]['train/base_learning_rate']==.003/31 and history[30]['train/base_learning_rate']==.003
   assert all(math.isfinite(x['train/nll']) for x in history)
   for x in d['samples']:pooled[(x['module'],x['step'],w)].append(x['mean_abs']);byseed[(x['module'],x['step'],w,seed)].append(x['mean_abs'])
   ends.append({'width':w,'seed':seed,'last_loss':history[-1]['train/nll'],'last_gradient_norm':history[-1]['train/gradient_norm']})
 ratios=[];single=[]
 for m,s in sorted({(m,s) for m,s,w in pooled}):
  v=[statistics.mean(pooled[(m,s,w)]) for w in [224,384,512]];ratio=max(v)/min(v);assert ratio<=4.,(m,s,ratio);ratios.append({'module':m,'step':s,'ratio':ratio})
  for seed in [6200,6201]:
   v=[statistics.mean(byseed[(m,s,w,seed)]) for w in [224,384,512]];single.append({'module':m,'step':s,'seed':seed,'ratio':max(v)/min(v)})
 a=OUT/'cold3/coord-w384-s6201';b=OUT/'recipe33/coord-w384-s6201'
 x=read(a/'initial-fingerprint.json');y=read(b/'initial-fingerprint.json')
 assert x['parameter_buffer_sha256']==y['parameter_buffer_sha256'] and x['fp32_masters_sha256']==y['fp32_masters_sha256']
 cold=[json.loads(x) for x in (a/'training.jsonl').read_text().splitlines()];warm=[json.loads(x) for x in (b/'training.jsonl').read_text().splitlines()]
 assert cold[0]['train/nll']==warm[0]['train/nll']
 result={'diagnosis':'Coordinate harness bypassed the science31-update warmup and applied peakLR from update1.','old_failed_gate_ratio':9.100805382255679,'activation_ratio_limit_unchanged':4.,'actual_schedule_cases':ends,'actual_schedule_updates_per_case':33,'pooled_maximum_activation_ratio':max(r['ratio'] for r in ratios),'single_seed_maximum_activation_ratio':max(r['ratio'] for r in single),'actual_schedule_all_original_ratio_checks_pass':True,'actual_schedule_extended_through_peak_update31':True,'matched_initial_parameters_and_buffers':True,'matched_fp32_masters':True,'matched_first_forward_loss':cold[0]['train/nll'],'cold_first3_losses':[x['train/nll'] for x in cold],'scheduled_first3_losses':[x['train/nll'] for x in warm[:3]],'scheduled_last_loss':warm[-1]['train/nll'],'first_update_LR_ratio_cold_over_science':31,'ratios':ratios,'limits':'Controlled finite-width training-prefix evidence. Does not prove asymptotic μP behavior, optimal LR transfer, or stability for the entire100M-token run. Failed cold-start stress case is retained, not reclassified as passing.'}
 (OUT/'diagnosis.json').write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':print(json.dumps(analyze(),indent=2))
