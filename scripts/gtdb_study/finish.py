"""Summarize only independently reloaded GTDB LR trials."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/gtdb-5m-lr-v1'
trials=[]
for name in ['5m-lr1e-4','5m-lr3e-4','5m-lr1e-3']:
 p=OUT/name
 r=json.loads((p/'complete.json').read_text())
 assert r['complete'] and r['steps']==3051
 v=json.loads((p/'verification.json').read_text())
 assert v['strict_reload'] and v['max_window_nll_difference']<1e-6
 trials.append(dict(trial=name,**r))
result={'complete':True,'trials':trials,'selection':'minimum fixed full-validation genome-macro NLL among completed LR endpoints; test set not scored', 'best_trial':min(trials,key=lambda r:r['final_validation_nll'])['trial']}
(OUT/'complete.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
