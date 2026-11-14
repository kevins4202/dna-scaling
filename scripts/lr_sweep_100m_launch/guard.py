import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/lr_sweep'));from common import *
guard();r=read(OUT/'100m-launch-correction.json')
assert r['original_design_sha256']==sha(OUT/'design.json')
for n,h in r['new_inputs_sha256'].items():assert sha(ROOT/n)==h,n
if '--smoke' in sys.argv:
 p=read(ROOT/'reports/lr-sweep-smoke-v1/100m-lr1e-4-verification.json')
 assert p['complete'] and p['protocol_sha256']==sha(OUT/'protocol.json') and p['optimizer_step']==2 and p['max_record_mean_nll_difference']<1e-6
 print('100M_DATA_AND_SMOKE_READY',flush=True)
