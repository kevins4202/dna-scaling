from pathlib import Path
import sys,json
from register import ROOT,OUT,read,sha
name,mode=sys.argv[1:];p=read(OUT/'protocol.json');assert name in p['new_trials'];assert mode in ['smoke','smoke-verify','train','verify']
for n,h in p['files_sha256'].items():assert sha(ROOT/n)==h,n
assert p['comparison_launch_authorized'] and p['full_grid_launch_allowed'] is False
assert read(ROOT/'reports/gtdb-mup-initialization-audit-v1/HOLD.json')['full_grid_launch_allowed'] is False
w=p['new_trials'][name]['width'];base=OUT/f'w{w}';ph=sha(base/'protocol.json')
if mode in ['train','verify']:
 s=base/('smoke-recipe33-'+name);v=read(s/'verification.json');c=read(s/'complete.json')
 assert v['strict_reload'] and v['max_window_nll_difference']<1e-6 and c['complete'] and v['protocol_sha256']==ph
 assert c['verification_sha256']==sha(s/'verification.json')
if mode=='verify':assert (base/name/'step3051-checkpoint.json').exists()
print('PHASE_ALLOWED',name,mode,flush=True)

# A completed phase is immutable and is skipped on a later worker restart.
if mode in ['smoke','smoke-verify']:
 folder=base/('smoke-recipe33-'+name)
 if (folder/'complete.json').exists():
  done=read(folder/'complete.json');v=read(folder/'verification.json')
  assert done['complete'] and done['verification_sha256']==sha(folder/'verification.json') and v['protocol_sha256']==ph and v['strict_reload'] and v['max_window_nll_difference']<1e-6
  sys.exit(3)
if mode=='train' and (base/name/'step3051-checkpoint.json').exists():
 receipt=read(base/name/'step3051-checkpoint.json');assert receipt['protocol_sha256']==ph
 for n,h in receipt['files_sha256'].items():assert sha(ROOT/n)==h,n
 sys.exit(3)
if mode=='verify' and (base/name/'complete.json').exists():
 from register import verify_completed
 verify_completed({'width':w,'base_peak_lr':p['new_trials'][name]['base_peak_lr'],'path':str((base/name).relative_to(ROOT))});sys.exit(3)
