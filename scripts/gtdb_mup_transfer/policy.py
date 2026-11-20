"""Dependency checks and LR ranking; no GPU, training or test-set access."""
from pathlib import Path
import json,hashlib
RATES=[.001,.003]
NAMES=['5m-lr1e-3','5m-lr3e-3']
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def parent_selection(root):
 hold=root/'reports/gtdb-mup-initialization-audit-v1/HOLD.json'
 if hold.exists() and not read(hold).get('transfer_launch_allowed',False):return None,'BLOCKED_BY_MUP_INITIALIZATION_AUDIT'
 out=root/'reports/gtdb-5m-mup-v1'
 if not (out/'preflight.json').exists():return None,'WAITING_FOR_5M_PREFLIGHT'
 ph=sha(out/'protocol.json');pre=read(out/'preflight.json')
 assert pre['passed'] and pre['protocol_sha256']==ph,'Parent preflight/protocol mismatch'
 assert pre.get('learning_rate_mode')=='constant_peak_no_warmup','Warmup-only preflight cannot certify muP transfer'
 runs=[]
 for name,lr in zip(NAMES,RATES):
  p=out/name
  if not (p/'complete.json').exists():return None,'WAITING_FOR_BOTH_5M_RESULTS'
  c=read(p/'complete.json');v=read(p/'verification.json')
  assert c['complete'] and c['steps']==3051 and c['processed_tokens']==99975168
  assert c['protocol_sha256']==v['protocol_sha256']==ph
  assert c['verification_sha256']==sha(p/'verification.json')
  assert v['strict_reload'] and v['native_optimizer_layout'] and v['max_window_nll_difference']<1e-6
  e=read(p/'eval-step3051-validation.json');assert e['protocol_sha256']==ph and e['step']==3051 and e['evaluation']['genomes']==512;loss=e['evaluation']['genome_macro_nll']
  assert abs(loss-c['final_validation_nll'])<1e-12
  runs.append({'trial':name,'base_lr':lr,'final_validation_nll':loss,'complete_sha256':sha(p/'complete.json'),'verification_sha256':sha(p/'verification.json')})
 winner=min(runs,key=lambda r:(r['final_validation_nll'],r['base_lr']))
 return {'parent_study':'gtdb-5m-mup-v1','parent_protocol_sha256':ph,'runs':runs,'transferred_base_lr':winner['base_lr'],'alternative_base_lr':next(x for x in RATES if x!=winner['base_lr']),'basis':'final full512-genome validation NLL; exact tie chooses lower baseLR','25M_budget_targets':99975168,'same_base_width':224,'target_width':512,'full_grid_launch_allowed':False,'full_grid_requires_explicit_user_confirmation':True},'READY'

def contract_compatible(root,protocol):
 parent=read(root/'reports/gtdb-5m-mup-v1/protocol.json')
 for name,h in protocol['parent_critical_files_sha256'].items():
  assert parent['files_sha256'][name]==h and sha(root/name)==h,('Parent recipe changed; re-register transfer comparison',name)
 assert parent['layers']==12 and parent['width']==224 and parent['steps']==3051
 assert parent['base_width']==224 and parent['science_peak_base_learning_rates']==RATES
