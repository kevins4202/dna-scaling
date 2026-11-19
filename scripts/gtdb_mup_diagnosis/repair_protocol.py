"""One-time archived pre-training protocol correction; archive must precede deployment.

Used with archive then register on 2026-11-19. Refuses an existing archive.
Never run against active training.
"""
from pathlib import Path
import shutil,json,hashlib,sys,datetime,os
r=Path(__file__).resolve().parents[2];p=r/'reports/gtdb-5m-mup-v1';t=r/'reports/gtdb-25m-mup-transfer-v1'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,d):f.write_text(json.dumps(d,indent=2)+'\n')
if sys.argv[1]=='archive':
 for root,archive in [(p,p/'pre-training-repair-2'),(t,t/'pre-training-parent-repair-1')]:
  archive.mkdir(exist_ok=False)
  for name in ['protocol.json','canonical-zero.json','queue-status.json','queue-wandb.json','cpu-tests.json','queue-launch.json']:
   if (root/name).exists():shutil.copy2(root/name,archive/name)
  for trial in ['5m-lr1e-3','5m-lr3e-3','25m-lr1e-3','25m-lr3e-3']:
   assert not (root/trial/'training.jsonl').exists(),'Science already started'
  before=archive/'source-before'
  for folder in ['scripts/gtdb_mup','scripts/gtdb_mup_diagnosis','scripts/gtdb_mup_transfer','tests']:
   shutil.copytree(r/folder,before/folder)
  if root==p:
   for d in root.glob('coord-w*-s*'):shutil.move(str(d),str(archive/d.name))
  print('Archived',archive)
else:
 a=p/'pre-training-repair-2';old=json.loads((a/'protocol.json').read_text());ph=sha(a/'protocol.json')
 new=dict(old);new['coordinate_preflight']={'widths':[224,384,512],'seeds':[6200,6201],'updates_per_case':33,'base_peak_lr':.003,'warmup_steps':31,'schedule':'identical science schedule; through peak update31 plus two subsequent updates','activation_ratio_limit':4.,'meaning':'coarse finite-width implementation check; not proof of LR transfer'}
 new['correction']={'previous_protocol_sha256':ph,'reason':'Coordinate-only peak-LR bypass was not the registered science warmup recipe. Remove bypass; expand3 updates to33, unchanged activation limit4 and reload1e-6. Science recipe and adapter unchanged.','diagnosis_sha256':sha(r/'reports/gtdb-mup-coordinate-diagnosis-v1/diagnosis.json'),'registered_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'old_evidence':'reports/gtdb-5m-mup-v1/pre-training-repair-2','new_smoke_namespace':'smoke-recipe33-5m-lr1e-3'}
 for n in new['files_sha256']:new['files_sha256'][n]=sha(r/n)
 for n in ['scripts/gtdb_mup/adapter.py','configs/gtdb-5m-mup-v1/5m-lr1e-3.yml','configs/gtdb-5m-mup-v1/5m-lr3e-3.yml']:assert new['files_sha256'][n]==old['files_sha256'][n]
 write(p/'protocol.json',new)
 zero=json.loads((a/'canonical-zero.json').read_text())
 for n,h in zero['files_sha256'].items():assert sha(r/n)==h,n
 zero.update(protocol_sha256=sha(p/'protocol.json'),carried_forward_from_protocol_sha256=ph,original_receipt_sha256=sha(a/'canonical-zero.json'),reason='Coordinate harness correction only; unchanged initialization, masters, optimizer and RNG checkpoint blobs verified byte-identical')
 write(p/'canonical-zero.json',zero)
 write(a/'correction.json',{'old_protocol_sha256':ph,'new_protocol_sha256':sha(p/'protocol.json'),'diagnosis_sha256':new['correction']['diagnosis_sha256'],'canonical_checkpoint_blobs_unchanged':True,'science_not_started_at_correction':True,'activation_limit_unchanged':4.,'reload_limit_unchanged':1e-6})
 a=t/'pre-training-parent-repair-1';old=json.loads((a/'protocol.json').read_text());new=dict(old)
 new['parent_protocol_at_registration']=sha(p/'protocol.json');new['correction']={'old_protocol_sha256':sha(a/'protocol.json'),'reason':'Rebind corrected parent coordinate harness and isolated smoke namespace; transfer science recipe unchanged','registered_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 for n in new['files_sha256']:new['files_sha256'][n]=sha(r/n)
 write(t/'protocol.json',new)
 stop=r/'logs/gtdb-25m-mup-transfer-v1/STOP';assert stop.exists();shutil.move(str(stop),str(a/'STOP-paused-for-parent-correction'))
 print('New protocols',sha(p/'protocol.json'),sha(t/'protocol.json'))
