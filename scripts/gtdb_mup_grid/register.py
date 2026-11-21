"""Register25 fixed cells after explicit user launch authorization."""
from pathlib import Path
import json,hashlib,datetime,shutil
ROOT=Path(__file__).resolve().parents[2];STUDY='gtdb-official-mup-grid-v1';OUT=ROOT/'reports'/STUDY

def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
def main():
 assert not (OUT/'protocol.json').exists(),'Never overwrite registered protocol'
 cases=read(OUT/'cases.json');assert len(cases)==25
 dataset=read(ROOT/'reports/gtdb-100m-v1/dataset.json')
 binary=ROOT/'data/gtdb-100m-v1/train-100m.bin'
 assert sha(binary)==dataset['files_sha256'][str(binary.relative_to(ROOT))]
 prefix=ROOT/'data/gtdb-study-v1/train-5m.bin'
 with binary.open('rb') as f:assert hashlib.sha256(f.read(prefix.stat().st_size)).hexdigest()==sha(prefix)==dataset['literal_5m_binary_prefix_sha256']
 for panel in ['validation','validation-quick','training-panel','test']:
  old=ROOT/f'data/gtdb-study-v1/{panel}.jsonl';new=ROOT/f'data/gtdb-100m-v1/{panel}.jsonl'
  assert sha(old)==sha(new)==dataset['files_sha256'][str(new.relative_to(ROOT))]
 # Verify immutable completed100M cells before reuse, including native checkpoint bytes.
 import sys
 sys.path.insert(0,str(ROOT/'scripts/gtdb_mup_lr_transfer'))
 import importlib.util
 spec=importlib.util.spec_from_file_location('previous_transfer_register',ROOT/'scripts/gtdb_mup_lr_transfer/register.py');oldreg=importlib.util.module_from_spec(spec);spec.loader.exec_module(oldreg);verify_completed=oldreg.verify_completed
 reused={name:verify_completed({'width':c['width'],'base_peak_lr':.003,'path':c['reuse']}) for name,c in cases.items() if 'reuse' in c}
 upstream=read(ROOT/'reports/gtdb-official-mup-lr-transfer-v2/protocol.json')
 bound={n:h for n,h in upstream['files_sha256'].items() if n.startswith(('vendor/','third_party/')) or n in ['scripts/loss_budget/common.py','scripts/lr_sweep/run.py','scripts/gtdb_250m/run.py','scripts/gpu7_env.sh']}
 for n,h in bound.items():assert sha(ROOT/n)==h,n
 for pattern in ['scripts/gtdb_mup_grid/*',f'configs/{STUDY}/*.yml']:
  for p in ROOT.glob(pattern):
   if p.is_file():bound[str(p.relative_to(ROOT))]=sha(p)
 for n in [f'reports/{STUDY}/cases.json',f'reports/{STUDY}/lanes.json',f'reports/{STUDY}/family-shapes.json','reports/gtdb-100m-v1/dataset.json','reports/gtdb-study-v1/train-genomes.jsonl','reports/gtdb-study-v1/validation-genomes.jsonl','reports/gtdb-study-v1/test-genomes.jsonl']:
  bound[n]=sha(ROOT/n)
 for n,h in dataset['files_sha256'].items():
  if n.endswith('.bin') or n.endswith(('/validation.jsonl','/validation-quick.jsonl','/training-panel.jsonl')):assert sha(ROOT/n)==h;bound[n]=h
 zeros={str(w):f'reports/gtdb-official-mup-transfer3e4-v1/w{w}/canonical-zero.json' for w in [224,512]}
 for n in zeros.values():
  z=read(ROOT/n)
  for f,h in z['files_sha256'].items():assert sha(ROOT/f)==h
 p={'study':STUDY,'registered_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'full_grid_launch_allowed':True,'authorization_scope':'all25_cells_base_lr3e3','authorization':'User explicitly authorized full25-run grid, baseLR3e-3,warmup/cosine,availableGPUs,W&B. Supersedes earlier19-cell proposal and full-grid hold only for this study; prior protocols remain unchanged.','cases':cases,'reused_verified_cells':reused,'family_sha256':sha(OUT/'family-shapes.json'),'zero_sources':zeros,'schedule':'fresh independent endpoint;1percent linear warmup rounded to nearest update,cosine to10percent peak at own budget; no long-run intermediate checkpoint substituted','initialization':'one width-specific native zero state shared across budgets,seed6200; reuse existing224/512 zeros; new320/384/448 captures; no trained warmstart','evaluation':'same frozen512genome/4096window validation; genome macro ordinary512vocab CE; same numerical evaluator; no test evaluation','checkpoint_policy':'native BF16/FP32master/optimizer/RNG checkpoint every250updates; retain last2 full native states per cell plus final; retired receipt hashes retained; strict separateprocess full validation replay<1e-6','data':'literal nested prefixes of already screened2B stream; unique coordinate windows; existing genome/species split and exact/RC and90percent identity/90percent span heldoutwindow exclusions; conserved homology across whole genomes not ruled out','fit':'20 fixed fit cells,5 prediction holdouts inherited from full25 proposal; training endpoints dependent through nested data/shared initialization; one seed','files_sha256':bound}
 write(OUT/'protocol.json',p)
 for w in [224,320,384,448,512]:
  out=OUT/f'w{w}';out.mkdir(exist_ok=True);shutil.copyfile(OUT/'family-shapes.json',out/'family-shapes.json');write(out/'protocol.json',p)
  if str(w) in zeros:
   z=read(ROOT/zeros[str(w)]);z['protocol_sha256']=sha(out/'protocol.json');write(out/'canonical-zero.json',z)
 write(OUT/'authorization.json',{'full_grid_launch_allowed':True,'protocol_sha256':sha(OUT/'protocol.json'),'previous_hold_preserved':True,'scope':p['authorization_scope']})
 print('REGISTERED25',sha(OUT/'protocol.json'))
if __name__=='__main__':main()
