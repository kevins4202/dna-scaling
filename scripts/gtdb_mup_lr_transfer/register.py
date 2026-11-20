"""Bind the requested four missing cells and verify four immutable completed cells."""
from pathlib import Path
import json,hashlib,shutil,datetime,copy
ROOT=Path(__file__).resolve().parents[2];STUDY='gtdb-official-mup-lr-transfer-v2';OUT=ROOT/'reports'/STUDY
REUSED=[{'width':224,'base_peak_lr':.0001,'path':'reports/gtdb-official-mup-5m-lr-v1/w224/5m-lr1e4'},{'width':224,'base_peak_lr':.0003,'path':'reports/gtdb-official-mup-transfer3e4-v1/w224/5m-lr3e4'},{'width':224,'base_peak_lr':.001,'path':'reports/gtdb-official-mup-5m-lr-v1/w224/5m-lr1e3'},{'width':512,'base_peak_lr':.0003,'path':'reports/gtdb-official-mup-transfer3e4-v1/w512/25m-lr3e4'}]
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def verify_completed(item,verify_checkpoints=True):
 p=ROOT/item['path'];c=read(p/'complete.json');v=read(p/'verification.json');protocol=read(p.parent/'protocol.json')
 assert c['complete'] and c['steps']==3051 and c['processed_tokens']==99975168
 assert c['verification_sha256']==sha(p/'verification.json') and c['protocol_sha256']==sha(p.parent/'protocol.json')
 assert v['strict_reload'] and v['native_optimizer_layout'] and v['max_window_nll_difference']<1e-6
 e=read(p/'eval-step3051-validation.json');assert e['protocol_sha256']==c['protocol_sha256'] and e['processed_tokens']==99975168
 assert abs(e['evaluation']['genome_macro_nll']-c['final_validation_nll'])<1e-12
 assert len(e['evaluation']['records'])==4096
 source=ROOT/f"reports/gtdb-official-mup-transfer3e4-v1/w{item['width']}/canonical-zero.json"
 initial=read(p/'initial.json');zero=read(source)
 assert initial['parameter_buffer_sha256']==zero['parameter_buffer_sha256'] and initial['fp32_masters_sha256']==zero['fp32_masters_sha256']
 if verify_checkpoints:
  receipt=read(p/'step3051-checkpoint.json');assert receipt['protocol_sha256']==c['protocol_sha256']
  for n,h in receipt['files_sha256'].items():assert sha(ROOT/n)==h,n
 g=read(p/'optimizer-groups.json')['groups'];expected=224/item['width']
 assert any(abs(x['lr_multiplier']-expected)<1e-12 for x in g)
 assert all(any(abs(x['lr_multiplier']-z)<1e-12 for z in [1.,expected]) for x in g)
 for f in ['scripts/gtdb_mup/adapter.py','scripts/gtdb_mup/initialization.py','scripts/loss_budget/common.py']:
  assert protocol['files_sha256'][f]==sha(ROOT/f),f
 return {**item,'complete_sha256':sha(p/'complete.json'),'verification_sha256':sha(p/'verification.json'),'endpoint_sha256':sha(p/'eval-step3051-validation.json'),'final_validation_nll':c['final_validation_nll']}
def main():
 assert not (OUT/'protocol.json').exists(),'Do not overwrite a registered study'
 cases=read(OUT/'cases.json')
 import yaml
 for name,c in cases.items():
  source_name='5m-lr3e4' if c['width']==224 else '25m-lr3e4'
  source_config=yaml.safe_load((ROOT/'configs/gtdb-official-mup-transfer3e4-v1'/f'{source_name}.yml').read_text())
  new_config=yaml.safe_load((ROOT/'configs'/STUDY/f'{name}.yml').read_text())
  def science_recipe(x):
   x=copy.deepcopy(x)
   for key in ['lr','min_lr','save','log-dir','master_port']:x.pop(key,None)
   x['optimizer']['params'].pop('lr',None);return x
  assert science_recipe(source_config)==science_recipe(new_config),name
  assert new_config['lr']==new_config['optimizer']['params']['lr']==c['base_peak_lr']
  assert abs(new_config['min_lr']-.1*c['base_peak_lr'])<1e-15
 reused=[verify_completed(x) for x in REUSED]
 source=ROOT/'reports/gtdb-official-mup-5m-lr-v1/w224/protocol.json';bound=set(read(source)['files_sha256'])
 for pattern in ['scripts/gtdb_mup_lr_transfer/*.py','scripts/gtdb_mup_lr_transfer/*.sh',f'configs/{STUDY}/*.yml']:
  bound.update(str(p.relative_to(ROOT)) for p in ROOT.glob(pattern))
 bound.add(f'reports/{STUDY}/cases.json')
 for item in reused:
  for name in ['complete.json','verification.json','initial.json','optimizer-groups.json','eval-step3051-validation.json']:bound.add(item['path']+'/'+name)
 for w in [224,512]:
  base=ROOT/f'reports/gtdb-official-mup-transfer3e4-v1/w{w}'
  for name in ['canonical-zero.json','family-shapes.json','dataset.json']:
   if name=='dataset.json' and not (base/name).exists():continue
   bound.add(str((base/name).relative_to(ROOT)))
  z=read(base/'canonical-zero.json')
  assert z['optimizer_updates']==0 and z['parameter_count']=={224:5223358,512:26094880}[w]
  for n,h in z['files_sha256'].items():assert sha(ROOT/n)==h,n
 p={'study':STUDY,'registered_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'authorization':'User explicitly requests four-base-LR x two-width official muP test; run only four missing cells and reuse completed four.','comparison_launch_authorized':True,'full_grid_launch_allowed':False,'new_trials':cases,'reused_verified_cells':reused,'all_base_rates':[.0001,.0003,.001,.003],'widths':[224,512],'parameter_counts':[5223358,26094880],'layers':12,'seed':6200,'steps':3051,'targets':99975168,'schedule':'unchanged31-update linear warmup and cosine to10percent peak; officialmuP groupmultipliers','data':'same100M GTDB prefix/order and fixed512-genome full/64-genome quick validation; testunused','initialization':'reuse original width-specific untouched official canonicalzero, all model/buffer/FP32master/optimizer/RNG state; no trained-weight warmstart','optimizer':'unchanged officialMuAdam with FusedAdam AdamW backend; betas.9/.95 eps1e-8 baseWD.1 and exclusions; clip1; BF16+FP32 masters','diagnostic_caveat':'Original constant-peak no-warmup failures remain retained. This separately authorized warmup/cosine LR transfer experiment does not claim to repair those diagnostics or release the full size/data grid.','completion':'each newcase smoke2updates and strict fresh-process replay<1e-6, full3051-update training then strict full-validation replay; no relaxed limits','failure_policy':'nonfinite/skipped updates recorded, preserve last goodcheckpoint and do not silently reduce LR; engineering errors kept distinct','comparison':'report both four-point baseLR/loss curves, best observed rate and evaluation-genome bootstrap transfer regret; one seed and one token budget do not establish generaltransfer','files_sha256':{n:sha(ROOT/n) for n in sorted(bound)}}
 (OUT/'protocol.json').write_text(json.dumps(p,indent=2)+'\n')
 for w in [224,512]:
  dest=OUT/f'w{w}';dest.mkdir(exist_ok=True);q={**p,'width':w,'source_zero_receipt':f'reports/gtdb-official-mup-transfer3e4-v1/w{w}/canonical-zero.json'}
  (dest/'protocol.json').write_text(json.dumps(q,indent=2)+'\n')
  old=ROOT/f'reports/gtdb-official-mup-transfer3e4-v1/w{w}';shutil.copyfile(old/'family-shapes.json',dest/'family-shapes.json')
  z=read(old/'canonical-zero.json');z['source_receipt_sha256']=sha(old/'canonical-zero.json');z['protocol_sha256']=sha(dest/'protocol.json');(dest/'canonical-zero.json').write_text(json.dumps(z,indent=2)+'\n')
 print(json.dumps({'registered':STUDY,'new_cases':list(cases),'reused_cells':reused},indent=2))
if __name__=='__main__':main()
