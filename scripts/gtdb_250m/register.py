"""Register exactly three250M LR candidates against the verified5B prefix."""
from pathlib import Path
import json,hashlib,math,datetime,yaml
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-250m-v1';OUT.mkdir(parents=True,exist_ok=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,r):
 t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');t.replace(p)
src=ROOT/'reports/gtdb-20b-v1/dataset.json';d=json.loads(src.read_text());assert d['status']=='VERIFIED_READY' and d['heldout_manifests_unchanged'] and d['prefix_binary_byte_identical']
assert d['nested_prefixes']['5B']['updates']==152587 and d['nested_prefixes']['5B']['samples']==1220696
p=OUT/'dataset.json'
if not p.exists():
 for n,h in d['files_sha256'].items():assert sha(ROOT/n)==h,n
 counts={x:0 for x in 'ACGT'};remaining=d['nested_prefixes']['5B']['binary_bytes'];digest=hashlib.sha256()
 with (ROOT/'data/gtdb-20b-v1/train-20b.bin').open('rb') as f:
  while remaining:
   chunk=f.read(min(remaining,4097*8192));assert len(chunk)%4097==0 and chunk;digest.update(chunk);remaining-=len(chunk);first=chunk[::4097]
   for x in 'ACGT':counts[x]+=chunk.count(x.encode())-first.count(x.encode())
 assert sum(counts.values())==4999970816
 freq={x:n/sum(counts.values()) for x,n in counts.items()};val=[json.loads(x) for x in (ROOT/'data/gtdb-20b-v1/validation.jsonl').read_text().splitlines()];baseline=sum(-sum(r['text'][1:].count(x)*math.log(freq[x]) for x in 'ACGT')/4095 for r in val)/len(val)
 write(p,{'study':'gtdb-250m-v1','train_samples':1220696,'train_context_tokens':4999970816,'selected_prefix_bytes':d['nested_prefixes']['5B']['binary_bytes'],'selected_prefix_sha256':digest.hexdigest(),'source_dataset_sha256':sha(src),'files_sha256':d['files_sha256'],'baselines':{'training_target_base_counts':counts,'fixed_validation_unigram_nll':baseline},'scope':'first5B targets of frozen20B, same stream/order and fixed heldout panels; test unused'})
else:
 saved=json.loads(p.read_text());assert saved['source_dataset_sha256']==sha(src)
files=[p,src,ROOT/'configs/gtdb-100m-v1/100m-lr1e-3.yml',ROOT/'scripts/gpu7_env.sh',ROOT/'scripts/loss_budget/common.py',ROOT/'scripts/lr_sweep/run.py',ROOT/'scripts/lr_sweep/common.py']
files+=list((ROOT/'scripts/gtdb_250m').glob('*.py'))+list((ROOT/'scripts/gtdb_250m').glob('*.sh'))+list((ROOT/'configs/gtdb-250m-v1').glob('*.yml'))
files+=[ROOT/'vendor/savanna'/n for n in ['savanna/training.py','savanna/checkpointing.py','savanna/model/backbone.py','savanna/model/utils.py','savanna/model/operators/hyena/hyena.py']]
for label,lr in [('3e-4',.0003),('1e-3',.001),('3e-3',.003)]:
 c=yaml.safe_load((ROOT/f'configs/gtdb-250m-v1/250m-lr{label}.yml').read_text());assert c['hidden_size']==1120 and c['num_layers']==24 and c['num_attention_heads']==35 and c['optimizer']['params']['lr']==lr and c['weight-decay']==.1
 base=yaml.safe_load((ROOT/'configs/gtdb-100m-v1/100m-lr1e-3.yml').read_text());allowed={'hidden_size','num_attention_heads','num_groups_hyena','num_groups_hyena_medium','num_groups_hyena_short','num_groups_hyena_mlp','train-iters','lr-decay-iters','min_lr','save','log-dir','master_port','optimizer','keep-last-n-checkpoints'}
 assert set(c)==set(base) and all(c[k]==base[k] for k in base if k not in allowed)
r={'study':'gtdb-250m-v1','registered_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'authorization':'exactly3 runs, no fourth queued:3e-4,1e-3,3e-3; user explicitly selected this set','peak_lrs':[.0003,.001,.003],'weight_decay':.1,'seed':6200,'architecture':'same24-layer operator schedule, width1120, head_dim32,35attention_heads, Hyena grouping ratio16','expected_actual_parameters':244334860,'full_steps':152587,'full_targets':4999970816,'screen_step':76293,'screen_targets':2499969024,'warmup_updates':1526,'schedule':'linear warmup then cosine to10% peak at full5B endpoint; pause at2.5B without restarting schedule','initialization':'fresh pinned zero-update native model, FP32 masters and RNG shared by all3; exactrestore; no trained weight warm start','evaluation':'same full512-genome and quick64-genome heldout panels, ordinary full512-vocabulary FP32CE with reference evaluation and native checkpoint reload','primary_comparison':'final full-panel genome-macro NLL; halfway points are screening under full5B schedule, not independently scheduled2.5B runs','policy_deviation':'three-rate sweep authorized instead of common four-rate grid;1e-4 omitted, no fourth job queued; calibration remains incomplete, no automatic pruning','allocation':{'250m-lr3e-4':'VivaceGPU5','250m-lr1e-3':'VivaceGPU6','250m-lr3e-3':'VivaceGPU7'},'files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}}
p=OUT/'run-protocol.json'
if p.exists():
 old=json.loads(p.read_text());r['registered_utc']=old['registered_utc'];assert old==r
else:write(p,r)
print('REGISTERED_THREE_250M',sha(p),flush=True)
