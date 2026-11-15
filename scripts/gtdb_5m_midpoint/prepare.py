"""Register existing step-1500 checkpoints; never train or change old protocols."""
import pathlib,json,hashlib,yaml
ROOT=pathlib.Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-5m-midpoint-v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
OUT.mkdir(parents=True,exist_ok=True);trials=[];inputs=[]
for study in ['gtdb-5m-lr-v1']:
 for checkpoint in sorted((ROOT/'checkpoints'/study).glob('5m-*/global_step1500')):
  name=checkpoint.parent.name;receipt=ROOT/'reports'/study/name/'step1500-checkpoint.json';r=json.loads(receipt.read_text());assert r['step']==1500
  for n,h in r['files_sha256'].items():assert sha(ROOT/n)==h,n;inputs.append(ROOT/n)
  oldconfig=ROOT/'configs'/study/(name+'.yml');config=yaml.safe_load(oldconfig.read_text());quick=ROOT/'reports'/study/name/'eval-step1500-validation-quick.json'
  assert quick.exists();index=len(trials)
  config.update(master_port=29890+index,save='../../checkpoints/gtdb-5m-midpoint-v1/'+name,load=None,use_wandb=False)
  path=ROOT/'configs/gtdb-5m-midpoint-v1'/(name+'.yml');path.parent.mkdir(parents=True,exist_ok=True);serialized=yaml.safe_dump(config)
  if path.exists():assert path.read_text()==serialized
  else:path.write_text(serialized)
  trials.append({'name':name,'study':study,'step':1500,'processed_tokens':49152000,'checkpoint_dir':str(checkpoint.parent.relative_to(ROOT)),'receipt':str(receipt.relative_to(ROOT)),'original_config':str(oldconfig.relative_to(ROOT)),'config':str(path.relative_to(ROOT)),'quick_reference':str(quick.relative_to(ROOT)),'gpu':[0,1,7][index]})
  inputs += [oldconfig,path,receipt,quick]
assert len(trials)==3
manifest=json.loads((ROOT/'reports/gtdb-100m-v1/dataset.json').read_text())
for n in ['validation.jsonl','validation-quick.jsonl']:
 path=ROOT/'data/gtdb-study-v1'/n;assert sha(path)==manifest['files_sha256']['data/gtdb-100m-v1/'+n];inputs.append(path)
inputs += [ROOT/'scripts/loss_budget/common.py',ROOT/'scripts/gpu7_env.sh',ROOT/'reports/gtdb-100m-v1/dataset.json']
inputs += list((ROOT/'scripts/gtdb_5m_midpoint').glob('*.py'))+list((ROOT/'scripts/gtdb_5m_midpoint').glob('*.sh'))
for n in ['savanna/checkpointing.py','savanna/training.py','savanna/model/backbone.py','savanna/model/operators/hyena/hyena.py','savanna/model/utils.py']:inputs.append(ROOT/'vendor/savanna'/n)
p={'study':'gtdb-5m-midpoint-v1','request_interpretation':'50M processed training tokens; model parameter count remains 5,413,780','checkpoint_selection':'nearest saved checkpoint: step1500 =49,152,000 targets, not exactly50M; no reconstruction or training','trials':trials,'evaluation':{'validation_windows':4096,'validation_genomes':512,'targets_per_window':4095,'context':4096,'batch_size':1,'primary':'same frozen ordinary unweighted full512-vocabulary FP32 next-base CE, FP64 sum, per-genome mean then macro average','numerics':'unchanged small-model reference FFT64 evaluator; native DeepSpeed model/optimizer layout restored','training_updates':0,'verification':'all checkpoint keys/values, optimizer counters1500 unchanged, parameter/buffer hashes unchanged, 3 saved quick-panel replays <1e-6, independent fresh-process replay of3 full-panel windows <1e-6','limits':'mid-training checkpoints from 100M-token cosine schedules; not completed50M-token-budget experiments; no test evaluation'},'scope':'Only the original three LR trials, per user clarification; LR/weight-decay followups excluded','inputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(inputs))}}
f=OUT/'protocol.json'
if f.exists():assert json.loads(f.read_text())==p
else:f.write_text(json.dumps(p,indent=2)+'\n')
print('REGISTERED',sha(f),len(trials),flush=True)
