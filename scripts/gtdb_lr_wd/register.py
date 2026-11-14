"""Register the three additional cells of a controlled LR/weight-decay comparison."""
import hashlib,json,pathlib
import yaml
ROOT=pathlib.Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/gtdb-5m-lr-wd-v1'
OLD=ROOT/'reports/gtdb-5m-lr-v1'
TRIALS=[('5m-lr1e-3-wd1e-2',.001,.01),('5m-lr3e-3-wd1e-1',.003,.1),('5m-lr3e-3-wd1e-2',.003,.01)]
def sha(p):
 with pathlib.Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_once(p,value):
 value=json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n'
 if p.exists():assert p.read_text()==value,'Registered inputs changed: '+str(p)
 else:p.write_text(value)
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 # Reuse the exact original corpus and panel manifests without extraction or screening.
 dataset=json.loads((OLD/'dataset.json').read_text())
 for n,h in dataset['files_sha256'].items():assert sha(ROOT/n)==h,n
 copied=OUT/'dataset.json'
 if copied.exists():assert copied.read_bytes()==(OLD/'dataset.json').read_bytes()
 else:copied.write_bytes((OLD/'dataset.json').read_bytes())
 control=OLD/'5m-lr1e-3'
 complete=json.loads((control/'complete.json').read_text())
 assert complete['complete'] and complete['steps']==3051
 assert json.loads((control/'verification.json').read_text())['strict_reload']
 write_once(OUT/'control.json',{'trial':'5m-lr1e-3','peak_lr':.001,'weight_decay':.1,'url':json.loads((control/'wandb.json').read_text())['url'],'complete':complete,'source_protocol_sha256':sha(OLD/'run-protocol.json'),'dataset_sha256':sha(OLD/'dataset.json'),'source':'completed original sweep, reused without another run'})
 baseline=yaml.safe_load((ROOT/'configs/gtdb-5m-lr-v1/5m-lr1e-3.yml').read_text())
 allowed={'save','log-dir','master_port','min_lr','weight-decay','optimizer'}
 checks=[]
 for name,lr,wd in TRIALS:
  c=yaml.safe_load((ROOT/f'configs/gtdb-5m-lr-wd-v1/{name}.yml').read_text())
  assert set(c)==set(baseline)
  assert all(c[k]==baseline[k] for k in baseline if k not in allowed)
  assert c['optimizer']['type']==baseline['optimizer']['type']
  assert all(c['optimizer']['params'][k]==v for k,v in baseline['optimizer']['params'].items() if k!='lr')
  assert c['optimizer']['params']['lr']==lr and c['weight-decay']==wd
  assert abs(c['min_lr']-.1*lr)<1e-12
  checks.append({'trial':name,'peak_lr':lr,'weight_decay':wd,'other_training_settings_unchanged':True})
 files=[OLD/'dataset.json',OUT/'dataset.json',OUT/'control.json',OLD/'run-protocol.json',control/'complete.json',control/'verification.json',control/'initial.json',ROOT/'scripts/gtdb_study/run.py',ROOT/'scripts/gpu7_env.sh',ROOT/'scripts/loss_budget/common.py',ROOT/'scripts/lr_sweep/run.py',ROOT/'scripts/lr_sweep/common.py']
 files += list((ROOT/'scripts/gtdb_lr_wd').glob('*.py'))+list((ROOT/'scripts/gtdb_lr_wd').glob('*.sh'))+list((ROOT/'configs/gtdb-5m-lr-wd-v1').glob('*.yml'))
 files += [ROOT/'vendor/savanna'/n for n in ['savanna/training.py','savanna/checkpointing.py','savanna/model/backbone.py','savanna/model/utils.py','savanna/model/operators/hyena/hyena.py']]
 protocol={'study':'gtdb-5m-lr-wd-v1','authorized':'three additional LR x weight-decay cells; original 1e-3/0.1 run is the control','trials':checks,'control_peak_lr':.001,'control_weight_decay':.1,'steps':3051,'tokens_per_trial':99975168,'seed':6200,'batch_tokens':32768,'warmup_updates':31,'schedule':'linear warmup then cosine decay to 10% of peak','data':'exact previously frozen GTDB 5M stream; same order and ordinary uppercase next-base loss','evaluation':'same fixed full/quick validation windows; test remains unscored','selection':'final full-validation genome-macro NLL; repeated checkpoints and late batch averages retained for comparison','numerics':'same BF16 native optimizer-managed storage, reference FFT64 evaluation and <1e-6 fresh-process checkpoint replay','weight_decay_groups':'same zero-decay exclusions for biases/norms/configured Hyena filters; changing only ordinary decayed parameter groups','wandb':{'entity':'ksong_','project':'dna-scaling','group':'gtdb-5m-lr-wd-v1','live':True,'metrics':'every-update ordinary NLL, LR, gradient norm, weight decay, throughput, memory, and fixed validation/train-panel metrics'},'allocation':'sequential on one idle Presto physical GPU, no existing workload interrupted','training_seed_uncertainty':'one seed per cell; no claim of run-to-run reproducibility','files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}}
 write_once(OUT/'run-protocol.json',protocol)
 print('LR_WD_REGISTERED',sha(OUT/'run-protocol.json'),flush=True)
if __name__=='__main__':main()
