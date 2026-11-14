"""Bind the authorized 100M GTDB learning-rate runs before launching."""
import hashlib,json,pathlib,yaml
ROOT=pathlib.Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-100m-v1'
TRIALS={'100m-lr3e-4':.0003,'100m-lr6e-4':.0006,'100m-lr1e-3':.001}
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 data=json.loads((OUT/'dataset.json').read_text())
 assert data['train_context_tokens']==1999994880 and data['train_samples']==488280
 assert data['literal_5m_binary_prefix_sha256']==sha(ROOT/'data/gtdb-study-v1/train-5m.bin')
 for n,h in data['files_sha256'].items():assert sha(ROOT/n)==h,n
 for n,h in data['inputs_sha256'].items():assert sha(ROOT/n)==h,n
 for name,lr in TRIALS.items():
  c=yaml.safe_load((ROOT/f'configs/gtdb-100m-v1/{name}.yml').read_text())
  assert c['hidden_size']==704 and c['num_layers']==24 and c['num_attention_heads']==22
  assert c['train-iters']==61035 and c['seq_length']==4096 and c['gradient_accumulation_steps']==8
  assert c['optimizer']['params']['lr']==lr and c['weight-decay']==.1 and c['to_upper'] is None
 files=[OUT/'dataset.json',ROOT/'scripts/gpu7_env.sh',ROOT/'scripts/loss_budget/common.py',ROOT/'scripts/lr_sweep/run.py',ROOT/'scripts/lr_sweep/common.py']
 files+=list((ROOT/'scripts/gtdb_100m').glob('*.py'))+list((ROOT/'scripts/gtdb_100m').glob('*.sh'))
 files += [ROOT/f'configs/gtdb-100m-v1/{name}.yml' for name in TRIALS]
 files += [ROOT/'vendor/savanna'/n for n in ['savanna/training.py','savanna/checkpointing.py','savanna/model/backbone.py','savanna/model/utils.py','savanna/model/operators/hyena/hyena.py']]
 p={'study':'gtdb-100m-v1','authorization':'User prioritized starting 100M runs, spread across GPUs/servers according to availability','trials':TRIALS,'weight_decay':.1,'parameters':97352024,'optimizer_updates':61035,'tokens_per_trial':1999994880,'batch_tokens':32768,'context':4096,'seed':6200,'warmup_updates':610,'schedule':'linear warmup then cosine decay to 10% peak','data':'exact frozen 5M input stream first, then additional disjoint ACGT windows from the original training-only GTDB genomes','validation':'identical 512-genome full and 64-genome quick panels to all GTDB 5M runs; test not scored','full_validation_updates':[3051,6103,30518,61035],'quick_validation_updates':[0,610,3051,6103,12207,18311,24414,30518,36621,42725,48828,54932,61035],'initial_evaluation':'quick panel and fixed training panel; no full 512-genome initial pass','checkpoint_reload':'native optimizer-managed BF16 layout, reference FFT64 evaluation, unchanged <1e-6 per-window difference','wandb':{'entity':'ksong_','project':'dna-scaling','group':'gtdb-100m-v1','live':True},'resource_plan':{'100m-lr3e-4':'Presto, first idle GPU','100m-lr6e-4':'Presto, another idle GPU when available','100m-lr1e-3':'Vivace, first idle GPU when available'},'comparison_limits':'Matched validation and nested training data; intermediate checkpoints use a longer cosine schedule than the completed 5M run, so differences are not attributable solely to parameter count. One training seed per LR.','files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}}
 path=OUT/'run-protocol.json';text=json.dumps(p,indent=2,sort_keys=True)+'\n'
 if path.exists():assert path.read_text()==text,'Registered training inputs changed'
 else:path.write_text(text)
 print('100M_TRAINING_REGISTERED',sha(path),flush=True)
if __name__=='__main__':main()
