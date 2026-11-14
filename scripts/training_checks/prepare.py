import hashlib
import json
import yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/training-checks-v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,r):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'protocol.json').exists():
  for n,h in json.loads((OUT/'protocol.json').read_text())['inputs_sha256'].items():assert sha(ROOT/n)==h,n
  return
 selected={c:[] for c in ['eukaryotic_genic_windows','metagenomes']}
 for line in (ROOT/'data/mixture-100m-bounded/train.jsonl').open():
  r=json.loads(line);c=r['category']
  if c in selected and len(selected[c])<2 and len(r['text'])>=4096 and set(r['text'][:4096].upper())<=set('ACGT'):
   r['text']=r['text'][:4096]
   selected[c].append(r)
 assert all(len(x)==2 for x in selected.values())
 panel={'fit':[v[0] for v in selected.values()],'unseen_diagnostic':[v[1] for v in selected.values()]}
 assert not {x['text'].upper() for x in panel['fit']} & {x['text'].upper() for x in panel['unseen_diagnostic']}
 write(OUT/'tiny-panel.json',panel)
 for size in ['5m','100m']:
  c=json.loads((ROOT/f'configs/models/{size}.yml').read_text())
  c.update({'train_batch_size':2,'gradient_accumulation_steps':2,'train-iters':400,'lr-decay-iters':400,'save':f'../../checkpoints/training-checks-v1/{size}','load':None,'log-dir':f'../../logs/training-checks-v1/{size}','debug_print':False,'master_port':29509,'steps_per_print':50})
  cfg=ROOT/f'configs/training-checks-v1/{size}.yml';cfg.parent.mkdir(parents=True,exist_ok=True);cfg.write_text(yaml.safe_dump(c))
 files=list((ROOT/'scripts/training_checks').glob('*.py'))+[ROOT/'scripts/training_checks/queue.sh',OUT/'tiny-panel.json',ROOT/'data/mixture-100m-bounded/train.jsonl']
 for size in ['5m','100m']:
  files += [ROOT/f'configs/models/{size}.yml',ROOT/f'configs/training-checks-v1/{size}.yml',ROOT/f'checkpoints/{size}/global_step3051/mp_rank_00_model_states.pt']
 files += [ROOT/'vendor/savanna/savanna/training.py',ROOT/'vendor/savanna/savanna/ops/fftconv.py',ROOT/'vendor/savanna/savanna/model/operators/hyena/hyena.py']
 write(OUT/'protocol.json',{'purpose':'First investigate BF16 future sensitivity, then test fitting ability of fresh 5M/100M using original DeepSpeed train_step. No original checkpoints overwritten.','precision_controls':['native BF16/FFT32','BF16 with float64 FFT convolution only','FP32 with SDPA attention/FFT32','FP32 with SDPA attention/FFT64'],'tiny_test':{'initialization':'fresh, seed6200; no loading original checkpoints','fit_sequences':2,'fit_input_length':4096,'targets':'4095 next characters plus EOD0 at record end','unseen_sequences':2,'unseen_origin':'Separate original training records, no original validation/test data used','steps':400,'microbatch':1,'accumulation':2,'optimizer':'Original DeepSpeed Adam, lr0.0006 to0.00006 cosine, betas0.9/0.95, weight_decay0.1, clip1, warmup0.01','loss':'Original lowercase-weighted objective; ordinary NLL reported separately','evaluation_steps':[0,10,25,50,100,200,400],'sanity_target':'Final ordinary fitting NLL below0.3; diagnostic criterion, not a population quality test','limits':'Two records, one seed; pass shows fitting ability, not sufficiency of full training. Failure alone does not identify cause.'},'inputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}})
 print('REGISTERED_TRAINING_CHECKS',flush=True)
if __name__=='__main__':main()
