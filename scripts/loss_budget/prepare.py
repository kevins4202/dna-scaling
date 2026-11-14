import collections,json,random,sys
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import ROOT,OUT,DATA,sha,write,group

def main():
 OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
 if (OUT/'protocol.json').exists():
  for n,h in json.loads((OUT/'protocol.json').read_text())['inputs_sha256'].items():assert sha(ROOT/n)==h,n
  print('VERIFIED_REGISTERED_INPUTS',flush=True);return
 train=[json.loads(x) for x in (ROOT/'data/mixture-100m-bounded/train.jsonl').open()]
 valid=[json.loads(x) for x in (ROOT/'data/mixture-100m-bounded/valid.jsonl').open()]
 assert not {group(x) for x in train}&{group(x) for x in valid}
 eligible=[x for x in train if len(x['text'])>=2]
 rng=random.Random(6232);rng.shuffle(eligible)
 chosen=[];seen=set();categories=sorted({x['category'] for x in eligible})
 for category in categories:
  for r in eligible:
   if r['category']==category and group(r) not in seen:
    chosen.append(r);seen.add(group(r));break
 for r in eligible:
  if len(chosen)==64:break
  if group(r) not in seen:chosen.append(r);seen.add(group(r))
 panels={'train_fixed':[dict(r,id=f'train-{i}',text=r['text'][:4096]) for i,r in enumerate(chosen)],'validation':[dict(r,id=f'valid-{i}') for i,r in enumerate(valid) if len(r['text'])>=2]}
 write(DATA/'panels.json',panels)
 order=np.random.default_rng(6231).permutation(len(train));parts=[];n=0;used=[]
 for i in order:
  r=train[int(i)];a=np.frombuffer(r['text'].encode('ascii')+b'\0',dtype=np.uint8)
  parts.append(a);n+=len(a);used.append(int(i))
  if n>=32768001:break
 assert n>=32768001
 stream=np.concatenate(parts)[:32768001]
 np.save(DATA/'continuation-stream.npy',stream)
 write(DATA/'sampling.json',{'seed':6231,'record_order_prefix':used,'tokens_in_stream':len(stream),'sample_shape':[8000,4097],'stride':4096,'note':'Concatenate shuffled whole original training records with EOD0; 8000 overlapping next-token examples; no unique new DNA.'})
 configs=[]
 for size in ['5m','100m']:
  for rate in ['low','high']:
   name=size+'-'+rate
   c=json.loads((ROOT/f'configs/models/{size}.yml').read_text())
   c.update({'load':f'../../checkpoints/{size}','save':f'../../checkpoints/loss-budget-v1/{name}','log-dir':f'../../logs/loss-budget-v1/{name}','use_checkpoint_lr_scheduler':True,'override_lr_scheduler':False,'checkpoint_validation_with_forward_pass':False,'no_load_optim':False,'no_load_rng':False,'debug_print':False,'master_port':29511,'steps_per_print':250,'keep-last-n-checkpoints':4})
   path=ROOT/f'configs/loss-budget-v1/{name}.yml';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(yaml.safe_dump(c));configs.append(path)
 files=list((ROOT/'scripts/loss_budget').glob('*.py'))+[ROOT/'scripts/loss_budget/queue.sh']+configs+[DATA/'panels.json',DATA/'continuation-stream.npy',DATA/'sampling.json']
 files += [ROOT/f'data/mixture-100m-bounded/{s}.jsonl' for s in ['train','valid']]
 for size in ['5m','100m']:
  files+=[ROOT/f'configs/models/{size}.yml']+list((ROOT/f'checkpoints/{size}/global_step3051').glob('*.pt'))
 files += [ROOT/f'vendor/savanna/savanna/{p}' for p in ['training.py','checkpointing.py','ops/fftconv.py','model/operators/hyena/hyena.py']]
 write(OUT/'protocol.json',{'study':'Limited learning-rate and additional-exposure continuation, not retraining the five-model family','models':['5m','100m'],'branches':['low','high'],'start_step':3051,'start_processed_tokens':99975168,'extra_steps':1000,'extra_tokens':32768000,'evaluation_steps':[0,250,500,1000],'rates':{'low':'constant 0.00006','high':'linear ramp from0.00006 to0.0003 over first100 branch updates, then constant0.0003'},'initialization':'Each branch strictly restores its original step3051 model, FP32 optimizer master weights, Adam moments and RNG. Original scheduler restored then explicitly detached; branch rates assigned before every update.','sampling':'Shared new shuffle of existing training records, seed6231, stream bound by hash; repeated exposure, not new unique DNA; no original test file read.','training':'Original native BF16/FFT32 upstream train_step; microbatch1, accumulation8, context4096, effective batch8, Adam/betas/weight decay/clipping/case-weighted objective unchanged','evaluation':'BF16 model with process-local float64 FFT reference; ordinary unweighted full-vocabulary NLL on actual next-character targets within records; padding/EOD targets excluded. Full prepared validation split, plus fixed64-record training diagnostic. Token-weighted primary; per-record/category/source evidence saved.','validation_source_groups':len({group(x) for x in valid}),'training_validation_source_group_overlap':0,'selection_and_limits':'Report all four branches and budgets. Compare each to its own frozen baseline. Paired category-stratified whole-source-group bootstrap2000 draws seed6242, exploratory unadjusted95% intervals. Negative final-minus-baseline indicates improvement; loss reduction>=0.001 nats is a preregistered practical diagnostic flag, not a universal significance threshold. No test-driven selection; one seed and 32.8% additional exposure do not establish convergence or global optimal LR.','inputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}})
 print('REGISTERED_LOSS_BUDGET',len(stream),len(panels['validation']),flush=True)
if __name__=='__main__':main()
