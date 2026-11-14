"""Extract scalar historical training evidence without DNA, weights or raw logs."""
import argparse,collections,hashlib,json,math,pathlib,re

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def aggregates(e):
 out={}
 for split,a in e.items():
  split={'train_fixed':'training_panel','fit':'tiny_fit','unseen_diagnostic':'tiny_unseen_training_record'}.get(split,split)
  for k,v in a.items():
   if isinstance(v,(int,float)) and math.isfinite(v):out[f'eval/{split}/{k}']=v
  if a.get('records'):
   cats=collections.defaultdict(lambda:collections.Counter())
   for r in a['records']:
    for key in ['nll_sum','weighted_nll_sum','correct','tokens']:cats[r['category']][key]+=r.get(key,0)
   for cat,r in cats.items():
    for name,key in [('ordinary_nll','nll_sum'),('weighted_nll','weighted_nll_sum'),('accuracy','correct')]:out[f'category/{split}/{cat}/{name}']=r[key]/r['tokens']
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=pathlib.Path,required=True);ap.add_argument('--output',type=pathlib.Path,required=True);args=ap.parse_args();root=args.root;runs=[]
 def add(name,group,config,events,summary,paths,axis='tokens_seen'):
  for e in events:
   assert all(not isinstance(v,float) or math.isfinite(v) for v in e.values())
  assert events and all(events[i]['optimizer_step']<=events[i+1]['optimizer_step'] for i in range(len(events)-1))
  evidence={str(p.relative_to(root)):sha(p) for p in paths if p.exists()}
  a={'name':name,'group':group,'job_type':'historical-training','axis':axis,'config':dict(config,historical_import=True,recorded_metrics_only=True),'events':events,'summary':summary,'evidence_sha256':evidence}
  a['content_sha256']=hashlib.sha256(json.dumps(a,sort_keys=True,allow_nan=False).encode()).hexdigest();runs.append(a)
 # Original five language models: parse the saved upstream lines, including measured throughput.
 number=r'[\d.Ee+-]+'
 pattern=re.compile(r'iteration\s+(\d+)/\s*3051.*?learning rate:\s*('+number+r').*?token index into training data:\s*(\d+).*?lm_loss:\s*('+number+r')')
 evalpattern=re.compile(r'(validation|test) results at the end of training.*?lm_loss value:\s*('+number+r').*?lm_loss_ppl value:\s*('+number+r')')
 for size in ['5m','10m','25m','50m','100m']:
  cp=root/f'reports/research/{size}-complete.json';log=root/f'logs/research/{size}-train.log'
  if not cp.exists() or not log.exists():continue
  complete=read(cp);by_step={};summary={}
  with log.open(errors='replace') as f:
   for line in f:
    if 'iteration' in line and 'learning rate:' in line:
     m=pattern.search(line)
     if m:
      step=int(m[1]);row={'optimizer_step':step,'tokens_seen':int(m[3]),'train/weighted_batch_loss':float(m[4]),'train/learning_rate':float(m[2])}
      for key,regex in [('iteration_ms',r'elapsed time per iteration \(ms\):\s*('+number+r')'),('tokens_per_second_per_gpu',r'tokens/s/gpu:\s*('+number+r')'),('samples_per_second',r'samples/sec:\s*('+number+r')')]:
       x=re.search(regex,line)
       if x:row['perf/'+key]=float(x[1])
      by_step[step]=row
    if 'results at the end of training' in line:
     m=evalpattern.search(line)
     if m:
      row=by_step.setdefault(3051,{'optimizer_step':3051,'tokens_seen':99975168})
      row[f'legacy_eval/{m[1]}/weighted_loss']=float(m[2]);row[f'legacy_eval/{m[1]}/exp_weighted_loss']=float(m[3])
      summary[f'legacy_final/{m[1]}_weighted_loss']=float(m[2])
  config={'model_size':size,'parameters':complete['checkpoint_reload_and_generation']['total_parameters'],'context_length':4096,'effective_batch_tokens':32768,'peak_lr':.0006,'final_lr':.00006,'seed':6200,'training_tokens':99975168,'loss_definition':'Lowercase targets weighted0.1, divided by number of positions; not ordinary unweighted NLL. Legacy exp(weighted loss) is not standard perplexity.','evaluation_definition':'Legacy upstream weighted validation/test evaluation. Historical recorded test scores are imported without reevaluation.','source_checkpoint_sha256':complete['checkpoint_sha256']}
  add('original-'+size,'original-language-models',config,[by_step[k] for k in sorted(by_step)],dict(summary,strict_reload_verified=True,completed_optimizer_steps=3051),[cp,log,root/f'configs/models/{size}.yml'])
 # Continuation LR/budget experiments and the latest fresh5M grid.
 studies=[('loss-budget-v1','continuation-budget',['5m-low','100m-low','5m-high','100m-high']),('lr-sweep-5m-v1','fresh-5m-lr-grid',['5m-lr1e-4','5m-lr3e-4','5m-lr6e-4'])]
 for directory,group,names in studies:
  for name in names:
   base=root/'reports'/directory;p=base/(name+'.json' if directory=='loss-budget-v1' else name+'-progress.json')
   if not p.exists():continue
   a=read(p);cont=directory=='loss-budget-v1';offset=3051 if cont else 0;starttokens=99975168 if cont else 0;by_step={}
   def event(s):return by_step.setdefault(s,{'optimizer_step':offset+s,'branch_step':s,'tokens_seen':starttokens+s*32768})
   for t in a['training']:
    e=event(t['step']);e['train/weighted_batch_loss']=t['weighted_batch_loss'];e['train/learning_rate']=t['lr']
    if 'seconds_since_process_start' in t:e['perf/process_elapsed_seconds']=t['seconds_since_process_start']
   for h in a['history']:event(h['step']).update(aggregates(h['evaluation']))
   size=name.split('-')[0];v=base/f'{name}-verification.json';verified=v.exists() and read(v).get('strict_reload',False)
   config={'model_size':size,'seed':6200,'context_length':4096,'effective_batch_tokens':32768,'initialization':'restored original model/FP32 masters/Adam/RNG' if cont else 'fresh; identical initial weights across rates','training_objective':'lowercase0.1 weighted next-character loss','evaluation_numerics':'BF16 optimizer-managed parameter layout with FFT64 reference convolution','evaluation_panel':'319 frozen validation records;195 source groups; padding/EOD excluded','protocol_sha256':a.get('protocol_sha256'),'training_tokens_before_run':starttokens,'data_order_seed':6231 if cont else 6250,'data_exposure':'repeat original corpus' if cont else 'one shuffled pass of original100M corpus'}
   if cont:config['schedule']='constant6e-5' if name.endswith('low') else 'ramp6e-5 to3e-4 over100updates; then hold'
   else:config.update(peak_lr=a['peak_lr'],warmup_updates=31,schedule='linear warmup then cosine to10% of peak',total_updates=3051)
   summary={'strict_reload_verified':verified,'final_validation_nll':a['history'][-1]['evaluation']['validation']['ordinary_nll'],'training_updates':a.get('steps',a.get('total_steps'))}
   if verified:summary['checkpoint_replay_max_record_mean_nll_difference']=read(v)['full_validation_replay_max_record_mean_nll_difference' if cont else 'max_record_mean_nll_difference']
   add(name,group,config,[by_step[k] for k in sorted(by_step)],summary,[p,v,base/'protocol.json',base/f'{name}-complete.json'])
 # Tiny fitting diagnostics: unseen rows also came from training, not a validation benchmark.
 for size in ['5m','100m']:
  p=root/f'reports/training-checks-v1/tiny-{size}.json'
  if not p.exists():continue
  a=read(p);events=[]
  for h in a['history']:events.append(dict(optimizer_step=h['step'],tokens_seen=h['step']*8192,**aggregates(h['evaluation'])))
  add('tiny-fit-'+size,'tiny-fitting-diagnostics',{'model_size':size,'seed':6200,'training_sequences':2,'context_length':4096,'microbatch':1,'gradient_accumulation':2,'evaluation_numerics':'native BF16/FFT32','interpretation':'Memorization sanity test; unseen diagnostic rows are separate training records, not held-out population evaluation.'},events,{'sanity_target_met':a['sanity_target_met']},[p,root/'reports/training-checks-v1/protocol.json'])
 # Adapted CNN.
 p=root/'reports/cnn-final/history.json'
 if p.exists():
  a=read(p);events=[]
  for h in a:
   e={'optimizer_step':h['epoch'],'epoch':h['epoch'],'train/binary_cross_entropy':h['training_loss'],'eval/selection_score':h['selection_score'],'perf/elapsed_seconds':h['elapsed_seconds']}
   for model,x in h.get('project_calibration',{}).items():
    for key in ['mixture_weighted_stratified_auc','pooled_auc']:e[f'eval/project_calibration/{model}/{key}']=x[key]
   for key in ['macro_auc','pooled_pair_auc']:e[f'eval/external_calibration/{key}']=h['external_calibration'][key]
   events.append(e)
  add('adapted-cnn','adapted-cnn',{'model_family':'binary DNA discriminator','selection':'calibration only','metric_notes':'CNN binary loss and calibrationAUROC, distinct from language-model next-character losses.'},events,{'epochs':len(events)},[p,root/'reports/cnn-final/protocol.json'],'epoch')
 # All original benchmark CNN folds, using saved ten-epoch logs.
 for cp in sorted((root/'reports/cnn-original-v1/folds').glob('*/complete.json')):
  index=cp.parent.name;log=root/f'logs/cnn-original-v1/fold-{index}.log';rp=cp.with_name('result.json')
  if not log.exists() or not rp.exists():continue
  c=read(cp);result=read(rp);events=[]
  for line in log.read_text().splitlines():
   m=re.search(r'epoch (\d+)/(\d+) \| loss=('+number+r') \| calib AUROC=('+number+r')',line)
   if m:events.append({'optimizer_step':int(m[1]),'epoch':int(m[1]),'train/binary_cross_entropy':float(m[3]),'eval/calibration_auroc':float(m[4])})
  if not events:continue
  summary={'test/'+k:v for k,v in result.items() if isinstance(v,(int,float))};summary['strict_reload_verified']=c['strict_reload'];summary['training_seconds']=c['seconds']
  config=dict(c['task'],seed=c['seed'],parameters=c['parameters'],model_family='original benchmark binaryCNN',epochs=10,input_length=1024,width=96,dilations=[1,2,2,4],batch_size=8,training_chunks=4,learning_rate=.0003,weight_decay=.0001,optimizer='Adam',calibration_fraction=.1,protocol_sha256=c['protocol_sha256'],history_precision='Loss and calibrationAUROC rounded to4 decimal places in original logs',reproduction='Procedural reproduction; original commands/RNG initialization incomplete, not bitwise published-number replication')
  add('cnn-fold-'+index+'-'+c['task']['domain']+'-'+c['task']['holdout'],'original-cnn-reproduction',config,events,summary,[cp,rp,log],'epoch')
 args.output.parent.mkdir(parents=True,exist_ok=True)
 with args.output.open('w') as f:
  for r in runs:f.write(json.dumps(r,allow_nan=False)+'\n')
 print('EXTRACTED',len(runs),'runs',dict(collections.Counter(r['group'] for r in runs)),'events',sum(len(r['events']) for r in runs),flush=True)
if __name__=='__main__':main()
