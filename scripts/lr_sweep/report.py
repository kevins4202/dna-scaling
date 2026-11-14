import collections,math
import numpy as np
from common import *

def paired(a,b):
 assert len(a['records'])==len(b['records'])
 groups=collections.defaultdict(lambda:collections.defaultdict(lambda:np.zeros(2)))
 for x,y in zip(a['records'],b['records']):
  for k in ['id','tokens','group','category']:assert x[k]==y[k]
  groups[x['category']][x['group']]+=np.array([y['nll_sum']-x['nll_sum'],x['tokens']])
 rng=np.random.default_rng(6253);samples=np.zeros(2000)
 for category,values in sorted(groups.items()):
  v=np.stack(list(values.values()));ix=rng.integers(0,len(v),size=(2000,len(v)));s=v[ix].sum(axis=1);samples+=v[:,1].sum()/a['tokens']*s[:,0]/s[:,1]
 return {'delta_nll':b['ordinary_nll']-a['ordinary_nll'],'interval95':np.quantile(samples,[.025,.975]).tolist(),'bootstrap_draws':2000,'seed':6253,'limits':'Paired category-stratified source-group intervals, exploratory and unadjusted; excludes training-seed variability.'}
def main():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 result={};best={};comparisons={};complete=True
 for size in STEPS:
  finished={}
  for label,peak in RATES.items():
   name=size+'-'+label;p=OUT/f'{name}-progress.json'
   if not p.exists():complete=False;continue
   r=read(p);verified=(OUT/f'{name}-complete.json').exists();complete &= verified
   result[name]={'complete':verified,'peak_lr':peak,'steps':r['total_steps'],'history':[{'step':x['step'],'processed_tokens':x['processed_tokens'],'validation_nll':x['evaluation']['validation']['ordinary_nll'],'training_panel_nll':x['evaluation']['train_fixed']['ordinary_nll']} for x in r['history']]}
   if verified:
    completion=read(OUT/f'{name}-complete.json');assert completion['protocol_sha256']==sha(OUT/'protocol.json')
    assert completion['progress_sha256']==sha(p) and completion['verification_sha256']==sha(OUT/f'{name}-verification.json')
    v=read(OUT/f'{name}-verification.json');assert v['max_record_mean_nll_difference']<1e-6
    assert v['protocol_sha256']==sha(OUT/'protocol.json') and v['optimizer_step']==STEPS[size]
    finished[name]=r['history'][-1]['evaluation']['validation']
  if len(finished)==3:
   best[size]=min(finished,key=lambda k:finished[k]['ordinary_nll']);reference=finished[size+'-lr3e-4'];comparisons[size]={name:paired(reference,x) for name,x in finished.items()}
 write(OUT/'summary.json',{'complete':complete and len(result)==6,'trials':result,'best_final_validation_rate_per_size':best,'paired_final_comparisons_vs_lr3e4':comparisons,'protocol_sha256':sha(OUT/'protocol.json'),'limits':'Unequal token budgets across sizes; these results do not isolate parameter-count effects or establish compute optimality. No test evaluation. One training seed.'})
 fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for ax,size in zip(axes,STEPS):
  for label in RATES:
   name=size+'-'+label
   if name in result:
    h=result[name]['history'];ax.plot([x['processed_tokens']/1e6 for x in h],[x['validation_nll'] for x in h],marker='o',label=label)
  ax.set(title=f'{size}: held-out next-character loss',xlabel='Processed tokens (millions)',ylabel='Ordinary NLL (nats)');ax.grid(alpha=.2)
  if ax.lines:ax.legend()
 fig.savefig(OUT/'learning-curves.png',dpi=160);plt.close(fig)
 lines=['# Expanded-data learning-rate sweep','',f"Verified completion: {sum(x['complete'] for x in result.values())}/6 trials.",'','Fresh seed6200; peak-LR grid 1e-4/3e-4/6e-4. Linear1% warmup and cosine decay to10% of peak. Roughly100M tokens for5M and2B for100M. Ordinary NLL on frozen319-record validation panel with referenceFFT64 and optimizer-managed BF16 layout. Original test content is used only for leakage screening.','', '| Trial | Verified | Latest processed tokens | Latest validation NLL |','|---|---|---:|---:|']
 for name,r in result.items():
  if r['history']:
   h=r['history'][-1];lines.append(f"| {name} | {r['complete']} | {h['processed_tokens']:,} | {h['validation_nll']:.9f} |")
 lines += ['',f'Best final validation rate within each model size: {best}.','', 'All rates are reported. Unequal model-size budgets and schedules preclude a pure parameter-count comparison. These exploratory budgets are not established DNA compute optima. Whole-source-group paired intervals, when all three trials finish, are exploratory and unadjusted. One seed does not measure training-seed uncertainty. Sampling, overlap-detection and taxonomic limits are retained in design.json.','']
 (OUT/'RESULTS.md').write_text('\n'.join(lines))
 if complete and len(result)==6:
  guard();initial={}
  for size in STEPS:
   values=[read(OUT/f'{size}-{label}-initial.json')['initial_parameter_buffer_sha256'] for label in RATES];assert len(set(values))==1;initial[size]=values[0]
  write(OUT/'complete.json',{'complete':True,'six_trials_verified':True,'initial_digests_by_size':initial,'data_protocol_sha256':sha(OUT/'protocol.json'),'summary_sha256':sha(OUT/'summary.json'),'trial_completion_sha256':{name:sha(OUT/f'{name}-complete.json') for name in result},'no_test_performance_evaluation':True})
 print('SWEEP_REPORT',sum(x['complete'] for x in result.values()),'of6',flush=True)
if __name__=='__main__':main()
