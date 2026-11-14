import collections,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import ROOT,OUT,sha,write

def paired_delta(base,other,draws=2000):
 a={r['id']:r for r in base['records']};b={r['id']:r for r in other['records']};assert a.keys()==b.keys()
 cats=collections.defaultdict(lambda:collections.defaultdict(lambda:np.zeros(2)))
 for key,x in a.items():
  y=b[key];assert x['tokens']==y['tokens'] and x['group']==y['group'] and x['category']==y['category']
  cats[x['category']][x['group']]+=np.array([y['nll_sum']-x['nll_sum'],x['tokens']])
 rng=np.random.default_rng(6242);samples=np.zeros(draws);details={}
 for cat,groups in sorted(cats.items()):
  values=np.stack(list(groups.values()));weight=values[:,1].sum()/base['tokens'];idx=rng.integers(0,len(values),size=(draws,len(values)))
  sampled=values[idx].sum(axis=1);samples+=weight*sampled[:,0]/sampled[:,1]
  details[cat]={'source_groups':len(values),'tokens':int(values[:,1].sum()),'delta_nll':float(values[:,0].sum()/values[:,1].sum())}
 return {'delta_nll':other['ordinary_nll']-base['ordinary_nll'],'interval95':np.quantile(samples,[.025,.975]).tolist(),'categories':details,'bootstrap_draws':draws,'bootstrap_seed':6242,'intervals':'paired source-group/category-stratified, exploratory and unadjusted'}

def main():
 protocol=json.loads((OUT/'protocol.json').read_text());ph=sha(OUT/'protocol.json')
 result={};complete=True
 for name in ['5m-low','100m-low','5m-high','100m-high']:
  final=OUT/f'{name}.json';progress=OUT/f'{name}-progress.json'
  path=final if final.exists() else progress
  if not path.exists():complete=False;continue
  r=json.loads(path.read_text());assert r['protocol_sha256']==ph
  base=r['history'][0]['evaluation']['validation'];rows=[]
  for h in r['history']:
   e=h['evaluation'];rows.append({'step':h['step'],'extra_tokens':h['extra_tokens'],'total_tokens':h['total_tokens'],'validation_nll':e['validation']['ordinary_nll'],'training_panel_nll':e['train_fixed']['ordinary_nll'],'validation_weighted_nll':e['validation']['weighted_nll'],'change':paired_delta(base,e['validation'])})
  result[name]={'complete':final.exists(),'checkpoints':rows};complete &= final.exists()
 write(OUT/'summary.json',{'complete':complete,'branches':result,'protocol_sha256':ph,'note':'No original test-set evaluation; primary ordinary NLL on fixed full validation split, reference FFT64; additional repeated exposure only.'})
 fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
 for name,branch in result.items():
  color='#2563eb' if name.startswith('5m-') else '#dc2626';style='-' if name.endswith('low') else '--';xs=[x['extra_tokens']/1e6 for x in branch['checkpoints']]
  axes[0].plot(xs,[x['validation_nll'] for x in branch['checkpoints']],style,marker='o',color=color,label=name)
  axes[1].plot(xs,[x['training_panel_nll'] for x in branch['checkpoints']],style,marker='o',color=color,label=name)
 axes[0].set(title='Fixed validation split',xlabel='Additional processed tokens (millions)',ylabel='Ordinary next-character NLL (nats)')
 axes[1].set(title='Fixed training diagnostic',xlabel='Additional processed tokens (millions)',ylabel='Ordinary next-character NLL (nats)')
 for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
 fig.savefig(OUT/'learning-curves.png',dpi=180);plt.close(fig)
 lines=['# Limited learning-rate and training-budget results','',f'Status: {"all four branches complete" if complete else "in progress; partial results"}.','', 'Each branch starts at 99,975,168 processed tokens with original optimizer state. Low LR is constant 0.00006; high LR ramps to 0.0003 over100 updates. Additional tokens repeat the existing corpus. Evaluation uses ordinary full-vocabulary NLL with float64 FFT reference on all319 validation records/195 source groups, excluding padding and EOD targets. Lower is better.','', '| Branch | Additional tokens | Validation NLL | Change from its baseline | Exploratory paired95% interval | Training-panel NLL |','|---|---:|---:|---:|---|---:|']
 for name,r in result.items():
  for x in r['checkpoints']:
   lo,hi=x['change']['interval95'];lines.append(f"| {name} | {x['extra_tokens']:,} | {x['validation_nll']:.6f} | {x['change']['delta_nll']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {x['training_panel_nll']:.6f} |")
 lines += ['', 'Negative change means validation improvement. Intervals resample whole source groups within categories, use2000 draws/seed6242, and are unadjusted across four branches and budgets. The predeclared practical flag is a reduction of at least0.001 nats. One seed and32.8% extra exposure cannot establish convergence, global learning-rate optimality, or a scaling law. A null finding also does not test the benefit of more unique DNA. All four branches are reported without original test-set tuning.','','Per-category deltas, source counts, trajectories and hash-bound evidence are retained in summary.json and per-branch reports. Original checkpoints and optimizer files are preserved. The original CNN and generation results are not modified.','']
 (OUT/'RESULTS.md').write_text('\n'.join(lines))
 if complete and all((OUT/f'{name}-verification.json').exists() for name in result):
  for name in result:
   v=json.loads((OUT/f'{name}-verification.json').read_text())
   assert v['strict_reload'] and v['full_validation_replay_max_record_mean_nll_difference']<1e-6
   assert v['native_optimizer_step_min']==4051 and v['native_optimizer_step_max']==4051
  for n,h in protocol['inputs_sha256'].items():assert sha(ROOT/n)==h,n
  receipts={}
  for name in result:
   for step in [250,500,1000]:
    p=OUT/f'{name}-step{step}-checkpoint.json';r=json.loads(p.read_text());assert r['protocol_sha256']==ph
    for n,h in r['files_sha256'].items():assert sha(ROOT/n)==h,n
    receipts[p.name]=sha(p)
  write(OUT/'verification-final.json',{'complete':True,'all_registered_inputs_unchanged':True,'all_original_model_and_optimizer_hashes_unchanged':True,'four_branches_finished':True,'four_independent_checkpoint_replays_verified':True,'checkpoint_receipts_sha256':receipts,'protocol_sha256':ph,'summary_sha256':sha(OUT/'summary.json')})
 print('BUDGET_REPORT',complete,{k:v['checkpoints'][-1]['change']['delta_nll'] for k,v in result.items()},flush=True)
if __name__=='__main__':main()
