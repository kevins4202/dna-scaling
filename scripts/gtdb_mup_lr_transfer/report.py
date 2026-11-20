"""Matched LR curves and paired genome uncertainty; never starts a size/data grid."""
from pathlib import Path
import json,math,hashlib,os,sys,collections
from register import ROOT,OUT,read,sha,verify_completed

def main():
 import numpy as np
 p=read(OUT/'protocol.json');items=[]
 for r in p['reused_verified_cells']:
  d=verify_completed(r,verify_checkpoints=False);items.append(d)
 for name,c in p['new_trials'].items():
  path=OUT/f"w{c['width']}"/name
  if (path/'complete.json').exists():
   items.append(verify_completed({'width':c['width'],'base_peak_lr':c['base_peak_lr'],'path':str(path.relative_to(ROOT))},verify_checkpoints=False))
  elif (path/'numerical-failure.json').exists():items.append({'width':c['width'],'base_peak_lr':c['base_peak_lr'],'path':str(path.relative_to(ROOT)),'numerical_failure':read(path/'numerical-failure.json')})
  else:raise RuntimeError('Missing verified endpoint or recorded numerical failure: '+name)
 panel=[json.loads(x) for x in (ROOT/'data/gtdb-study-v1/validation.jsonl').read_text().splitlines() if x.strip()]
 domains_by_id={r['id']:r['kingdom'] for r in panel};group_domains={};arrays={};curves=[]
 for item in items:
  if 'numerical_failure' in item:continue
  folder=ROOT/item['path'];endpoint=read(folder/'eval-step3051-validation.json')['evaluation'];g=collections.defaultdict(list)
  for r in endpoint['records']:
   g[r['group']].append(r['nll_sum']/r['tokens']);d=domains_by_id[r['id']]
   if r['group'] in group_domains:assert group_domains[r['group']]==d
   group_domains[r['group']]=d
  means={k:sum(v)/len(v) for k,v in g.items()};assert len(means)==512
  if arrays:assert set(means)==set(next(iter(arrays.values())))
  arrays[(item['width'],item['base_peak_lr'])]=means
  for f in folder.glob('eval-step*-validation.json'):
   r=read(f);curves.append({'width':item['width'],'base_peak_lr':item['base_peak_lr'],'targets':r['processed_tokens'],'validation_nll':r['evaluation']['genome_macro_nll']})
 best={w:min([i for i in items if i['width']==w and 'numerical_failure' not in i],key=lambda i:(i['final_validation_nll'],i['base_peak_lr']))['base_peak_lr'] for w in [224,512]}
 transferred=best[224];key=(512,transferred);regret=None
 if key in arrays:
  keys=sorted(arrays[key]);delta=np.array([arrays[key][k]-arrays[(512,best[512])][k] for k in keys])
  rng=np.random.default_rng(6220);strata={d:np.array([j for j,k in enumerate(keys) if group_domains[k]==d]) for d in set(group_domains.values())}
  samples=[]
  for _ in range(2000):
   draws=np.concatenate([rng.choice(ids,size=len(ids),replace=True) for d,ids in sorted(strata.items())]);samples.append(float(delta[draws].mean()))
  regret={'selected_5M_base_lr':transferred,'selected_26M_base_lr':best[512],'delta_nll_transferred_minus_best26':float(delta.mean()),'paired_genome_bootstrap95':np.quantile(samples,[.025,.975]).tolist(),'seed':6220,'draws':2000,'strata':{k:len(v) for k,v in strata.items()},'caveat':'Exploratory unadjusted interval after selecting rates; evaluation-genome uncertainty only, not initialization variability.'}
 result={'status':'all8_verified' if all('numerical_failure' not in i for i in items) else 'completed_with_numerical_failure','full_grid_launch_allowed':False,'trials':sorted(items,key=lambda x:(x['width'],x['base_peak_lr'])),'best_observed_base_lr':{str(k):v for k,v in best.items()},'same_best_observed_rate':best[224]==best[512],'transfer_regret':regret,'curves':curves,'interpretation':'Four-rate, two-width, single-seed100M-token comparison. Same best observed baseLR supports transfer at this recipe; different winners or instability need inspection. No universal transfer or larger-grid authorization.'}
 (OUT/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(12,4.5))
 for ax,w in zip(axes,[224,512]):
  complete=sorted([i for i in items if i['width']==w and 'numerical_failure' not in i],key=lambda i:i['base_peak_lr'])
  ax.plot([i['base_peak_lr'] for i in complete],[i['final_validation_nll'] for i in complete],'-o')
  for i in complete:ax.annotate(f"{i['final_validation_nll']:.5f}",(i['base_peak_lr'],i['final_validation_nll']),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
  failed=[f"{i['base_peak_lr']:g}" for i in items if i['width']==w and 'numerical_failure' in i]
  ax.set_title(('5.22M' if w==224 else '26.09M')+(f" | unstable: {','.join(failed)}" if failed else ''));ax.set_xscale('log');ax.set_xlabel('Base peak LR');ax.set_ylabel('Full-validation NLL');ax.grid(alpha=.2)
 fig.suptitle('Official muP LR transfer | same100M targets, seed6200');fig.tight_layout();fig.savefig(OUT/'lr-transfer.png',dpi=180);plt.close(fig)
 import wandb
 rid=hashlib.sha256(('matched-lr-report/'+sha(OUT/'protocol.json')).encode()).hexdigest()[:16]
 run=wandb.init(entity='ksong_',project='dna-scaling',id=rid,name='official-mup-lr-transfer-comparison',group='gtdb-official-mup-lr-transfer-v2',job_type='comparison',resume='allow',config={'full_grid_launch_allowed':False,'base_rates':[.0001,.0003,.001,.003],'widths':[224,512],'targets':99975168,'seed':6200},settings=wandb.Settings(disable_code=True,disable_git=True,console='off',x_disable_stats=True))
 table=wandb.Table(columns=['width','parameters','base_peak_lr','matrix_peak_lr','full_validation_nll','status'])
 for i in result['trials']:table.add_data(i['width'],{224:5223358,512:26094880}[i['width']],i['base_peak_lr'],i['base_peak_lr']*224/i['width'],i.get('final_validation_nll'), 'numerical_failure' if 'numerical_failure' in i else 'verified')
 run.log({'comparison':table,'lr_curves':wandb.Image(str(OUT/'lr-transfer.png'))});run.summary.update({'status':result['status'],'same_best_observed_rate':result['same_best_observed_rate'],'best_5M_base_lr':best[224],'best_26M_base_lr':best[512],'full_grid_launch_allowed':False})
 artifact=wandb.Artifact('matched-mup-lr-transfer',type='comparison');artifact.add_file(str(OUT/'comparison.json'));artifact.add_file(str(OUT/'protocol.json'));run.log_artifact(artifact)
 (OUT/'report-wandb.json').write_text(json.dumps({'id':run.id,'url':run.url},indent=2)+'\n');run.finish()
 print(json.dumps({'status':result['status'],'best_base_lr':best,'full_grid_launch_allowed':False}))
if __name__=='__main__':main()
