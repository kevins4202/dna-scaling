import json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,OUT,guard,sha,write
names=['5m','10m','25m','50m','100m','evo2_7b_base']
p=guard();ph=sha(OUT/'protocol.json');models={name:json.loads((OUT/f'{name}.json').read_text()) for name in names}
for name,r in models.items():
 v=json.loads((OUT/f'{name}-verification.json').read_text())
 assert v['protocol_sha256']==ph and v['result_sha256']==sha(OUT/f'{name}.json')
 assert len(v['replay'])==6 and all(x['mean_nll_difference']<1e-6 for x in v['replay'])
 assert r['protocol_sha256']==ph and r['strict_reload']['strict'] and r['checkpoint_hash_unchanged']
 assert len(r['probes'])==3 and all(x['exact_replay'] for x in r['probes'])
 assert all(x['prefix2048_max_probability_l1']<=1e-6 for x in r['probes']),(name,r['probes'])
 for split in ['validation','test']:
  a=r['splits'][split]['records'];b=models['5m']['splits'][split]['records']
  assert [(x['id'],x['group'],x['tokens']) for x in a]==[(x['id'],x['group'],x['tokens']) for x in b]

def delta(a,b):
 categories={}
 for x,y in zip(a['records'],b['records']):
  cat=categories.setdefault(x['category'],{})
  value=cat.setdefault(x['group'],np.zeros(2));value+=np.array([y['nll_sum']-x['nll_sum'],x['tokens']])
 rng=np.random.default_rng(6242);draws=np.zeros(2000)
 for cat,groups in sorted(categories.items()):
  values=np.stack(list(groups.values()));idx=rng.integers(0,len(values),size=(2000,len(values)));sample=values[idx].sum(axis=1)
  draws+=(values[:,1].sum()/a['tokens'])*sample[:,0]/sample[:,1]
 return {'delta_7b_minus_small':b['ordinary_nll']-a['ordinary_nll'],'interval95':np.quantile(draws,[.025,.975]).tolist()}
comparisons={split:{name:delta(models[name]['splits'][split],models['evo2_7b_base']['splits'][split]) for name in names[:-1]} for split in ['validation','test']}
summary={'models':{name:{'parameters':r['parameters'],'splits':{s:{k:v for k,v in e.items() if k!='records'} for s,e in r['splits'].items()}} for name,r in models.items()},'paired_comparisons':comparisons,'protocol_sha256':ph,'interpretation_limits':p['limits'],'released_training_overlap':'unknown'}
write(OUT/'summary.json',summary)
fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for ax,split in zip(axs,['validation','test']):
 xs=[models[n]['parameters'] for n in names[:-1]];ys=[models[n]['splits'][split]['ordinary_nll'] for n in names[:-1]]
 ax.plot(xs,ys,'o-',label='Original small models (~100M training tokens)',color='#2563eb')
 r=models['evo2_7b_base'];value=r['splits'][split]['ordinary_nll'];ax.scatter([r['parameters']],[value],marker='*',s=150,color='#dc2626',label='Released Evo2 7B (external pretraining)')
 ax.annotate(f'{value:.4f}',(r['parameters'],value),xytext=(0,10),textcoords='offset points',ha='center')
 ax.set(xscale='log',xlabel='Parameters (log scale)',ylabel='Ordinary next-character NLL (nats)',title=split.capitalize());ax.grid(alpha=.2);ax.legend(fontsize=7)
fig.suptitle('Matched DNA loss evaluation: 4096 context, batch 1, frozen checkpoints')
fig.savefig(OUT/'loss-comparison.png',dpi=180);plt.close(fig)
lines=['# Matched loss evaluation','', 'All six frozen models evaluated on the same prepared DNA records, uppercased ASCII inputs/targets, 4096 padded input positions, batch one, and actual within-record next-character targets. Ordinary loss uses the full512 vocabulary and token-weighted aggregation; padding and appended EOD are excluded. Lower is better. Native BF16 runtime with identical process-local float64 FFT transforms; strict checkpoint restoration.','', '| Model | Validation NLL | Test NLL | Test perplexity | Test historical weighted NLL |','|---|---:|---:|---:|---:|']
for name,r in models.items():
 v=r['splits']['validation'];t=r['splits']['test'];lines.append(f"| {name} | {v['ordinary_nll']:.6f} | {t['ordinary_nll']:.6f} | {t['perplexity']:.6f} | {t['weighted_nll']:.6f} |")
lines+=['','The historical lowercase-weighted loss is not standard cross entropy and must not be exponentiated as perplexity. Ambiguous characters/source markers are retained in the primary metric; canonical-only and ACGT-conditional diagnostics are separate in summary.json.','','Paired differences (7B minus small; negative favors7B), category-stratified whole-source-group bootstrap2000/seed6242. Intervals are exploratory and unadjusted.','', '| Small reference | Test difference | 95% interval |','|---|---:|---|']
for name in names[:-1]:
 c=comparisons['test'][name];lo,hi=c['interval95'];lines.append(f"| {name} | {c['delta_7b_minus_small']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |")
lines+=['','This is a matched evaluation, not controlled parameter scaling. Released7B has different pretraining data, exposure, architecture details and history. Small-model train/evaluation source groups are disjoint; overlap with released-model pretraining is unknown. No training or checkpoint selection is performed. Standalone precision-controlled measurements supersede neither archived training logs nor the unresolved continuation-reload check.','']
(OUT/'RESULTS.md').write_text('\n'.join(lines))
write(OUT/'verification-final.json',{'all_six_models_strictly_reloaded':True,'six_fresh_process_replays_verified':True,'all_registered_inputs_unchanged':True,'all_checkpoints_hash_unchanged':True,'all_logits_finite':True,'independent_ce_agreement_max':max(x['independent_ce_max_abs_difference'] for r in models.values() for e in r['splits'].values() for x in e['records']),'three_exact_repeat_and_causality_probes_per_model_passed':True,'causality_max_probability_l1_limit':1e-6,'model_results_sha256':{name:sha(OUT/f'{name}.json') for name in names},'protocol_sha256':ph,'summary_sha256':sha(OUT/'summary.json')})
write(OUT/'complete.json',{'complete':True,'verification_sha256':sha(OUT/'verification-final.json'),'report_sha256':sha(OUT/'RESULTS.md')})
print('MATCHED_VERIFIED_COMPLETE',flush=True)
