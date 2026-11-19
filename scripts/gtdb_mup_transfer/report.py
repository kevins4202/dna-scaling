"""Report the paired two-rate transfer check; never launch the scaling grid."""
from pathlib import Path
import json,math,collections
import numpy as np
from policy import read,sha
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-25m-mup-transfer-v1'
def analyze():
 selection=read(OUT/'selection.json');ph=sha(OUT/'protocol.json');cases={}
 for label,lr in [('25m-lr1e-3',.001),('25m-lr3e-3',.003)]:
  p=OUT/label;c=read(p/'complete.json');v=read(p/'verification.json')
  assert c['complete'] and c['steps']==3051 and c['processed_tokens']==99975168 and c['protocol_sha256']==ph
  assert c['verification_sha256']==sha(p/'verification.json') and v['strict_reload'] and v['max_window_nll_difference']<1e-6
  result=read(p/'eval-step3051-validation.json')['evaluation'];grouped=collections.defaultdict(list)
  for row in result['records']:grouped[row['group']].append(row['nll_sum']/row['tokens'])
  cases[lr]={'trial':label,'nll':result['genome_macro_nll'],'group_nll':{k:sum(x)/len(x) for k,x in grouped.items()},'completion_sha256':sha(p/'complete.json')}
 transferred=selection['transferred_base_lr'];other=selection['alternative_base_lr'];a=cases[transferred];b=cases[other]
 assert set(a['group_nll'])==set(b['group_nll']) and len(a['group_nll'])==512
 groups=sorted(a['group_nll']);delta=np.array([a['group_nll'][g]-b['group_nll'][g] for g in groups])
 panels=[json.loads(x) for x in (ROOT/'data/gtdb-study-v1/validation.jsonl').read_text().splitlines() if x.strip()]
 domains={r['source_shard']+'::'+str(r['source_row']):r['kingdom'] for r in panels}
 strata={d:np.array([i for i,g in enumerate(groups) if domains[g]==d]) for d in sorted(set(domains.values()))}
 rng=np.random.default_rng(6220);boot=[]
 for _ in range(2000):boot.append(float(np.mean(delta[np.concatenate([rng.choice(idx,size=len(idx),replace=True) for idx in strata.values()])])))
 lo,hi=np.quantile(boot,[.025,.975]);observed=float(delta.mean())
 verdict='supports_same_rate_within_tested_pair' if observed<0 and hi<0 else 'evidence_against_same_rate_within_tested_pair' if observed>0 and lo>0 else 'inconclusive_rate_ranking'
 summary={'complete':True,'transferred_base_lr':transferred,'alternative_base_lr':other,'transferred_25M_nll':a['nll'],'alternative_25M_nll':b['nll'],'difference_transferred_minus_alternative':observed,'paired_genome_bootstrap_95_interval':[float(lo),float(hi)],'bootstrap_replicates':2000,'bootstrap_seed':6220,'verdict':verdict,'limits':'One initialization seed per rate; interval measures evaluation-genome uncertainty, not training-seed uncertainty. Supports only two-rate width transfer at100M tokens, not all training durations or an optimum outside this pair.','full_grid_launch_allowed':False,'full_grid_status':'WAITING_FOR_EXPLICIT_USER_CONFIRMATION','protocol_sha256':ph,'parent_selection_sha256':sha(OUT/'selection.json')}
 (OUT/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n');return summary
if __name__=='__main__':print(json.dumps(analyze(),indent=2))
