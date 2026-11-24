from pathlib import Path
import json,collections,numpy as np
R=Path(__file__).resolve().parents[2];O=R/'reports/gtdb-lr-ranking-v1';O.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def genome_means(path):
 x=read(path);x=x.get('evaluation',x);a=collections.defaultdict(list)
 for v in x['records']:a[v['group']].append(v['nll_sum']/v['tokens'])
 return {k:float(np.mean(v)) for k,v in a.items()}
panel=[json.loads(x) for x in (R/'data/gtdb-study-v1/validation.jsonl').read_text().splitlines() if x.strip()];kingdom={x['category']+'::'+x['assembly']:x['kingdom'] for x in panel}
def comparison(label,a,b):
 a,b=genome_means(a),genome_means(b);assert a.keys()==b.keys();keys=sorted(a);delta=np.array([a[k]-b[k] for k in keys]);groups=collections.defaultdict(list)
 for i,k in enumerate(keys):groups[kingdom[k]].append(i)
 rng=np.random.default_rng(6220);bs=np.zeros(10000)
 for inds in groups.values():
  inds=np.array(inds);bs+=delta[rng.choice(inds,size=(10000,len(inds)),replace=True)].sum(axis=1)/len(keys)
 return {'comparison':label,'difference_A_minus_B':float(delta.mean()),'genomes':len(keys),'genomes_A_lower':int((delta<0).sum()),'strata':{k:len(v) for k,v in groups.items()},'paired_genome_bootstrap_95_percent_interval':np.quantile(bs,[.025,.975]).tolist(),'mean_A':float(np.mean(list(a.values()))),'mean_B':float(np.mean(list(b.values())))}
def final(study,name,step=3051,panel='validation'):return R/'reports'/study/name/f'eval-step{step}-{panel}.json'
s='gtdb-5m-lr-v1';w='gtdb-5m-lr-wd-v1';edge='gtdb-5m-lr-edge-v1'
best=final(w,'5m-lr3e-3-wd1e-1')
comparisons=[comparison('LR3e-3 WD0.1 vs LR1e-3 WD0.1',best,final(s,'5m-lr1e-3')),comparison('LR3e-3 WD0.1 vs LR3e-3 WD0.01',best,final(w,'5m-lr3e-3-wd1e-2')),comparison('LR1e-2 WD0.1 vs LR3e-3 WD0.1',final(edge,'5m-lr1e-2-wd1e-1'),best),comparison('LR3e-3 WD0.1 final vs step2000',best,final(w,'5m-lr3e-3-wd1e-1',2000)),comparison('LR1e-2 final vs step3000 quick panel',final(edge,'5m-lr1e-2-wd1e-1',3051,'validation-quick'),final(edge,'5m-lr1e-2-wd1e-1',3000,'validation-quick'))]
rank=[]
for rate in ['1e-4','3e-4','1e-3']:
 name='5m-lr'+rate;p=R/'reports/gtdb-5m-midpoint-v1'/name/'result.json'
 rank.append({'size':'5M','lr':rate,'midpoint_full':read(p)['evaluation']['genome_macro_nll'],'final_full':read(final(s,name))['evaluation']['genome_macro_nll']})
for rate in ['3e-4','6e-4','1e-3']:
 name='100m-lr'+rate;p=final('gtdb-100m-v1',name,30518);q=final('gtdb-100m-v1',name,61035)
 rank.append({'size':'100M','lr':rate,'midpoint_full':read(p)['evaluation']['genome_macro_nll'],'final_full':read(q)['evaluation']['genome_macro_nll'] if q.exists() else None,'verified_complete':(q.parent/'complete.json').exists()})
mid=R/'reports/gtdb-5m-rank-check-v1/5m-lr3e-3-wd1e-1/result.json'
if mid.exists():
 assert (mid.parent/'complete.json').exists(), 'Midpoint must pass fresh-process replay first'
 rank.append({'size':'5M','lr':'3e-3','midpoint_full':read(mid)['evaluation']['genome_macro_nll'],'final_full':read(best)['evaluation']['genome_macro_nll']})
result={'rankings':rank,'comparisons':comparisons,'method':'10000 paired whole-genome bootstrap resamples stratified by kingdom, seed6220; mean loss differences; 95% percentile intervals; exploratory unadjusted and conditional on one training seed. Genomes are the resampling units, not bases/windows. Does not capture phylogenetic dependence or initialization/data-order uncertainty.'}
sources=[Path(__file__),R/'data/gtdb-study-v1/validation.jsonl']
for study,name,step in [(s,'5m-lr1e-3',3051),(w,'5m-lr3e-3-wd1e-1',3051),(w,'5m-lr3e-3-wd1e-2',3051),(edge,'5m-lr1e-2-wd1e-1',3051),(w,'5m-lr3e-3-wd1e-1',2000)]:sources.append(final(study,name,step))
import hashlib
result['files_sha256']={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
(O/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
