"""Merge fixed independent shards and verify cross-GPU agreement on common windows."""
from common import ROOT,OUT,DATA,read,write,sha,rows,guard,aggregate
p=guard();ph=sha(OUT/'protocol.json');panel=rows(DATA/'validation.jsonl');records=[];shards=[]
for i in range(4):
 r=read(OUT/f'shard{i}.json');assert r['protocol_sha256']==ph and len(r['records'])==1024;shards.append(r)
 expected=[x['id'] for j,x in enumerate(panel) if j%4==i];assert [x['id'] for x in r['records']]==expected
for i,row in enumerate(panel):
 r=read(OUT/'windows'/f'{i:04d}.json');assert r['protocol_sha256']==ph and r['record']['id']==row['id'];records.append(r['record'])
by_id={r['id']:r for r in records};cross=[]
for shard in shards:
 for probe in shard['probes']:
  delta=abs(probe['nll_sum']-by_id[probe['id']]['nll_sum'])/probe['tokens'];assert delta<1e-6,delta
  cross.append({'shard':shard['metadata']['shard'],'physical_gpu':shard['metadata']['physical_gpu'],'id':probe['id'],'mean_nll_difference':delta})
evaluation=aggregate(records,panel);quick_ids={r['id'] for r in rows(DATA/'validation-quick.jsonl')};quick=aggregate([r for r in records if r['id'] in quick_ids],panel)
assert evaluation['genomes']==512 and evaluation['tokens']==4096*4095
write(OUT/'result.json',{'model':'evo2_7b_base','evaluation':evaluation,'quick_evaluation':quick,'metadata':[s['metadata'] for s in shards],'probes':[x for s in shards for x in s['probes']],'cross_gpu_checks':cross,'protocol_sha256':ph,'checkpoint_hash_unchanged':True})
print('GTDB7B_COMPLETE',evaluation['genome_macro_nll'],evaluation['perplexity'],flush=True)
