"""Independently reconstruct the primary aggregate before marking completion."""
import collections,math
from common import ROOT,OUT,DATA,read,write,sha,rows,guard
p=guard();r=read(OUT/'result.json');v=read(OUT/'verification.json');ph=sha(OUT/'protocol.json')
assert r['protocol_sha256']==v['protocol_sha256']==ph and v['result_sha256']==sha(OUT/'result.json')
assert len(v['replay'])==3 and all(x['mean_nll_difference']<1e-6 for x in v['replay'])
panel=rows(DATA/'validation.jsonl');records=r['evaluation']['records'];assert len(panel)==len(records)==4096
groups=collections.defaultdict(list);tokens=0;loss=0;correct=0
for i,(row,rec) in enumerate(zip(panel,records)):
 assert rec['id']==row['id'] and rec['tokens']==4095 and rec['group']==row['source_shard']+'::'+str(row['source_row'])
 assert read(OUT/'windows'/f'{i:04d}.json')['record']==rec
 assert math.isfinite(rec['nll_sum']) and rec['independent_ce_max_abs_difference']<2e-6
 groups[rec['group']].append(rec['nll_sum']/rec['tokens']);tokens+=rec['tokens'];loss+=rec['nll_sum'];correct+=rec['correct']
assert len(groups)==512 and all(len(a)==8 for a in groups.values())
macro=math.fsum(math.fsum(a)/len(a) for a in groups.values())/len(groups)
assert abs(macro-r['evaluation']['genome_macro_nll'])<1e-12 and abs(loss/tokens-r['evaluation']['ordinary_nll'])<1e-12
text=f'''# Released Evo 2 7B on fixed GTDB validation\n\n| Metric | Result |\n|---|---:|\n| Genome macro next-base NLL (nats, lower is better) | {macro:.9f} |\n| Token-weighted next-base NLL | {loss/tokens:.9f} |\n| Perplexity | {math.exp(macro):.6f} |\n| Next-base accuracy | {correct/tokens:.6%} |\n| Validation genomes | 512 |\n| Windows | 4,096 |\n| Scored next-base targets | {tokens:,} |\n\nExact fixed GTDB validation windows used by the smaller models; full 512-token vocabulary, no ACGT renormalization, ordinary unweighted CE, context 4096, batch 1, no BOS/cache. Native BF16 parameter policies, reference long FFT64, and direct causal FP64 128-tap medium convolution (same weights and native output dtype); the rejected FFT-medium path failed the unchanged causality check. Preflight and completion probes passed. Independent CE and fresh-load replay checks passed. The test split was not evaluated.\n\nThis is an external pretrained reference with a different training history and budget. Its pretraining may contain these genomes; this is not guaranteed heldout for 7B or a controlled size-only scaling comparison.\n'''
(OUT/'RESULTS.md').write_text(text)
write(OUT/'complete.json',{'complete':True,'model':'evo2_7b_base','windows':4096,'genomes':512,'tokens':tokens,'genome_macro_nll':macro,'ordinary_nll':loss/tokens,'perplexity':math.exp(macro),'accuracy':correct/tokens,'protocol_sha256':ph,'result_sha256':sha(OUT/'result.json'),'verification_sha256':sha(OUT/'verification.json'),'report_sha256':sha(OUT/'RESULTS.md'),'strict_reload':True,'no_training':True,'pretraining_overlap':'unknown'})
print('VERIFIED_COMPLETE',macro,flush=True)
