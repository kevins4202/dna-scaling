"""Independently verify full-panel aggregates and report the original three rates."""
import pathlib,json,hashlib,math,collections
ROOT=pathlib.Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-5m-midpoint-v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=read(OUT/'protocol.json');ph=sha(OUT/'protocol.json');results=[]
for t in p['trials']:
 out=OUT/t['name'];c=read(out/'complete.json');r=read(out/'result.json');v=read(out/'verification.json');e=r['evaluation']
 assert c['complete'] and c['protocol_sha256']==r['protocol_sha256']==v['protocol_sha256']==ph
 assert v['result_sha256']==sha(out/'result.json') and c['verification_sha256']==sha(out/'verification.json')
 assert v['max_mean_nll_difference']<1e-6 and v['optimizer_updates']==0
 assert len(e['records'])==4096 and e['tokens']==16773120
 groups=collections.defaultdict(list)
 for row in e['records']:assert math.isfinite(row['nll_sum']);groups[row['group']].append(row['nll_sum']/row['tokens'])
 assert len(groups)==512 and all(len(a)==8 for a in groups.values())
 macro=math.fsum(math.fsum(a)/len(a) for a in groups.values())/512;assert abs(macro-e['genome_macro_nll'])<1e-12
 results.append({'trial':t['name'],'checkpoint_step':1500,'training_tokens':49152000,'validation_nll':macro,'accuracy':e['accuracy'],'perplexity':math.exp(macro),'strict_reload':True,'full_validation_records':4096})
results.sort(key=lambda x:float(x['trial'].split('lr')[1]));summary={'complete':True,'protocol_sha256':ph,'results':results,'scope':'original 3 LR runs; existing step1500 checkpoints, 49.152M training tokens; not retrained50M-budget runs'}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
text='# Original 5M LR trials at the saved midpoint\n\nStep 1,500 is 49,152,000 training tokens, the nearest saved checkpoint to 50M. Same full GTDB validation panel: 512 genomes, 4,096 windows, ordinary full-vocabulary next-base loss. No optimizer updates.\n\n| Peak LR | Validation NLL (nats) | Accuracy |\n|---|---:|---:|\n'
for r in results:text+=f"| {r['trial'].split('lr')[1]} | {r['validation_nll']:.9f} | {r['accuracy']:.4%} |\n"
text+='\nAll checkpoint values were restored through the native optimizer layout. Saved quick-panel replay and independent fresh-process replay passed the unchanged 1e-6 per-window mean-NLL limit. The initial 100M-token cosine schedule is retained; these are midpoint measurements, not completed independently scheduled50M-token trials.\n'
(OUT/'RESULTS.md').write_text(text);(OUT/'complete.json').write_text(json.dumps({'complete':True,'trials':3,'summary_sha256':sha(OUT/'summary.json'),'report_sha256':sha(OUT/'RESULTS.md'),'protocol_sha256':ph},indent=2)+'\n');print(json.dumps(results),flush=True)
