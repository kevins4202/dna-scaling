"""Log verified midpoint validation scalars using the existing W&B account."""
import pathlib,json,hashlib,os
import wandb
ROOT=pathlib.Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-5m-midpoint-v1'
s=json.loads((OUT/'summary.json').read_text());c=json.loads((OUT/'complete.json').read_text());assert c['complete'] and hashlib.sha256((OUT/'summary.json').read_bytes()).hexdigest()==c['summary_sha256']
os.environ['WANDB_BASE_URL']='https://api.forge.coreweave.com';receipts=[]
for r in s['results']:
 runid=hashlib.sha256((s['protocol_sha256']+'/'+r['trial']).encode()).hexdigest()[:16]
 run=wandb.init(entity='ksong_',project='dna-scaling',id=runid,name='gtdb-'+r['trial']+'-49m-evaluation',group='gtdb-5m-midpoint-v1',job_type='checkpoint-evaluation',resume='allow',config={'model_parameters':5413780,'trial':r['trial'],'checkpoint_step':1500,'training_tokens':49152000,'validation_genomes':512,'validation_windows':4096,'protocol_sha256':s['protocol_sha256'],'objective':'ordinary unweighted full-vocabulary next-base CE in nats','schedule_scope':'midpoint of original100M-token cosine run, not retrained50M-budget model','optimizer_updates_in_evaluation':0},settings=wandb.Settings(disable_code=True,disable_git=True,console='off',x_disable_stats=True))
 metrics={'tokens_seen':49152000,'optimizer_step':1500,'eval/validation/genome_macro_nll':r['validation_nll'],'eval/validation/perplexity':r['perplexity'],'eval/validation/accuracy':r['accuracy']}
 run.log(metrics);run.summary.update(dict(metrics,strict_native_reload=True,verified_complete=True));receipts.append({'trial':r['trial'],'id':runid,'url':run.url});run.finish()
(OUT/'wandb.json').write_text(json.dumps(receipts,indent=2)+'\n');print(json.dumps(receipts))
