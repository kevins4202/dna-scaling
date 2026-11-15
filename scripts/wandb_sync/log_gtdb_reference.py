"""Log verified external-reference scalars, without copying credentials or DNA."""
import hashlib,json,os,pathlib
import wandb
root=pathlib.Path(__file__).resolve().parents[2];out=root/'reports/gtdb-7b-reference-v1'
r=json.loads((out/'complete.json').read_text());assert r['complete'] and r['strict_reload']
p=json.loads((out/'protocol.json').read_text());result=json.loads((out/'result.json').read_text())
assert hashlib.sha256((out/'result.json').read_bytes()).hexdigest()==r['result_sha256']
assert hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest()==r['protocol_sha256']
runid=hashlib.sha256(('gtdb-7b-reference-v1/'+r['protocol_sha256']).encode()).hexdigest()[:16]
os.environ['WANDB_BASE_URL']='https://api.forge.coreweave.com'
run=wandb.init(entity='ksong_',project='dna-scaling',id=runid,name='gtdb-released-evo2-7b-base',group='gtdb-external-reference',job_type='evaluation',resume='allow',config={'model':'evo2_7b_base','evaluation_only':True,'validation_genomes':512,'windows':4096,'context_bases':4096,'vocabulary':512,'metric':'ordinary full-vocabulary next-base NLL in nats, genome macro average','evaluation_numerics':p['evaluation']['precision'],'protocol_sha256':r['protocol_sha256'],'checkpoint_sha256':p['checkpoint_sha256'],'pretraining_overlap':'unknown; external reference, not controlled parameter scaling','comparison':'same fixed GTDB windows as 5M/100M; different pretraining history and budget'},settings=wandb.Settings(disable_code=True,disable_git=True,console='off',x_disable_stats=True))
metrics={'eval/validation/'+k:r[k] for k in ['genome_macro_nll','ordinary_nll','perplexity','accuracy','genomes','tokens']}
metrics.update({'eval/validation/'+k+'_nll':v for k,v in result['evaluation']['domain_nll'].items()})
run.log(metrics);run.summary.update(dict(metrics,strict_reload_verified=True,evaluation_complete=True));url=run.url;run.finish()
(out/'wandb.json').write_text(json.dumps({'id':runid,'url':url,'protocol_sha256':r['protocol_sha256']},indent=2)+'\n');print(url)
