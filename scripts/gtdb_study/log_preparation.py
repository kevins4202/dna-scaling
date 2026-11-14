"""Log dataset readiness and verify W&B write/read access without uploading DNA."""
import hashlib,json,time
from pathlib import Path
import wandb
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/gtdb-5m-lr-v1'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 dataset=json.loads((OUT/'dataset.json').read_text())
 assert json.loads((OUT/'verification-data.json').read_text())['verified']
 ph=sha(OUT/'run-protocol.json');dh=sha(OUT/'dataset.json')
 rid=hashlib.sha256(('gtdb-5m-lr-v1/data-preparation/'+ph).encode()).hexdigest()[:16]
 run=wandb.init(entity='ksong_',project='dna-scaling',id=rid,name='gtdb-data-preparation',group='gtdb-5m-lr-v1',job_type='data-preparation',resume='allow',config={'scope':dataset['scope'],'dataset_sha256':dh,'protocol_sha256':ph,'training_updates':0,'notes':'Prepared DNA verified. Training runs acquire one idle GPU separately. No DNA uploaded.'},settings=wandb.Settings(disable_code=True,disable_git=True,x_disable_stats=True,console='off',init_timeout=120))
 metrics={f'data/{k}':dataset[k] for k in ['archive_genomes','total_archive_bases','train_samples','train_genomes','train_context_tokens','validation_genomes','validation_windows','quick_validation_genomes','quick_validation_windows','test_genomes','test_windows']}
 metrics.update({'baseline/validation_unigram_nll':dataset['baselines']['fixed_validation_unigram_nll'],'baseline/uniform_ACGT_nll':dataset['baselines']['uniform_ACGT_nll']})
 run.log(metrics);run.summary.update({'dataset_verified':True,'dataset_sha256':dh,'run_protocol_sha256':ph,'training_updates':0})
 url=run.url;run.finish()
 api=wandb.Api()
 for _ in range(10):
  remote=api.run('ksong_/dna-scaling/'+rid)
  if remote.summary.get('dataset_sha256')==dh and remote.summary.get('dataset_verified'):break
  time.sleep(2)
 else:raise RuntimeError('W&B readiness receipt not visible on readback')
 (OUT/'preparation-wandb.json').write_text(json.dumps({'id':rid,'url':url,'dataset_sha256':dh,'protocol_sha256':ph,'cloud_readback_verified':True,'training_updates':0},indent=2)+'\n')
 print('WANDB_PREPARATION_VERIFIED',url,flush=True)
if __name__=='__main__':main()
