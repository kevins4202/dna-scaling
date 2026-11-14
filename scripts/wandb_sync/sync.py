"""Idempotent W&B scalar-history import. No training, sequence or checkpoint upload."""
import argparse,concurrent.futures,hashlib,json,os,pathlib,subprocess,sys,time
ENTITY='ksong_';PROJECT='dna-scaling'
def read_rows(p):return [json.loads(x) for x in p.open() if x.strip()]
def write(p,r):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');t.replace(p)
def upload_one(args):
 import wandb
 runs=read_rows(args.bundle);a=runs[args.index];rid=hashlib.sha256(('cis6200/'+a['group']+'/'+a['name']+'/v1').encode()).hexdigest()[:16]
 receipt=args.out/(rid+'.json')
 if receipt.exists():
  prior=json.loads(receipt.read_text())
  if prior['content_sha256']==a['content_sha256'] and prior.get('uploaded_complete'):return
 settings={k:v for k,v in {'x_disable_stats':True,'x_disable_meta':True,'disable_code':True,'disable_git':True,'console':'off','init_timeout':120}.items() if k in wandb.Settings.model_fields}
 run=wandb.init(entity=ENTITY,project=PROJECT,id=rid,name=a['name'],group=a['group'],job_type=a['job_type'],tags=['historical-import',a['group']],config=a['config'],notes='Imported from preserved scalar histories. Training was not rerun. Weighted training losses, ordinary validation NLLs and CNN binary losses are distinct metrics. No DNA or checkpoint files uploaded.',resume='allow',settings=wandb.Settings(**settings))
 run.define_metric('optimizer_step');run.define_metric('tokens_seen');run.define_metric('epoch')
 for pattern in ['train/*','eval/*','category/*','legacy_eval/*']:run.define_metric(pattern,step_metric=a['axis'])
 run.define_metric('perf/*',step_metric='optimizer_step')
 start=run.step
 for i,e in enumerate(a['events']):
  if i>=start:run.log(e,step=i)
 run.summary.update(a['summary']);run.summary['import/content_sha256']=a['content_sha256'];run.summary['import/expected_history_rows']=len(a['events']);run.summary['import/source_evidence_sha256']=a['evidence_sha256'];run.summary['import/completed']=True
 url=run.url;run.finish()
 write(receipt,{'id':rid,'name':a['name'],'group':a['group'],'url':url,'history_rows':len(a['events']),'content_sha256':a['content_sha256'],'uploaded_complete':True})
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=pathlib.Path,required=True);ap.add_argument('--out',type=pathlib.Path,required=True);ap.add_argument('--index',type=int);ap.add_argument('--workers',type=int,default=4);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 if args.index is not None:upload_one(args);return
 runs=read_rows(args.bundle)
 # Prioritize language-model histories over the many CNN folds.
 priority={'fresh-5m-lr-grid':0,'original-language-models':1,'continuation-budget':2,'tiny-fitting-diagnostics':3,'adapted-cnn':4,'original-cnn-reproduction':5}
 indexes=sorted(range(len(runs)),key=lambda i:(priority.get(runs[i]['group'],6),runs[i]['name']))
 def worker(i):
  log=args.out/f'upload-{i:03d}.log'
  with log.open('a') as f:r=subprocess.run([sys.executable,str(pathlib.Path(__file__).resolve()),'--bundle',str(args.bundle),'--out',str(args.out),'--index',str(i)],stdout=f,stderr=subprocess.STDOUT)
  if r.returncode:raise RuntimeError(f'Upload failed for {runs[i]["name"]}; see {log}')
  return runs[i]['name']
 failed=[];done=0
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
  tasks={pool.submit(worker,i):i for i in indexes}
  for f in concurrent.futures.as_completed(tasks):
   try:name=f.result();done+=1;print('UPLOADED',done,'/',len(runs),name,flush=True)
   except Exception as e:failed.append(str(e));print('UPLOAD_FAILURE',str(e),flush=True)
 write(args.out/'upload-status.json',{'expected_runs':len(runs),'uploaded_this_pass':done,'failures':failed,'project_url':f'https://wandb.ai/{ENTITY}/{PROJECT}'})
 assert not failed,failed
if __name__=='__main__':main()
