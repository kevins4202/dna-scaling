"""Read every uploaded scalar history back and compare it with preserved source events."""
import argparse,collections,concurrent.futures,hashlib,json,math,pathlib,time
import wandb
ENTITY='ksong_';PROJECT='dna-scaling'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--bundle',type=pathlib.Path,required=True);ap.add_argument('--out',type=pathlib.Path,required=True);args=ap.parse_args()
 runs=[json.loads(x) for x in args.bundle.open() if x.strip()]
 def verify(a):
  rid=hashlib.sha256(('cis6200/'+a['group']+'/'+a['name']+'/v1').encode()).hexdigest()[:16]
  r=wandb.Api(timeout=60).run(f'{ENTITY}/{PROJECT}/{rid}')
  assert r.state=='finished',(a['name'],r.state)
  assert r.summary['import/content_sha256']==a['content_sha256'] and r.summary['import/completed']
  h={int(x['_step']):x for x in r.scan_history(page_size=1000)}
  assert len(h)==len(a['events']),(a['name'],len(h),len(a['events']))
  values=0
  for i,event in enumerate(a['events']):
   for key,value in event.items():
    actual=h[i][key]
    assert actual==value if isinstance(value,int) else math.isclose(actual,value,rel_tol=1e-8,abs_tol=1e-9),(a['name'],i,key,actual,value)
    values+=1
  for key,value in a['summary'].items():
   actual=r.summary[key]
   assert actual==value if isinstance(value,(int,bool)) else math.isclose(actual,value,rel_tol=1e-8,abs_tol=1e-9),(a['name'],key,actual,value)
  return {'id':rid,'name':a['name'],'group':a['group'],'url':r.url,'history_rows':len(h),'scalar_values_verified':values,'content_sha256':a['content_sha256']}
 results=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for r in pool.map(verify,runs):results.append(r)
 result={'complete':True,'project_url':results[0]['url'].split('/runs/')[0],'runs_verified':len(results),'history_rows_verified':sum(r['history_rows'] for r in results),'scalar_values_verified':sum(r['scalar_values_verified'] for r in results),'groups':dict(collections.Counter(r['group'] for r in results)),'verification':'Every source event and numeric summary read back from W&B; integer values exact, floats rel1e-8/abs1e-9.','historical_import':True,'training_rerun':False,'raw_DNA_uploaded':False,'weights_uploaded':False,'bundle_sha256':hashlib.file_digest(args.bundle.open('rb'),'sha256').hexdigest(),'runs':results}
 args.out.write_text(json.dumps(result,indent=2)+'\n');print('CLOUD_VERIFIED',len(results),'runs',result['history_rows_verified'],'rows',result['scalar_values_verified'],'scalar values',result['project_url'],flush=True)
if __name__=='__main__':main()
