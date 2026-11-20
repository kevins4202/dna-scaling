"""Start exactly four scoped workers; report only after all finish, never launch a grid."""
from pathlib import Path
import subprocess,os,json,time,fcntl,datetime
from register import ROOT,OUT,read,sha
STUDY='gtdb-official-mup-lr-transfer-v2';LOG=ROOT/'logs'/STUDY

def main():
 LOG.mkdir(parents=True,exist_ok=True)
 lock=(LOG/'dispatch.lock').open('w')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise RuntimeError('Existing live dispatcher')
 p=read(OUT/'protocol.json');assert p['comparison_launch_authorized'] and not p['full_grid_launch_allowed']
 for n,h in p['files_sha256'].items():assert sha(ROOT/n)==h,n
 jobs={}
 for name,c in p['new_trials'].items():
  folder=OUT/f"w{c['width']}"/name
  if (folder/'complete.json').exists() or (folder/'numerical-failure.json').exists():continue
  log=(LOG/(name+'-worker.log')).open('ab')
  child=subprocess.Popen(['bash','scripts/gtdb_mup_lr_transfer/worker.sh',name,str(c['gpu'])],cwd=str(ROOT),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);log.close();jobs[name]=child
 receipt={'launched_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'host':'presto','dispatcher_pid':os.getpid(),'protocol_sha256':sha(OUT/'protocol.json'),'workers':{name:{'pid':child.pid,**p['new_trials'][name]} for name,child in jobs.items()},'full_grid_launch_allowed':False}
 (OUT/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
 while any(child.poll() is None for child in jobs.values()):
  (OUT/'dispatch-status.json').write_text(json.dumps({'status':'RUNNING','workers':{n:{'pid':c.pid,'returncode':c.poll()} for n,c in jobs.items()}},indent=2)+'\n');time.sleep(15)
 errors=[]
 for name,child in jobs.items():
  c=p['new_trials'][name];folder=OUT/f"w{c['width']}"/name
  if child.returncode!=0 and not (folder/'numerical-failure.json').exists():errors.append({'trial':name,'returncode':child.returncode})
 if errors:
  (OUT/'dispatch-status.json').write_text(json.dumps({'status':'ENGINEERING_FAILURE','errors':errors,'other_results_preserved':True},indent=2)+'\n');raise RuntimeError(errors)
 env=dict(os.environ,WANDB_BASE_URL='https://api.forge.coreweave.com',WANDB_DIR=str(LOG))
 subprocess.run(['/home/ksong37/miniconda3/envs/cis6200/bin/python','scripts/gtdb_mup_lr_transfer/report.py'],cwd=str(ROOT),env=env,check=True)
 (OUT/'dispatch-status.json').write_text(json.dumps({'status':'COMPARISON_REPORTED_AWAITING_USER','full_grid_launch_allowed':False},indent=2)+'\n')
if __name__=='__main__':main()
