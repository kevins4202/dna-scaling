"""Adopt live grid workers and assign untouched pending cells to idle GPUs."""
from pathlib import Path
import os,json,time,fcntl,subprocess,socket,hashlib,datetime
R=Path('/home/ksong37/cis6200');S='gtdb-official-mup-grid-v1';O=R/'reports'/S;L=R/'logs'/S

def read(p):return json.loads(p.read_text())
def write(p,d):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)
def held(path):
 with path.open('a') as f:
  try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return True
  fcntl.flock(f,fcntl.LOCK_UN);return False

def main():
 host=socket.gethostname().split('.')[0];assert host=='presto'
 lock=(L/'rebalance.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 protocol=read(O/'protocol.json');assert protocol['full_grid_launch_allowed']
 expected='f32f26e3d4c86caca7023e2edc851e0e5790ab00c8757a21997484955615fd04'
 assert hashlib.sha256((O/'protocol.json').read_bytes()).hexdigest()==expected
 cells={n:c for n,c in protocol['cases'].items() if c['host']==host and 'reuse' not in c}
 # Stop only the old scheduling parent; its running shell/training children continue.
 old=read(O/'dispatch-presto.json')['pid'];cmd=Path(f'/proc/{old}/cmdline').read_bytes()
 assert b'scripts/gtdb_mup_grid/dispatch.py' in cmd
 before={n:held(L/(n+'.lock')) for n in cells}
 assert before['w320-d1000m'] and before['w320-d500m'] and before['w384-d500m']
 assert not before['w224-d1000m']
 os.kill(old,15)
 write(O/'scheduling-correction.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'reason':'Fixed lanes left pending5M/1B behind activeGPU7 whileGPU4idle; user requested fix','protocol_sha256_unchanged':expected,'old_dispatcher_pid':old,'old_dispatcher_only_terminated':True,'active_worker_locks_before':before,'replacement_dispatcher_pid':os.getpid(),'scientific_inputs_unchanged':True,'eligible_gpus':[4,5,6,7],'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
 children={}
 while True:
  states={};pending=[]
  for n,c in cells.items():
   folder=O/f"w{c['width']}"/n
   if (folder/'complete.json').exists():states[n]='VERIFIED_COMPLETE';continue
   if held(L/(n+'.lock')):states[n]='RUNNING_ADOPTED_OR_NEW';continue
   status=(L/(n+'.status')).read_text().strip() if (L/(n+'.status')).exists() else None
   if status or (folder/'numerical-failure.json').exists():states[n]={'status':'REVIEW_REQUIRED','worker_status':status};continue
   pending.append(n);states[n]='PENDING'
  for gpu in [4,5,6,7]:
   if not pending or (L/'STOP').exists():break
   if held(R/'logs/research'/f'gpu-{gpu}.lock'):continue
   active=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
   mem,util=map(int,subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
   if active or mem>=1000 or util>=10:continue
   n=pending.pop(0);c=cells[n]
   with (L/(n+'-worker.log')).open('ab') as f:
    child=subprocess.Popen(['bash','scripts/gtdb_mup_grid/worker.sh',n,str(gpu),str(c['width'])],cwd=str(R),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
   children[n]={'pid':child.pid,'gpu':gpu};states[n]={'status':'STARTED_ON_IDLE_GPU',**children[n]}
   time.sleep(1)
  done=all(v=='VERIFIED_COMPLETE' for v in states.values())
  write(O/'rebalance-status.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'status':'ALL_HOST_CELLS_VERIFIED' if done else 'RUNNING','cells':states,'new_assignments':children})
  if done:break
  time.sleep(10)
if __name__=='__main__':main()
