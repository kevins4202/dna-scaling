"""One interruptible detached queue; native preflight gates every scientific trial."""
from pathlib import Path
import os,sys,json,time,fcntl,subprocess,hashlib,signal,datetime,socket
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-5m-mup-v1';LOG=ROOT/'logs/gtdb-5m-mup-v1'
sys.path.insert(0,str(Path(__file__).parent))
from freeze import sha
STOP=False;child=None

def status(value,**extra):
 d={'status':value,'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra};(LOG/'status').write_text(value+'\n');(OUT/'queue-status.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d),flush=True);return d

def stop(*args):
 global STOP
 STOP=True;(LOG/'STOP').touch()

def main():
 global child
 LOG.mkdir(parents=True,exist_ok=True);(ROOT/'logs/research').mkdir(exist_ok=True)
 lock=(LOG/'queue.lock').open('w')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:print('Queue already running');return
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 hold=ROOT/'reports/gtdb-mup-initialization-audit-v1/HOLD.json'
 if hold.exists() and not json.loads(hold.read_text()).get('pilot_launch_allowed',False):
  status('BLOCKED_BY_MUP_INITIALIZATION_AUDIT',reason='Original cold3e-3 coordinate gate remains unresolved; warmup-only preflight cannot release training');return
 assert not (LOG/'STOP').exists(),'Queue is explicitly stopped; no automatic restart'
 protocol=json.loads((OUT/'protocol.json').read_text());ph=sha(OUT/'protocol.json')
 for n,h in protocol['files_sha256'].items():assert sha(ROOT/n)==h,n
 unit=subprocess.run([sys.executable,str(ROOT/'tests/test_gtdb_mup.py'),'-v'],cwd=str(ROOT),env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True)
 (LOG/'cpu-tests.log').write_text(unit.stdout+unit.stderr)
 assert unit.returncode==0,unit.stderr
 (OUT/'cpu-tests.json').write_text(json.dumps({'passed':True,'protocol_sha256':ph,'log_sha256':sha(LOG/'cpu-tests.log')},indent=2)+'\n')
 import wandb
 qid=hashlib.sha256(('mup-queue/'+ph).encode()).hexdigest()[:16]
 run=wandb.init(entity='ksong_',project='dna-scaling',id=qid,name='gtdb-5m-mup-queue',group='gtdb-5m-mup-v1',job_type='queue-and-preflight',resume='allow',config=protocol,settings=wandb.Settings(disable_code=True,disable_git=True,console='off',init_timeout=120,x_disable_stats=True))
 (OUT/'queue-wandb.json').write_text(json.dumps({'id':run.id,'url':run.url,'protocol_sha256':ph},indent=2)+'\n')
 artifact=wandb.Artifact('gtdb-mup-registration',type='protocol');artifact.add_file(str(OUT/'protocol.json'));artifact.add_file(str(OUT/'cpu-tests.json'))
 for name in ['5m-lr1e-3','5m-lr3e-3']:artifact.add_file(str(ROOT/'configs/gtdb-5m-mup-v1'/f'{name}.yml'))
 artifact.add_file(str(ROOT/'scripts/gtdb_mup/adapter.py'));artifact.add_file(str(ROOT/'third_party/mup/UPSTREAM.json'));run.log_artifact(artifact)
 run.summary['cpu_tests_passed']=True
 assigned=None;gpu_lock=None
 try:
  host=socket.gethostname().split('.')[0]
  candidates=[2,3,4,6] if host=='presto' else [5,6,7]
  while not STOP:
   for gpu in candidates:
    handle=(ROOT/f'logs/research/gpu-{gpu}.lock').open('w')
    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:handle.close();continue
    apps=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    vals=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).replace(',','').split()
    if not apps and int(vals[0])<1000 and int(vals[1])<10:assigned=gpu;gpu_lock=handle;break
    handle.close()
   if assigned is not None:break
   state=status('WAITING_FOR_IDLE_GPU',candidate_gpus=candidates,host=host,cpu_tests_passed=True);run.summary.update(state);run.log({'queue/waiting_for_gpu':1});time.sleep(30)
  if STOP:status('STOPPED_BY_USER');run.summary['status']='stopped_by_user';return
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(assigned));run.summary['physical_gpu']=assigned
  def launch(mode,name,seed=None):
   global child
   assert not STOP
   env2=dict(env,GTDB_MUP_MODE=mode)
   if seed is not None:env2['GTDB_MUP_COORD_SEED']=str(seed)
   state=status('RUNNING_'+mode.upper(),trial=name,seed=seed,gpu=assigned);run.summary.update(state)
   file=LOG/f'{mode}-{name}-s{seed or 6200}.log'
   with file.open('a') as log:
    child=subprocess.Popen([sys.executable,'launch.py','../../scripts/gtdb_mup/run.py','-d','../../configs',f'gtdb-5m-mup-v1/{name}.yml'],cwd=str(ROOT/'vendor/savanna'),env=env2,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    result=child.wait();child=None
   if STOP:return False
   assert result==0,(mode,name,result,str(file))
   return True
  if not (OUT/'preflight.json').exists():
   for width in [224,384,512]:
    for seed in [6200,6201]:
     if not (OUT/f'coord-w{width}-s{seed}/coordinates.json').exists():
      if not launch('coord',f'coord-w{width}',seed):return
   if not (OUT/'canonical-zero.json').exists():
    if not launch('capture','5m-lr1e-3'):return
   if not (OUT/'smoke-recipe33-5m-lr1e-3/step2-checkpoint.json').exists():
    if not launch('smoke','5m-lr1e-3'):return
   if not (OUT/'smoke-recipe33-5m-lr1e-3/complete.json').exists():
    if not launch('smoke-verify','5m-lr1e-3'):return
   from preflight import assess
   result=assess();run.summary['native_preflight_passed']=True;run.summary['maximum_activation_ratio']=result['maximum_activation_ratio']
   artifact=wandb.Artifact('gtdb-mup-preflight',type='verification');artifact.add_file(str(OUT/'preflight.json'));run.log_artifact(artifact)
  else:
   d=json.loads((OUT/'preflight.json').read_text());assert d['passed'] and d['protocol_sha256']==ph
  for name in ['5m-lr1e-3','5m-lr3e-3']:
   if (OUT/name/'complete.json').exists():continue
   if not (OUT/name/'step3051-checkpoint.json').exists():
    if not launch('train',name):return
   if not launch('verify',name):return
  status('VERIFIED_COMPLETE');run.summary['status']='verified_complete'
 except Exception as e:
  status('FAILED',error=str(e));run.summary.update({'status':'failed','error':str(e)});raise
 finally:
  if STOP:run.summary['status']='stopped_by_user'
  run.finish()
  if gpu_lock:gpu_lock.close()
if __name__=='__main__':main()
