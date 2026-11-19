"""Dependent two-GPU transfer queue. Deliberately has no full-grid launch path."""
from pathlib import Path
import os,sys,json,time,fcntl,signal,subprocess,datetime,hashlib,concurrent.futures
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-25m-mup-transfer-v1';LOG=ROOT/'logs/gtdb-25m-mup-transfer-v1'
sys.path.insert(0,str(Path(__file__).parent))
from policy import sha,read,parent_selection,contract_compatible
STOP=False

def status(value,**extra):
 d={'status':value,'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'full_grid_launch_allowed':False,**extra}
 tmp=OUT/'queue-status.json.tmp';tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(OUT/'queue-status.json');(LOG/'status').write_text(value+'\n');print(json.dumps(d),flush=True);return d

def stop(*args):
 global STOP
 STOP=True;(LOG/'STOP').touch()

def acquire_gpu():
 for gpu in [2,3,4,6]:
  h=(ROOT/f'logs/research/gpu-{gpu}.lock').open('w')
  try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:h.close();continue
  apps=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
  mem,util=map(int,subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).replace(',','').split())
  if not apps and mem<1000 and util<10:return gpu,h
  h.close()
 return None

def launch(mode,name,gpu):
 assert not STOP
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),GTDB_MUP_MODE=mode)
 log=LOG/f'{mode}-{name}.log'
 with log.open('a') as f:
  child=subprocess.Popen([sys.executable,'launch.py','../../scripts/gtdb_mup_transfer/run.py','-d','../../configs',f'gtdb-25m-mup-transfer-v1/{name}.yml'],cwd=str(ROOT/'vendor/savanna'),env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  code=child.wait()
 if STOP:return
 assert code==0,(mode,name,code,str(log))

def science(name,gpu):
 if not (OUT/name/'complete.json').exists():
  if not (OUT/name/'step3051-checkpoint.json').exists():launch('train',name,gpu)
  if not STOP:launch('verify',name,gpu)
 return name

def main():
 LOG.mkdir(parents=True,exist_ok=True);(ROOT/'logs/research').mkdir(exist_ok=True)
 lock=(LOG/'queue.lock').open('w')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:print('Transfer queue already running');return
 assert not (LOG/'STOP').exists(),'Explicitly stopped queue must not auto-restart'
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 p=read(OUT/'protocol.json');ph=sha(OUT/'protocol.json')
 for n,h in p['files_sha256'].items():assert sha(ROOT/n)==h,n
 import wandb
 run=wandb.init(entity='ksong_',project='dna-scaling',id=hashlib.sha256(('transfer-queue/'+ph).encode()).hexdigest()[:16],name='gtdb-25m-mup-transfer-queue',group='gtdb-25m-mup-transfer-v1',job_type='dependent-transfer-queue',resume='allow',config=p,settings=wandb.Settings(disable_code=True,disable_git=True,console='off',init_timeout=120,x_disable_stats=True))
 (OUT/'queue-wandb.json').write_text(json.dumps({'id':run.id,'url':run.url,'protocol_sha256':ph},indent=2)+'\n')
 artifact=wandb.Artifact('mup-transfer-registration',type='protocol');artifact.add_file(str(OUT/'protocol.json'))
 for name in ['25m-lr1e-3','25m-lr3e-3']:artifact.add_file(str(ROOT/'configs/gtdb-25m-mup-transfer-v1'/f'{name}.yml'))
 run.log_artifact(artifact)
 try:
  selection=None
  while not STOP:
   contract_compatible(ROOT,p)
   selection,state=parent_selection(ROOT)
   if selection:break
   parent_status=read(ROOT/'reports/gtdb-5m-mup-v1/queue-status.json') if (ROOT/'reports/gtdb-5m-mup-v1/queue-status.json').exists() else {}
   run.summary.update(status(state,parent_status=parent_status.get('status'),parent_error=parent_status.get('error'),gpus_reserved=0));time.sleep(30)
  if STOP:return
  (OUT/'selection.json').write_text(json.dumps(selection,indent=2)+'\n');run.summary.update(selection)
  artifact=wandb.Artifact('mup-transfer-parent-selection',type='selection');artifact.add_file(str(OUT/'selection.json'));run.log_artifact(artifact)
  chosen=None
  while not STOP and chosen is None:
   chosen=acquire_gpu()
   if chosen is None:run.summary.update(status('WAITING_FOR_IDLE_GPU_FOR_NATIVE_SMOKE'));time.sleep(30)
  if STOP:return
  gpu,h=chosen
  try:
   run.summary.update(status('NATIVE_TRANSFER_PREFLIGHT',gpu=gpu))
   if not (OUT/'canonical-zero.json').exists():launch('capture','25m-lr1e-3',gpu)
   if not (OUT/'smoke-25m-lr1e-3/step2-checkpoint.json').exists():launch('smoke','25m-lr1e-3',gpu)
   if not (OUT/'smoke-25m-lr1e-3/complete.json').exists():launch('smoke-verify','25m-lr1e-3',gpu)
   v=read(OUT/'smoke-25m-lr1e-3/verification.json');assert v['strict_reload'] and v['max_window_nll_difference']<1e-6
   (OUT/'preflight.json').write_text(json.dumps({'passed':True,'protocol_sha256':ph,'native_count':26094880,'base_width':224,'target_width':512,'width_multiplier':512/224,'hidden_lr_multiplier':224/512,'native_smoke_verification_sha256':sha(OUT/'smoke-25m-lr1e-3/verification.json')},indent=2)+'\n')
  finally:h.close()
  pending=[name for name in ['25m-lr1e-3','25m-lr3e-3'] if not (OUT/name/'complete.json').exists()];active={}
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
   while not STOP and (pending or active):
    for future,(name,gpu,handle) in list(active.items()):
     if future.done():
      try:future.result()
      finally:handle.close();del active[future]
    while pending and len(active)<2:
     resource=acquire_gpu()
     if resource is None:break
     gpu,handle=resource;name=pending.pop(0);future=pool.submit(science,name,gpu);active[future]=(name,gpu,handle)
    run.summary.update(status('RUNNING_TRANSFER_COMPARISON' if active else 'WAITING_FOR_IDLE_GPUS',running=[{'trial':name,'gpu':gpu} for name,gpu,h in active.values()],pending=pending));time.sleep(15)
  if STOP:return
  from report import analyze
  result=analyze();run.summary.update(result)
  artifact=wandb.Artifact('mup-transfer-comparison',type='comparison');artifact.add_file(str(OUT/'comparison.json'));run.log_artifact(artifact)
  status('TRANSFER_COMPLETE_AWAITING_USER_CONFIRMATION',verdict=result['verdict']);run.summary['status']='transfer_complete_awaiting_user_confirmation'
 except Exception as error:
  run.summary.update(status('FAILED',error=str(error)));raise
 finally:
  if STOP:run.summary.update(status('STOPPED_BY_USER'))
  run.finish()
if __name__=='__main__':main()
