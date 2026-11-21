"""One guarded lane per assigned idleGPU; no unrelated job changes."""
from register import ROOT,OUT,read,sha,write
import subprocess,os,time,fcntl,socket,concurrent.futures
STUDY='gtdb-official-mup-grid-v1';LOG=ROOT/'logs'/STUDY

def main():
 LOG.mkdir(parents=True,exist_ok=True);host=socket.gethostname().split('.')[0];assert host in ['presto','vivace']
 lock=(LOG/'dispatch.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 p=read(OUT/'protocol.json');assert p['full_grid_launch_allowed']
 lanes=read(OUT/'lanes.json')[host];states={}
 def lane(gpu,names):
  for name in names:
   if (LOG/'STOP').exists():return
   c=p['cases'][name];folder=OUT/f"w{c['width']}"/name
   if (folder/'complete.json').exists():continue
   if (folder/'numerical-failure.json').exists():states[name]='NUMERICAL_FAILURE';continue
   with (LOG/(name+'-worker.log')).open('ab') as f:
    child=subprocess.Popen(['bash','scripts/gtdb_mup_grid/worker.sh',name,str(gpu),str(c['width'])],cwd=str(ROOT),stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    states[name]={'status':'RUNNING','pid':child.pid,'gpu':gpu}
    code=child.wait()
   states[name]={'status':'VERIFIED_COMPLETE' if code==0 and (folder/'complete.json').exists() else 'FAILED','returncode':code,'gpu':gpu}
   if code!=0:return
 with concurrent.futures.ThreadPoolExecutor(max_workers=len(lanes)) as pool:
  futures=[pool.submit(lane,int(gpu),names) for gpu,names in lanes.items()]
  while not all(f.done() for f in futures):
   write(OUT/('dispatch-'+host+'.json'),{'host':host,'pid':os.getpid(),'status':'RUNNING','states':dict(states),'lanes':lanes});time.sleep(15)
  for f in futures:f.result()
 write(OUT/('dispatch-'+host+'.json'),{'host':host,'pid':os.getpid(),'status':'HOST_QUEUE_FINISHED','states':states,'lanes':lanes})
if __name__=='__main__':main()
