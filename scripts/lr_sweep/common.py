import hashlib,json,math,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/lr-sweep-v1';DATA=ROOT/'data/lr-sweep-v1';LOG=ROOT/'logs/lr-sweep-v1'
RATES={'lr1e-4':1e-4,'lr3e-4':3e-4,'lr6e-4':6e-4}
STEPS={'5m':3051,'100m':61035}
EVAL={'5m':[0,31,250,500,1000,2000,3051],'100m':[0,610,3051,6103,15259,30518,45776,61035]}
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):
 with Path(p).open() as f:
  for line in f:
   if line.strip():yield json.loads(line)
def write(p,r):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');t.replace(p)
def group(r):return str(r['source_shard'])+'::'+str(r['source_row'])
def canon(s):
 s=s.upper();rc=s.translate(str.maketrans('ACGTRYKMSWBDHVNU','TGCAYRMKSWVHDBNA'))[::-1];return hashlib.sha256(min(s,rc).encode()).hexdigest()
def learning_rate(step,total,peak):
 warmup=max(1,round(total*.01))
 if step<=warmup:return peak*step/warmup
 progress=(step-warmup)/(total-warmup)
 return peak*(.1+.9*.5*(1+math.cos(math.pi*progress)))
def guard():
 d=read(OUT/'design.json')
 for n,h in d.get('external_inputs_sha256',{}).items():assert sha(n)==h,n
 for n,h in d['inputs_sha256'].items():assert sha(ROOT/n)==h,n
 if (OUT/'protocol.json').exists():
  p=read(OUT/'protocol.json');assert p['design_sha256']==sha(OUT/'design.json')
  for n,h in p['data_sha256'].items():assert sha(ROOT/n)==h,n
 return d

def qualifies(query_length,matches,block_length):
 threshold=128 if query_length>=128 else math.ceil(.9*query_length)
 return block_length>=threshold and matches/max(1,block_length)>=.9
