"""CPU-only expanded-data preparation and overlap gates; never trains a model."""
import collections,concurrent.futures,gzip,heapq,math,random,shutil,subprocess,sys,time
from common import *
sys.path.insert(0,str(ROOT/'scripts'));import sample_opengenome as sampler
BIN=Path('/home/ksong37/miniconda3/envs/cis6200/bin/minimap2')
DNA=set('ACGTNRYKMSWBDHVU');TRANS=str.maketrans('ACGT','TGCA')
def status(s):
 LOG.mkdir(parents=True,exist_ok=True);(LOG/'preparation-status').write_text(s+'\n');print(s,flush=True)
def normalized(s):return ''.join(c if c in DNA else 'N' for c in s.upper())
def protect(design):
 if (DATA/'protected.json').exists():
  r=read(DATA/'protected.json');assert sha(DATA/'protected.fasta')==r['fasta_sha256'];return r
 groups=set();records=set();exact=set();count=0
 with (DATA/'protected.fasta.tmp').open('w') as out:
  for rel in design['overlap']['protected_files']:
   if not rel.endswith('.jsonl'):continue
   for r in rows(ROOT/rel):
    if 'source_shard' in r and 'source_row' in r:groups.add(group(r))
    if r.get('source_record'):records.add(str(r['source_record']))
    seq=[]
    if r.get('prefix') and r.get('natural'):seq.append(r['prefix']+r['natural'])
    for key in ['text','natural','generated','null_natural']:
     if isinstance(r.get(key),str) and r[key]:seq.append(r[key])
    for s in set(seq):
     s=normalized(s)
     if len(s)<=4096:exact.add(canon(s))
     out.write(f'>protected{count}\n{s}\n');count+=1
  with (ROOT/'data/cnn-reassessment-v1/cnn-corpus.fasta').open() as src:
   for line in src:
    if line.startswith('>'):out.write('>benchmark_'+line[1:])
    else:out.write(line.upper())
 (DATA/'protected.fasta.tmp').replace(DATA/'protected.fasta')
 r={'source_groups':sorted(groups),'source_records':sorted(records),'exact_short_window_hashes':sorted(exact),'json_sequences':count,'fasta_sha256':sha(DATA/'protected.fasta')}
 write(DATA/'protected.json',r);return r

def collect(job):
 category,needed,roundno,blocked,blocked_records=job
 path=DATA/f'candidates-{roundno}-{category}.jsonl';receipt=path.with_suffix('.receipt.json')
 if receipt.exists():
  r=read(receipt);assert sha(path)==r['sha256'];return path,r
 files=sampler.list_files(category,'train');random.Random('6250/shards/'+category).shuffle(files)
 files=files if category=='eukaryotic_genic_windows' else files[:32]
 cursor_path=DATA/f'cursor-{category}.json';cursor={}
 for prior in DATA.glob(f'candidates-*-{category}.receipt.json'):
  saved=read(prior)
  if saved['round']<roundno:
   for entry in saved['sources']:cursor[entry['path']]=max(cursor.get(entry['path'],0),entry['last_scanned_row'])
 rng=random.Random(f'6250/windows/{category}/{roundno}')
 allocation=math.ceil(needed*1.5/len(files));sources=[];selected_chars=0
 with path.with_suffix('.tmp').open('w') as out:
  for shard in files:
   previous=cursor.get(shard['path'],0);kept=[];chars=poolchars=0;serial=0;last=0;digest=hashlib.sha256()
   url=f'https://huggingface.co/datasets/{sampler.REPO}/resolve/{sampler.REVISION}/'+shard['path']
   with sampler.request(url) as response,gzip.GzipFile(fileobj=response) as stream:
    for index,line in enumerate(stream,1):
     last=index;digest.update(line)
     if index<=previous:continue
     original=json.loads(line);text=original.get('text','');key=shard['path']+'::'+str(index)
     if key in blocked or (original.get('record') and str(original['record']) in blocked_records):continue
     if not isinstance(text,str) or not text.isascii():raise ValueError('Non-ASCII source text')
     for offset in range(0,len(text),4096):
      part=text[offset:offset+4096]
      if len(part)<32:continue
      serial+=1;poolchars+=len(part)
      r={'id':hashlib.sha256(f'{key}::{offset}'.encode()).hexdigest()[:24],'text':part,'category':category,'source_shard':shard['path'],'source_row':index,'source_offset':offset,'source_record':original.get('record')}
      heapq.heappush(kept,(-rng.random(),serial,r));chars+=len(part)
      while kept and chars-len(kept[0][2]['text'])>=allocation:chars-=len(heapq.heappop(kept)[2]['text'])
     if poolchars>=2*allocation:break
   chosen=[r for _,_,r in kept];rng.shuffle(chosen)
   for r in chosen:out.write(json.dumps(r)+'\n');selected_chars+=len(r['text'])
   cursor[shard['path']]=last
   sources.append({'path':shard['path'],'previous_row':previous,'last_scanned_row':last,'eligible_pool_chars':poolchars,'retained_chars':chars,'scanned_prefix_sha256':digest.hexdigest(),'complete_scan':False})
   print('SHARD_CANDIDATES',category,roundno,shard['path'],last,chars,flush=True)
 path.with_suffix('.tmp').replace(path)
 write(cursor_path,cursor);r={'category':category,'round':roundno,'chars':selected_chars,'sha256':sha(path),'sources':sources};write(receipt,r)
 return path,r

def align(fasta,label):
 hits=set();evidence={}
 for preset in ['asm10','sr']:
  index=DATA/f'protected-{preset}.mmi'
  if not index.exists():
   with (LOG/f'index-{preset}.log').open('w') as log:subprocess.run([str(BIN),'-x',preset,*(['-k','11','-w','5'] if preset=='sr' else []),'-I','4G','-t','8','-d',str(index.with_suffix('.tmp')),str(DATA/'protected.fasta')],stdout=log,stderr=log,check=True)
   index.with_suffix('.tmp').replace(index)
  paf=DATA/f'{label}-{preset}.paf';done=paf.with_suffix('.done.json')
  if not done.exists():
   with paf.with_suffix('.tmp').open('w') as out,(LOG/f'{label}-{preset}.log').open('w') as log:
    subprocess.run([str(BIN),'-x',preset,*(['-k','11','-w','5','-m','20','-s','20','-n','2'] if preset=='sr' else []),'-c','--secondary=no','-t','12',str(index),str(fasta)],stdout=out,stderr=log,check=True)
   paf.with_suffix('.tmp').replace(paf);write(done,{'query_sha256':sha(fasta),'paf_sha256':sha(paf)})
  else:
   d=read(done);assert d['query_sha256']==sha(fasta) and d['paf_sha256']==sha(paf)
  count=0
  with paf.open() as f:
   for line in f:
    x=line.split();length=int(x[10]);identity=int(x[9])/max(1,length)
    if qualifies(int(x[1]),int(x[9]),length):hits.add(x[0]);count+=1
  evidence[preset]={'qualifying_alignments':count,'paf_sha256':sha(paf),'index_sha256':sha(index)}
 return hits,evidence

def select(clean,quotas):
 result={};seen=set()
 for category,target in quotas.items():
  remaining=target;result[category]=[]
  for r in rows(clean[category]):
   text=r['text'][:remaining]
   if not text:break
   h=canon(text)
   if h in seen:continue
   seen.add(h);r=dict(r,text=text);result[category].append(r);remaining-=len(text)
  if remaining:raise ValueError(f'Insufficient screened {category}: missing {remaining}')
 return result

def emit(selected,small_quotas):
 small={};rest={};rng=random.Random(6251)
 for category,records in selected.items():
  remaining=small_quotas[category];small[category]=[];rest[category]=[]
  for r in records:
   n=min(remaining,len(r['text']))
   if n:small[category].append(dict(r,text=r['text'][:n]));remaining-=n
   if n<len(r['text']):rest[category].append(dict(r,text=r['text'][n:],source_offset=r['source_offset']+n,id=r['id']+'r'))
  assert remaining==0
 def mixed(groups):
  it={k:iter(v) for k,v in groups.items()};remaining={k:sum(len(r['text']) for r in v) for k,v in groups.items()}
  while any(remaining.values()):
   names=[k for k,n in remaining.items() if n];category=rng.choices(names,weights=[remaining[k] for k in names])[0]
   r=next(it[category]);remaining[category]-=len(r['text']);yield r
 paths={s:DATA/f'train-{s}.jsonl' for s in ['5m','100m']}
 with paths['5m'].open('w') as a,paths['100m'].open('w') as b,(DATA/'stream-5m.bin').open('wb') as sa,(DATA/'stream-100m.bin').open('wb') as sb,(DATA/'final-training.fasta').open('w') as fa:
  panel=[];seen_groups=set();count=0
  for is_small,collection in [(True,small),(False,rest)]:
   for r in mixed(collection):
    line=json.dumps(r)+'\n';raw=r['text'].encode()+b'\0';b.write(line);sb.write(raw)
    if is_small:
     a.write(line);sa.write(raw)
     if len(panel)<64 and group(r) not in seen_groups:panel.append(r);seen_groups.add(group(r))
    fa.write(f'>final{count}\n{normalized(r["text"])}\n');count+=1
 write(DATA/'training-panel.json',panel);assert len(panel)==64
 return paths

def main():
 design=guard()
 if (OUT/'protocol.json').exists():print('FROZEN_DATA_VERIFIED');return
 status('BUILDING_PROTECTED_CORPUS');p=protect(design);blocked=set(p['source_groups']);blocked_records=set(p['source_records']);known=set(p['exact_short_window_hashes'])
 quotas=sampler.quotas(2000000000);clean={c:DATA/f'clean-{c}.jsonl' for c in quotas};counts={c:0 for c in quotas};dedup=set(known);evidence=[]
 # Reconstruct accepted outputs deterministically from completed candidate rounds.
 for path in clean.values():path.write_text('')
 for roundno in range(8):
  needed={c:quotas[c]-counts[c] for c in quotas if counts[c]<quotas[c]}
  if not needed:break
  status(f'SAMPLING_ROUND_{roundno} remaining={sum(needed.values())}')
  jobs=[(c,n,roundno,blocked,blocked_records) for c,n in needed.items()]
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:collected=list(pool.map(collect,jobs))
  candidate=DATA/f'round-{roundno}.fasta'
  with candidate.open('w') as f:
   for path,_ in collected:
    for r in rows(path):f.write(f'>{r["id"]}\n{normalized(r["text"])}\n')
  status(f'SCREENING_ROUND_{roundno}');bad,alignment=align(candidate,f'round-{roundno}')
  accepted=rejected=0
  for path,receipt in collected:
   c=receipt['category']
   with clean[c].open('a') as out:
    for r in rows(path):
     h=canon(r['text'])
     if r['id'] in bad or h in dedup:rejected+=1;continue
     assert group(r) not in blocked
     dedup.add(h);out.write(json.dumps(r)+'\n');counts[c]+=len(r['text']);accepted+=1
  evidence.append({'round':roundno,'accepted_windows':accepted,'rejected_windows':rejected,'overlap_ids':sorted(bad),'alignment':alignment,'category_chars_after_round':dict(counts),'candidate_receipts':[str(path.with_suffix('.receipt.json').relative_to(ROOT)) for path,_ in collected]})
  write(OUT/'preparation-progress.json',{'rounds':evidence,'category_chars':counts})
 assert all(counts[c]>=quotas[c] for c in quotas),counts
 status('ASSEMBLING_NESTED_CORPORA');selected=select(clean,quotas);paths=emit(selected,sampler.quotas(100000000))
 del selected
 status('FINAL_INDEPENDENT_OVERLAP_SCREEN');bad,final_alignment=align(DATA/'final-training.fasta','final')
 assert not bad,f'Final overlap gate failed: {len(bad)} windows; no training permitted'
 from collections import Counter
 import numpy as np
 lookup=np.full(256,4,dtype=np.uint8)
 for i,b in enumerate(b'ACGT'):lookup[b]=i
 def measure(text):
  a=lookup[np.frombuffer(text.upper().encode(),dtype=np.uint8)];v=(a[:-2]<4)&(a[1:-1]<4)&(a[2:]<4);codes=16*a[:-2]+4*a[1:-1]+a[2:];return np.bincount(codes[v],minlength=64)
 references={}
 for category in quotas:
  mon=Counter();tri=np.zeros(64,dtype=np.int64)
  for r in rows(ROOT/f'data/reference-independent/{category}.jsonl'):mon.update(r['text'].upper());tri+=measure(r['text'])
  references[category]=(mon,tri)
 stats={};source_groups=set()
 for size,path in paths.items():
  chars=0;categories=Counter();mono=Counter();groups=set();exact=set();catmono={c:Counter() for c in quotas};cattri={c:np.zeros(64,dtype=np.int64) for c in quotas}
  for r in rows(path):
   assert group(r) not in blocked;h=canon(r['text']);assert h not in exact and h not in known;exact.add(h)
   chars+=len(r['text']);categories[r['category']]+=len(r['text']);mono.update(r['text'].upper());catmono[r['category']].update(r['text'].upper());cattri[r['category']]+=measure(r['text']);groups.add(group(r))
  assert chars==design['source_DNA_characters'][size]
  assert dict(categories)==sampler.quotas(chars)
  assert (DATA/f'stream-{size}.bin').stat().st_size>=STEPS[size]*32768+1
  stats[size]={'DNA_characters':chars,'categories':dict(categories),'source_groups':len(groups),'GC_fraction':(mono['G']+mono['C'])/sum(mono[k] for k in 'ACGT'),'non_ACGT_fraction':1-sum(mono[k] for k in 'ACGT')/chars,'stream_bytes':(DATA/f'stream-{size}.bin').stat().st_size}
  statistics={}
  for category in quotas:
   m,t=references[category];a=catmono[category];u=cattri[category];gc=(a['G']+a['C'])/max(1,sum(a[k] for k in 'ACGT'));refgc=(m['G']+m['C'])/max(1,sum(m[k] for k in 'ACGT'));tv=float(.5*np.abs(u/max(1,u.sum())-t/max(1,t.sum())).sum());statistics[category]={'gc':gc,'reference_gc':refgc,'gc_absolute_difference':abs(gc-refgc),'trimer_total_variation':tv,'screen_flag_gc05_or_trimer10':abs(gc-refgc)>.05 or tv>.1}
  stats[size]['category_distribution_screen']=statistics
  stats[size]['distribution_screen_limit']='Bounded independent references; descriptive flags, not equivalence tests or tuning targets. Larger-corpus source composition may legitimately differ.'
 write(OUT/'overlap-audit.json',{'known_source_group_overlap':0,'qualifying_final_alignment_hits':0,'alignment':final_alignment,'rounds':evidence,'protected_fasta_sha256':sha(DATA/'protected.fasta'),'protected_source_groups':len(blocked),'protected_exact_short_windows':len(known),'limitations':design['overlap']['limits']})
 write(OUT/'data-summary.json',stats)
 files=list(paths.values())+[DATA/f'stream-{s}.bin' for s in STEPS]+[DATA/'training-panel.json',OUT/'overlap-audit.json',OUT/'data-summary.json']
 write(OUT/'protocol.json',{'design_sha256':sha(OUT/'design.json'),'data_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files},'ready':True,'stats':stats,'evaluation_unchanged':True})
 guard();status('DATA_READY')
if __name__=='__main__':main()
