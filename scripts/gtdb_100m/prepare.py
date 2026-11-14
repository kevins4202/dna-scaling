"""Extend the frozen GTDB 5M stream to 2B targets; CPU-only, no training."""
import collections,concurrent.futures,hashlib,heapq,importlib.util,json,math,multiprocessing,pathlib,shutil,sqlite3,subprocess,tarfile
ROOT=pathlib.Path(__file__).resolve().parents[2]
OLD=ROOT/'data/gtdb-study-v1';DATA=ROOT/'data/gtdb-100m-v1';OUT=ROOT/'reports/gtdb-100m-v1';LOG=ROOT/'logs/gtdb-100m-v1'
STEPS=61035;SAMPLES=STEPS*8;WINDOWS_PER_GENOME=24
spec=importlib.util.spec_from_file_location('frozen_gtdb_windowing',ROOT/'scripts/gtdb_study/prepare.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
def sha(p):
 with pathlib.Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def rows(p):
 with pathlib.Path(p).open() as f:
  for line in f:
   if line.strip():yield json.loads(line)
def write(p,r):
 t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+'\n');t.replace(p)
def state(s):
 (LOG/'preparation-status').write_text(s+'\n');print(s,flush=True)
def connect():
 db=sqlite3.connect(DATA/'candidate-pool.sqlite')
 db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=NORMAL');db.execute('PRAGMA cache_size=-65536')
 db.execute('CREATE TABLE IF NOT EXISTS genomes (assembly TEXT PRIMARY KEY, compressed_sha256 TEXT, windows INTEGER)')
 db.execute('CREATE TABLE IF NOT EXISTS pool (id TEXT PRIMARY KEY,assembly TEXT,contig TEXT,start INTEGER,round INTEGER,genome_rank TEXT,text BLOB,canon TEXT,prefix INTEGER)')
 return db
def extract(task):
 name,g,raw,expected=task
 assert hashlib.sha256(raw).hexdigest()==expected,name
 best=[]
 for contig,sequence in base.parse_fasta(raw):
  best=heapq.nsmallest(WINDOWS_PER_GENOME,best+heapq.nsmallest(WINDOWS_PER_GENOME,base.windows(sequence,g['assembly'],contig,4097)))
 return g['assembly'],expected,[(g['assembly']+':'+c+':'+str(s),c,s,i,t.encode('ascii'),base.canonical(t[:4096])) for i,(_,c,s,t) in enumerate(best)]
def build_pool(db,lookup,inventory,prefix_ids):
 marker=OUT/'pool-complete.json'
 if marker.exists():
  assert read(marker)['windowing_source_sha256']==sha(ROOT/'scripts/gtdb_study/prepare.py')
  assert db.execute('SELECT count(*) FROM genomes').fetchone()[0]==25357
  return
 state('EXTRACTING_TRAINING_WINDOWS')
 done={r[0] for r in db.execute('SELECT assembly FROM genomes')}
 def consume(result):
  assembly,digest,candidates=result
  assert len(candidates)>=2,assembly
  rank=base.rank('training-order/'+assembly)
  db.executemany('INSERT INTO pool VALUES(?,?,?,?,?,?,?,?,?)',[(i,assembly,c,s,n,rank,sqlite3.Binary(t),h,int(i in prefix_ids)) for i,c,s,n,t,h in candidates])
  db.execute('INSERT INTO genomes VALUES(?,?,?)',(assembly,digest,len(candidates)))
  done.add(assembly)
  if len(done)%250==0:
   db.commit();print('TRAINING_GENOMES',len(done),'/25357',flush=True)
 pending=collections.deque()
 with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool,tarfile.open(OLD/'v220_update.tar','r:') as archive:
  for member in archive:
   if not member.isfile():continue
   assembly=pathlib.PurePosixPath(member.name).name.removesuffix('.fasta.gz')
   if assembly not in lookup or assembly in done:continue
   pending.append(pool.submit(extract,(member.name,lookup[assembly],archive.extractfile(member).read(),inventory[assembly]['compressed_sha256'])))
   if len(pending)>=8:consume(pending.popleft().result())
  while pending:consume(pending.popleft().result())
 db.commit()
 available={g for g,r in inventory.items() if r['split']=='train'}
 assert done==available and len(done)==25357
 assert db.execute('SELECT count(*) FROM pool WHERE prefix=1').fetchone()[0]==len(prefix_ids)==24408
 db.execute('CREATE INDEX IF NOT EXISTS pool_order ON pool(round,genome_rank,id)');db.commit()
 write(marker,{'training_genomes':len(done),'candidate_windows':db.execute('SELECT count(*) FROM pool').fetchone()[0],'windows_per_genome_cap':WINDOWS_PER_GENOME,'original_prefix_windows_found':len(prefix_ids),'windowing_source_sha256':sha(ROOT/'scripts/gtdb_study/prepare.py')})
def screen(db,prefix):
 marker=OUT/'screen-complete.json'
 if marker.exists():return read(marker)
 state('SCREENING_ADDITIONAL_WINDOWS')
 for n in ['validation.jsonl','validation-quick.jsonl','test.jsonl','training-panel.jsonl']:
  shutil.copyfile(OLD/n,DATA/n)
 heldout=set();reference=DATA/'heldout-screen.fasta'
 with reference.open('w') as f:
  for n in ['validation','test']:
   for r in rows(DATA/(n+'.jsonl')):
    heldout.add(base.canonical(r['text']));f.write('>h'+str(len(heldout))+'_'+r['id']+'\n'+r['text']+'\n')
 db.execute('DROP TABLE IF EXISTS queries');db.execute('DROP TABLE IF EXISTS seen')
 db.execute('CREATE TABLE queries (qid INTEGER PRIMARY KEY,id TEXT UNIQUE,excluded INTEGER DEFAULT 0)')
 db.execute('CREATE TABLE seen (canon TEXT PRIMARY KEY)')
 with (OLD/'train-5m.bin').open('rb') as f:
  for r in prefix:
   text=f.read(4097).decode('ascii');assert hashlib.sha256(text.encode()).hexdigest()==r['text_sha256']
   h=base.canonical(text[:4096]);assert h not in heldout
   db.execute('INSERT INTO seen VALUES(?)',(h,))
  assert not f.read(1)
 queries=DATA/'candidate-screen.fasta';q=0;duplicate=exact=0
 with queries.open('wb',buffering=1024*1024) as f:
  for identity,text,canon in db.execute('SELECT id,text,canon FROM pool WHERE prefix=0 ORDER BY round,genome_rank,id'):
   if canon in heldout:exact+=1;continue
   inserted=db.execute('INSERT OR IGNORE INTO seen VALUES(?)',(canon,)).rowcount
   if not inserted:duplicate+=1;continue
   db.execute('INSERT INTO queries(qid,id) VALUES(?,?)',(q,identity))
   f.write(('>q'+str(q)+'\n').encode()+text+b'\n');q+=1
   if q%10000==0:db.commit()
 db.commit();assert q>=SAMPLES-len(prefix),(q,SAMPLES-len(prefix))
 paf=DATA/'additional-vs-heldout.paf'
 with paf.open('w') as f,(LOG/'sequence-screen.log').open('w') as err:
  subprocess.run(['minimap2','-x','asm10','-c','--secondary=yes','-t','4',str(reference),str(queries)],stdout=f,stderr=err,check=True)
 alignments=0
 with paf.open() as f:
  for line in f:
   x=line.rstrip().split('\t')
   if int(x[3])-int(x[2])>=math.ceil(.9*int(x[1])) and int(x[9])/max(1,int(x[10]))>=.9:
    db.execute('UPDATE queries SET excluded=1 WHERE qid=?',(int(x[0][1:]),));alignments+=1
 db.commit()
 excluded=db.execute('SELECT count(*) FROM queries WHERE excluded=1').fetchone()[0]
 eligible=db.execute('SELECT count(*) FROM queries WHERE excluded=0').fetchone()[0]
 assert eligible>=SAMPLES-len(prefix),(eligible,SAMPLES-len(prefix))
 result={'query_windows':q,'eligible_added_windows':eligible,'excluded_near_match_windows':excluded,'qualifying_alignments':alignments,'exact_heldout_exclusions':exact,'duplicate_training_windows_excluded':duplicate,'threshold':'>=90% query span at >=90% alignment identity, asm10 plus exact/RC 4096-base hashes','scope':'fixed validation/test evaluation windows; genome/species split applies to all selected data; partial homology across complete genomes is not ruled out','paf_sha256':sha(paf)}
 write(marker,result);return result
def assemble(db,prefix,lookup,screen_result):
 state('WRITING_2B_STREAM')
 binpath=DATA/'train-100m.bin';coordpath=DATA/'train-100m-coordinates.jsonl'
 olddataset=read(ROOT/'reports/gtdb-5m-lr-v1/dataset.json')
 counts=dict(olddataset['baselines']['training_target_base_counts'])
 genomes={r['assembly'] for r in prefix};per_genome=collections.Counter(r['assembly'] for r in prefix)
 with binpath.with_suffix('.bin.tmp').open('wb',buffering=1024*1024) as b,coordpath.with_suffix('.jsonl.tmp').open('w',buffering=1024*1024) as c:
  with (OLD/'train-5m.bin').open('rb') as src:shutil.copyfileobj(src,b)
  with (OLD/'train-5m-coordinates.jsonl').open() as src:shutil.copyfileobj(src,c)
  n=len(prefix)
  for identity,assembly,contig,start,round_id,text in db.execute('SELECT p.id,p.assembly,p.contig,p.start,p.round,p.text FROM queries q JOIN pool p ON p.id=q.id WHERE q.excluded=0 ORDER BY q.qid LIMIT ?',(SAMPLES-len(prefix),)):
   assert len(text)==4097 and assembly in lookup
   g=lookup[assembly];genomes.add(assembly);per_genome[assembly]+=1
   for letter in 'ACGT':counts[letter]+=text[1:].count(ord(letter))
   r=dict(g,id=identity,contig=contig,start=start,end=start+4097,round=round_id,category='gtdb_v220',source_shard='gtdb_v220',source_row=assembly,sample=n,text_sha256=hashlib.sha256(text).hexdigest())
   b.write(text);c.write(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n');n+=1
 assert n==SAMPLES and sum(counts.values())==STEPS*32768
 binpath.with_suffix('.bin.tmp').replace(binpath);coordpath.with_suffix('.jsonl.tmp').replace(coordpath)
 assert binpath.stat().st_size==SAMPLES*4097
 # Literal byte equality of the complete original 5M input prefix.
 with binpath.open('rb') as f:
  prefix_digest=hashlib.sha256(f.read((OLD/'train-5m.bin').stat().st_size)).hexdigest()
 assert prefix_digest==sha(OLD/'train-5m.bin')
 frequencies={k:v/sum(counts.values()) for k,v in counts.items()}
 valid=list(rows(DATA/'validation.jsonl'))
 baseline=sum(-sum(r['text'][1:].count(k)*math.log(v) for k,v in frequencies.items())/4095 for r in valid)/len(valid)
 files=[binpath,coordpath]+[DATA/n for n in ['validation.jsonl','validation-quick.jsonl','test.jsonl','training-panel.jsonl']]
 inputs=[ROOT/'reports/gtdb-5m-lr-v1/dataset.json',ROOT/'reports/gtdb-5m-lr-v1/archive-complete.json',OLD/'train-5m.bin',OLD/'train-5m-coordinates.jsonl',OLD/'inventory.jsonl',ROOT/'reports/gtdb-study-v1/train-genomes.jsonl',ROOT/'scripts/gtdb_study/prepare.py',pathlib.Path(__file__)]
 result={'study':'gtdb-100m-v1','status':'DATA_READY_TRAINING_NOT_LAUNCHED','scope':'GTDB v220 update cohort only; identical fixed heldout genomes/panels to the 5M study','train_samples':SAMPLES,'train_context_tokens':STEPS*32768,'stored_bases_per_sample':4097,'optimizer_updates_at_32768_tokens':STEPS,'train_genomes':len(genomes),'windows_per_training_genome_min':min(per_genome.values()),'windows_per_training_genome_max':max(per_genome.values()),'original_5m_prefix_samples':len(prefix),'original_5m_prefix_bytes':(OLD/'train-5m.bin').stat().st_size,'literal_5m_binary_prefix_sha256':prefix_digest,'validation_genomes':512,'validation_windows':4096,'quick_validation_genomes':64,'quick_validation_windows':512,'test_genomes':512,'test_windows':4096,'context_bases':4096,'data_order':'literal frozen 5M stream first, then previously unused windows ordered in seeded genome-balanced rounds','screen':screen_result,'baselines':{'training_target_base_counts':counts,'training_target_base_frequencies':frequencies,'fixed_validation_unigram_nll':baseline,'uniform_ACGT_nll':math.log(4)},'inputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in inputs},'files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files},'training_launched':False}
 write(OUT/'dataset.json',result);state('DATA_READY_TRAINING_NOT_LAUNCHED')
 print('GTDB_2B_READY',SAMPLES,STEPS*32768,'genomes',len(genomes),flush=True)
def main():
 for p in [DATA,OUT,LOG]:p.mkdir(parents=True,exist_ok=True)
 if (OUT/'dataset.json').exists():
  r=read(OUT/'dataset.json')
  for n,h in r['files_sha256'].items():assert sha(ROOT/n)==h,n
  print('EXISTING_2B_DATA_VERIFIED',flush=True);return
 old=read(ROOT/'reports/gtdb-5m-lr-v1/dataset.json')
 for n in ['train-5m.bin','train-5m-coordinates.jsonl','validation.jsonl','validation-quick.jsonl','test.jsonl']:
  assert sha(OLD/n)==old['files_sha256'][str((OLD/n).relative_to(ROOT))],n
 inventory={r['assembly']:r for r in rows(OLD/'inventory.jsonl')}
 lookup={r['assembly']:r for r in rows(ROOT/'reports/gtdb-study-v1/train-genomes.jsonl')}
 prefix=list(rows(OLD/'train-5m-coordinates.jsonl'));assert len(prefix)==24408
 db=connect();build_pool(db,lookup,inventory,{r['id'] for r in prefix})
 screen_result=screen(db,prefix);assemble(db,prefix,lookup,screen_result);db.close()
if __name__=='__main__':main()
