"""Register the exact existing validation panels before any 7B scores are seen."""
import hashlib,json,pathlib,subprocess,datetime
ROOT=pathlib.Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-7b-reference-v1';DATA=ROOT/'data/gtdb-7b-reference-v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
r=rows(DATA/'validation.jsonl');q=rows(DATA/'validation-quick.jsonl')
assert len(r)==4096 and len(q)==512 and len({x['assembly'] for x in r})==512
assert len({x['id'] for x in r})==len(r) and all(len(x['text'])==4096 and set(x['text'])<=set('ACGT') for x in r)
by={x['id']:x for x in r};assert all(by[x['id']]==x for x in q)
d=json.loads((ROOT/'reports/gtdb-100m-v1/dataset.json').read_text())
for name in ['validation.jsonl','validation-quick.jsonl']:assert sha(DATA/name)==d['files_sha256']['data/gtdb-100m-v1/'+name]
release=json.loads((ROOT/'reports/evo7b-baseline/download-manifest.json').read_text())
assert release['checkpoint_sha256']=='d8a0e775a5d849921b8725837c6a3cbc71fa15e712f4189a2ed52ef955aad29b'
files=list((ROOT/'scripts/gtdb_7b').glob('*.py'))+list((ROOT/'scripts/gtdb_7b').glob('*.sh'))+[DATA/'validation.jsonl',DATA/'validation-quick.jsonl',ROOT/'reports/gtdb-100m-v1/dataset.json',ROOT/'reports/gtdb-100m-v1/run-protocol.json',ROOT/'scripts/loss_budget/common.py',ROOT/'scripts/gtdb_100m/run.py',ROOT/'scripts/baseline/compat.py',ROOT/'reports/evo7b-baseline/download-manifest.json',ROOT/release['checkpoint']]
for vendor in ['evo2','vortex']:files+=list((ROOT/'vendor'/vendor).rglob('*.py'))+list((ROOT/'vendor'/vendor).rglob('*.yml'))
p={'study':'gtdb-7b-reference-v1','model':'evo2_7b_base','execution':{'independent_shards':4,'physical_gpus':[0,1,2,7],'batch_per_forward':1,'assignment':'original row index modulo 4','prior_single_gpu_evidence':'single-gpu-execution-archive; re-execution changes resources only, no metric or selection change'},'checkpoint':release['checkpoint'],'checkpoint_sha256':release['checkpoint_sha256'],'evaluation':{'windows':4096,'genomes':512,'targets_per_window':4095,'total_targets':4096*4095,'context':4096,'batch_size':1,'padding_token':1,'BOS':False,'cache':False,'metric':'ordinary unweighted full-512-vocabulary next-base cross entropy in nats; FP32 CE and FP64 sum; exclude appended padding target','primary':'per-genome mean NLL then macro average, same as gtdb_100m/run.py','precision':'official native BF16 parameter policies, non-FP8; reference float64/complex128 long FFTs; process-local direct causal FP64 128-tap medium FIR with same weights and native output dtype; TF32 off; no blanket autocast','verification':'strict checkpoint load and values, finite logits, independent FP64 CE difference <2e-6, exact-repeat and suffix-causality probes, fresh-process reload of 3 windows <1e-6 mean NLL difference','preflight':'three exact-repeat and suffix-causality probes before any windows are scored, same unchanged 1e-6 probability L1 limit','test_split':'not read or evaluated'},'numerical_correction':{'rejected_protocol_archive':'rejected-fft-causality','failed_probability_l1':0.03902769461274147,'unchanged_limit':1e-6,'change':'process-local mathematically equivalent direct FP64 medium convolution; no weights/data/loss/target changes; all windows re-scored; no reuse of rejected FFT results','diagnostics':'causality-diagnosis.json, convolution-diagnosis.json, direct-fir-diagnosis.json'},'limits':['External reference, different pretraining history and budget.','GTDB genomes may occur in released pretraining; cannot guarantee heldout overlap for 7B.','One fixed released base checkpoint, no training or selection.'],'vendor_commits':{v:subprocess.check_output(['git','-C',str(ROOT/'vendor'/v),'rev-parse','HEAD'],text=True).strip() for v in ['evo2','vortex']},'inputs_sha256':{str(f.relative_to(ROOT)):sha(f) for f in sorted(set(files)) if f.is_file()}}
OUT.mkdir(parents=True,exist_ok=True);path=OUT/'protocol.json'
if path.exists():assert json.loads(path.read_text())==p,'Preserve existing protocol'
else:path.write_text(json.dumps(p,indent=2)+'\n')
print('REGISTERED',sha(path),flush=True)
