"""Bind the explicit initialization recovery to the unchanged factorial protocol."""
import pathlib,json,hashlib,datetime
ROOT=pathlib.Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-5m-init-recovery-v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
c=read(OUT/'canonical-zero.json');initial=read(ROOT/'reports/gtdb-5m-lr-v1/5m-lr1e-3/initial.json');assert c['optimizer_updates']==0 and c['parameter_buffer_sha256']==initial['parameter_buffer_sha256']
for label in ['missing-a','control-b','missing-c']:
 r=read(OUT/(label+'.json'));assert r['digest']==initial['parameter_buffer_sha256'] and not r['optimizer_steps']
for n,h in c['files_sha256'].items():assert sha(ROOT/n)==h,n
files=list((ROOT/'scripts/gtdb_5m_recovery').glob('*.py'))+list((ROOT/'scripts/gtdb_5m_recovery').glob('*.sh'))+list((OUT/'original-failure').glob('*'))+[OUT/(n+'.json') for n in ['missing-a','control-b','missing-c','canonical-zero']]+[ROOT/'reports/gtdb-5m-lr-v1/5m-lr1e-3/eval-step0-validation-quick.json']
files += [ROOT/n for n in c['files_sha256']]
r={'registered_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'original_protocol_sha256':c['original_protocol_sha256'],'trial':'5m-lr3e-3-wd1e-1','diagnosis':'Historical mismatching state was not saved; trigger/tensor cannot be reconstructed. Three fresh zero-update initializations now match the original completed control exactly. No evidence supports attributing this 5M failure to the earlier100M buffer issue.','repair':'Pin native model/optimizer/RNG state to an immutable audited zero-update checkpoint; original full-state equality check remains mandatory. No trained control weights used.','state_sha256':c['parameter_buffer_sha256'],'execution':'one idle Vivace GPU7 instead of occupied Presto; existing W&B authentication, no credential transfer','scientific_conditions':'unchanged seed6200, peakLR0.003, WD0.1 with original zero-decay groups, 31-update warmup, cosine to10%peak, 3051 updates /99,975,168 targets, fixed GTDB train stream and validation, same BF16/native optimizer and referenceFFT64 evaluation, fresh replay <1e-6','zero_loader':'Strict native DeepSpeed restore with explicit zero iteration and architecture/RNG validation; avoids Savanna convenience-loader zero-or-None parsing without modifying vendor sources.','files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files)) if p.is_file()}}
p=OUT/'recovery.json';assert not p.exists();p.write_text(json.dumps(r,indent=2)+'\n');print('RECOVERY_REGISTERED',sha(p))
