"""Bind prepared DNA, native training code and sweep configurations before launch."""
import hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/gtdb-5m-lr-v1'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 subprocess.run([sys.executable,str(ROOT/"scripts/gtdb_study/verify_data.py")],check=True)
 files=[OUT/'dataset.json',OUT/'verification-data.json',ROOT/'scripts/loss_budget/common.py',ROOT/'scripts/lr_sweep/run.py',ROOT/'scripts/lr_sweep/common.py']
 files+=list((ROOT/'scripts/gtdb_study').glob('*.py'))+list((ROOT/'scripts/gtdb_study').glob('*.sh'))+list((ROOT/'configs/gtdb-5m-lr-v1').glob('*.yml'))
 files += [ROOT/'vendor/savanna'/n for n in ['savanna/training.py','savanna/checkpointing.py','savanna/model/backbone.py','savanna/model/operators/hyena/hyena.py']]
 protocol={'study':'gtdb-5m-lr-v1','peak_learning_rates':[1e-4,3e-4,1e-3],'optimizer_updates':3051,'processed_tokens_per_trial':3051*32768,'warmup_updates':31,'cosine_final_lr_fraction':.1,'seed':6200,'gradient_accumulation':8,'micro_batch':1,'context':4096,'loss':'ordinary next-base cross entropy on uppercase ACGT; no lowercase reweighting',
 'validation':'same fixed 512-genome/4096-window panel and 64-genome quick subset for all trials; no test evaluation',
 'evaluation_numerics':'optimizer-managed BF16 weights and reference FFT64; strict fresh-process replay <1e-6 per window',
 'wandb':{'enabled':True,'logger':'dedicated live SDK logger; upstream logger disabled to prevent duplicate runs','entity':'ksong_','project':'dna-scaling','group':'gtdb-5m-lr-v1','metrics':'every update: NLL, LR, gradient norm, throughput and memory; fixed-panel NLL/perplexity/accuracy/domain results at registered intervals'},
 'allocation':'one idle physical Vivace GPU, all trials sequential; no existing workload interrupted',
 'files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}}
 path=OUT/'run-protocol.json'
 if path.exists():assert json.loads(path.read_text())==protocol,'Frozen run inputs changed'
 else:path.write_text(json.dumps(protocol,indent=2,sort_keys=True)+'\n')
 print('RUN_PROTOCOL_FROZEN',sha(path),flush=True)
 subprocess.run([sys.executable,str(ROOT/'scripts/gtdb_study/log_preparation.py')],check=True)
if __name__=='__main__':main()
