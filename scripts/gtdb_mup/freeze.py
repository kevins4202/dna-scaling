"""Register the new isolated study; never overwrite an existing protocol."""
from pathlib import Path
import json,hashlib,shutil
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-5m-mup-v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def main():
 assert not (OUT/'protocol.json').exists(),'Registration exists; retain it and explicitly version any correction.'
 dataset=json.loads((ROOT/'reports/gtdb-5m-lr-v1/dataset.json').read_text())
 for name,h in dataset['files_sha256'].items():assert sha(ROOT/name)==h,name
 assert dataset['train_context_tokens']==99975168 and dataset['validation_genomes']==512
 shutil.copyfile(ROOT/'reports/gtdb-5m-lr-v1/dataset.json',OUT/'dataset.json')
 legacy=json.loads((ROOT/'reports/gtdb-5m-lr-v1/run-protocol.json').read_text())
 bound=set(legacy['files_sha256'])
 bound.update(str(p.relative_to(ROOT)) for pattern in ['scripts/gtdb_mup/*.py','scripts/gtdb_mup/*.sh','configs/gtdb-5m-mup-v1/*.yml','third_party/mup/mup/*.py'] for p in ROOT.glob(pattern))
 bound.update(['third_party/mup/LICENSE','third_party/mup/UPSTREAM.json','reports/gtdb-5m-mup-v1/native-template-shapes.json','reports/gtdb-5m-mup-v1/dataset.json','tests/test_gtdb_mup.py','scripts/gtdb_250m/run.py','scripts/lr_sweep/run.py','scripts/loss_budget/common.py'])
 p={'study':'gtdb-5m-mup-v1','registered':'2026-11-18','authorization':'Implement width-muP and queue new12-layer5M comparison, base peak LRs1e-3 and3e-3 with W&B','layers':12,'width':224,'expected_parameters':5223358,'base_width':224,'seed':6200,'science_peak_base_learning_rates':[.001,.003],'steps':3051,'targets':99975168,'warmup_steps':31,'schedule':'linear warmup,cosine to10%peak; effective per-groupLR=base_schedule*muP_LR_multiplier','optimizer':'native DeepSpeed FusedAdam adam_w_mode=True; group LR/WD match officialMuAdamW defaults','betas':[.9,.95],'eps':1e-8,'base_weight_decay':.1,'matrix_scaling':'LR divided by width multiplier, decay multiplied by width multiplier; preserve legacyzeroWD exclusions','parameterization':'native matrix initializers already scale1/sqrt(width); tied embedding corrected to base-width variance; tied readout1/width_mult; FlashAttention softmax scale1/32; channelwise Hyena filters/convs and norms are vector-like','common_initialization':'fresh pinned nativezero state shared by bothLRs; full optimizer masters and RNG; no old trained checkpoint used','data':'unchanged frozen100M GTDB prefix and held-out512-genome full/64-genome quick panels; testunused','coordinate_preflight':{'widths':[224,384,512],'seeds':[6200,6201],'updates_per_case':33,'base_peak_lr':.003,'schedule':'same science31-update linear warmup then cosine; includes peak update31 and two later updates','activation_ratio_limit':4.,'meaning':'coarse implementation sanity check; not proof of hyperparameter transfer'},'completion_gates':['CPU role/optimizer/scheduler tests','all6 coordinate checks and tied-readout contract','two-update native smoke and fresh-process strict reload, per-window NLLdiff<1e-6','native count5223358','no science training before preflight passes'],'queue':'one sequential worker, one idle Presto GPU among2,3,4,6 or Vivace GPU among5,6,7, with study/GPU locks; no stopped250M or500M jobs restarted','files_sha256':{name:sha(ROOT/name) for name in sorted(bound)}}
 (OUT/'protocol.json').write_text(json.dumps(p,indent=2)+'\n');print('Registered',sha(OUT/'protocol.json'))
if __name__=='__main__':main()
