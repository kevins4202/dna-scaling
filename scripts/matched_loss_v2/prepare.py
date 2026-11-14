import json,subprocess,yaml
from pathlib import Path
from common import ROOT,OUT,DATA,sha,write
OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
if (OUT/'protocol.json').exists():
 from common import guard
 guard();print('EXISTING_PROTOCOL_VERIFIED');raise SystemExit
train=[json.loads(s) for s in (ROOT/'data/mixture-100m-bounded/train.jsonl').open()]
group=lambda r:r['source_shard']+'::'+str(r['source_row'])
train_groups={group(r) for r in train};panels={}
for split,filename in [('validation','valid'),('test','test')]:
 rows=[json.loads(s) for s in (ROOT/f'data/mixture-100m-bounded/{filename}.jsonl').open()]
 assert not train_groups&{group(r) for r in rows}
 assert all(2<=len(r['text'])<=4096 for r in rows)
 panels[split]=[dict(r,id=f'{split}-{i}') for i,r in enumerate(rows)]
assert not {group(r) for r in panels['validation']}&{group(r) for r in panels['test']}
write(DATA/'panels.json',panels)
files=[DATA/'panels.json']+list((ROOT/'scripts/matched_loss_v2').glob('*'))
for size in ['5m','10m','25m','50m','100m']:
 c=json.loads((ROOT/f'configs/models/{size}.yml').read_text())
 c.update({'save':f'../../checkpoints/matched-loss-v2/{size}','debug_print':False,'use_wandb':False,'master_port':29531,'load':f'../../checkpoints/{size}','checkpoint_validation_with_forward_pass':False,'use_checkpoint_lr_scheduler':True,'no_load_optim':False,'no_load_rng':False})
 path=ROOT/f'configs/matched-loss-v2/{size}.yml';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(yaml.safe_dump(c));files+=[path,ROOT/f'configs/models/{size}.yml',ROOT/f'checkpoints/{size}/global_step3051/mp_rank_00_model_states.pt',ROOT/f'checkpoints/{size}/global_step3051/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt']
release=json.loads((ROOT/'reports/evo7b-baseline/download-manifest.json').read_text());assert release['status']=='verified'
files += [ROOT/release['checkpoint'],ROOT/'reports/evo7b-baseline/download-manifest.json',ROOT/'scripts/baseline/compat.py',ROOT/'configs/data100m.yml',ROOT/'scripts/gpu7_env.sh']
files += [ROOT/f'data/mixture-100m-bounded/{s}.jsonl' for s in ['train','valid','test']]
for vendor in ['savanna','vortex','evo2']:
 folder=ROOT/'vendor'/vendor
 files += list(folder.rglob('*.py'))+list(folder.rglob('*.yml'))
files=[p for p in files if p.is_file() and '__pycache__' not in str(p)]
write(OUT/'protocol.json',{'study':'Matched frozen-checkpoint next-character loss, original five small models and released Evo2 7B; no training or selection','released_checkpoint':release['checkpoint'],'models':['5m','10m','25m','50m','100m','evo2_7b_base'],'evaluation':{'splits':'Full original prepared validation and test splits; never select checkpoints or settings from outcomes','context':4096,'batch_size':1,'input_case':'uppercase ASCII chars, preserving original target case only for secondary weight','targets':'within-record next characters; score length(text)-1; exclude all appended padding and synthetic EOD targets','padding_token':1,'bos':False,'vocabulary':512,'primary':'ordinary unweighted full-vocabulary cross entropy, natural-log units, token-weighted aggregate; perplexity=exp(NLL)','secondary':'historical lowercase-weight .1 loss divided by token count; canonical ACGT-only and conditional scores explicitly separated','precision':'Native BF16 runtime parameter policies; identical process-local float64/complex128 FFT transforms on all6 models; no autocast blanket or cache; native operator boundary casts. Small models restored through original engine including optimizer masters, no training. Fresh process replay of3 records per split per model <1e-6 NLL.','verification':'strict reload, checkpoint before/after hashes, finite all logits, CE checked against independent float64 logsumexp, three exact-repeat and future-suffix perturbation probes per model','causality_max_probability_l1_limit':1e-6,'bootstrap':'paired whole source group within category, 2000 draws seed6242, exploratory unadjusted intervals'},'training_overlap':{'small_model_source_group_overlap':0,'released_pretraining_overlap':'unknown, cannot certify held-out from released pretraining'},'limits':['External 7B training data/history/token budget differ; this is a matched evaluation, not controlled parameter scaling.','Both splits are existing project splits; validation used in previous diagnostics and test previously reported for small models.','Full-vocabulary includes ambiguous characters and source markers; canonical-only supplementary metrics included.','Precision-controlled standalone evaluation may differ from old runtime/logged losses; compare the six fresh results to each other.'],'vendor_commits':{v:subprocess.check_output(['git','-C',str(ROOT/'vendor'/v),'rev-parse','HEAD'],text=True).strip() for v in ['vortex','evo2']},'supersedes_prelaunch_failure':{'prior_protocol_sha256':sha(ROOT/'reports/matched-loss-v1/protocol.json'),'reason':'Prior attempt failed config type validation before model evaluation; no measured outputs. Restore native small runtime, YAML-safe numeric serialization, shared FFT reference and fresh-process replay. Old protocol and failure logs retained.'},'inputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}})
print('MATCHED_REGISTERED',{k:len(v) for k,v in panels.items()},flush=True)
