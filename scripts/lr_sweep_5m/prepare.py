import sys,json,random,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/lr-sweep-5m-v1';DATA=ROOT/'data/lr-sweep-5m-v1'
sys.path.insert(0,str(ROOT/'scripts/lr_sweep'));from common import sha,write,read,rows,group,RATES,STEPS
OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
if (OUT/'protocol.json').exists():
 for n,h in read(OUT/'protocol.json')['inputs_sha256'].items():assert sha(ROOT/n)==h,n
 print('ORIGINAL_DATA_5M_PROTOCOL_VERIFIED');raise SystemExit
train=list(rows(ROOT/'data/mixture-100m-bounded/train.jsonl'));valid=list(rows(ROOT/'data/mixture-100m-bounded/valid.jsonl'));test=list(rows(ROOT/'data/mixture-100m-bounded/test.jsonl'))
groups={group(r) for r in train};assert not groups&{group(r) for r in valid};assert not groups&{group(r) for r in test}
assert sum(len(r['text']) for r in train)==100000000
random.Random(6250).shuffle(train)
with (DATA/'stream-5m.bin').open('wb') as f:
 for r in train:f.write(r['text'].encode('ascii')+b'\0')
assert (DATA/'stream-5m.bin').stat().st_size>=3051*32768+1
write(DATA/'training-panel.json',read(ROOT/'data/loss-budget-v1/panels.json')['train_fixed'])
files=[DATA/'stream-5m.bin',DATA/'training-panel.json',ROOT/'data/loss-budget-v1/panels.json']
files += [ROOT/f'data/mixture-100m-bounded/{s}.jsonl' for s in ['train','valid','test']]
files += [ROOT/f'configs/lr-sweep-v1/5m-{label}.yml' for label in RATES]
files += [p for folder in ['scripts/lr_sweep','scripts/lr_sweep_5m'] for p in (ROOT/folder).glob('*') if p.is_file() and p.suffix in ['.py','.sh']]
files += [ROOT/'scripts/loss_budget/common.py',ROOT/'reports/lr-sweep-v1/design.json',ROOT/'reports/lr-sweep-v1/5m-launch-correction.json']
write(OUT/'protocol.json',{'study':'Fresh 5M learning-rate grid on the original category-balanced100M-character training corpus','rates':RATES,'steps':3051,'processed_tokens':3051*32768,'fresh_seed':6200,'sampling':'One shared deterministic shuffle of the original training records, seed6250, ASCII with EOD0 per source record. No new data are required for this 5M sweep.','schedule':'31-update linear warmup, then cosine decay to10% of peak at update3051. Same native optimizer, architecture and BF16/FFT32 training.','evaluation':'Frozen original319 validation records, ordinary NLL/referenceFFT64, optimizer-managed BF16 layout. No test performance scoring.','known_train_validation_source_group_overlap':0,'known_train_test_source_group_overlap':0,'existing_sequence_screen':'Original validation/test cleanup used minimap2 asm10 >=128bp/90% identity and reverse-complement exact-record deduplication; receipt preserved. Not proof of exhaustive homology independence.','change_from_broad_sweep':'User authorized starting5M immediately on the already prepared original dataset. Its three rates remain controlled within size. Larger-model preparation continues separately. The two model sizes now use different corpora as well as different budgets; do not attribute cross-size differences solely to parameter count.','inputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}})
print('ORIGINAL_DATA_5M_READY',sha(OUT/'protocol.json'),flush=True)
