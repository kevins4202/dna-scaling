import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/lr_sweep'));from common import *
OUT=ROOT/'reports/lr-sweep-5m-v1';results={};initial=[]
for label in RATES:
 name='5m-'+label;c=read(OUT/f'{name}-complete.json');v=read(OUT/f'{name}-verification.json');p=read(OUT/f'{name}-progress.json')
 assert c['protocol_sha256']==sha(OUT/'protocol.json') and c['progress_sha256']==sha(OUT/f'{name}-progress.json')
 assert c['verification_sha256']==sha(OUT/f'{name}-verification.json') and v['max_record_mean_nll_difference']<1e-6
 initial.append(read(OUT/f'{name}-initial.json')['initial_parameter_buffer_sha256']);results[label]={'final_validation_nll':v['validation_nll'],'processed_tokens':c['processed_tokens'],'verification_sha256':sha(OUT/f'{name}-verification.json')}
assert len(set(initial))==1
write(OUT/'complete.json',{'complete':True,'three_rates_verified':True,'results':results,'best_final_validation_rate':min(results,key=lambda k:results[k]['final_validation_nll']),'initial_parameter_buffer_sha256':initial[0],'protocol_sha256':sha(OUT/'protocol.json'),'limits':'One seed; validation-based LR selection. No test performance evaluation.'})
print('5M_GRID_VERIFIED_COMPLETE',results)
