import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/lr_sweep'));from common import *
result={};initial=[]
for label in RATES:
 name='100m-'+label;c=read(OUT/f'{name}-complete.json');v=read(OUT/f'{name}-verification.json')
 assert c['protocol_sha256']==sha(OUT/'protocol.json') and c['progress_sha256']==sha(OUT/f'{name}-progress.json') and c['verification_sha256']==sha(OUT/f'{name}-verification.json')
 assert v['max_record_mean_nll_difference']<1e-6
 initial.append(read(OUT/f'{name}-initial.json')['initial_parameter_buffer_sha256']);result[label]={'final_validation_nll':v['validation_nll'],'processed_tokens':c['processed_tokens'],'completion_sha256':sha(OUT/f'{name}-complete.json')}
assert len(set(initial))==1
write(OUT/'100m-complete.json',{'complete':True,'three_100m_rates_verified':True,'results':result,'best_final_validation_rate':min(result,key=lambda k:result[k]['final_validation_nll']),'protocol_sha256':sha(OUT/'protocol.json'),'launch_correction_sha256':sha(OUT/'100m-launch-correction.json'),'cross_size_limit':'5M uses the original100M corpus;100M uses an expanded new2B corpus. Different data and budgets preclude attributing cross-size effects solely to parameter count.'})
print('100M_GRID_VERIFIED_COMPLETE',result)
