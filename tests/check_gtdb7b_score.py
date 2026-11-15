import math,sys,torch
sys.path.insert(0,'scripts/gtdb_7b')
from common import score
torch.set_num_threads(4)
z=torch.zeros(1,4096,512);target=torch.full((1,4096),ord('A'),dtype=torch.long)
z[0,-1,1]=100;target[0,-1]=1
r=score(z,target,4095)
assert r['tokens']==4095 and abs(r['nll_sum']/4095-math.log(512))<1e-6 and r['correct']==0
z[:,:4095,ord('A')]=8;r=score(z,target,4095)
assert r['correct']==4095 and abs(r['nll_sum']/4095-math.log(1+511*math.exp(-8)))<1e-6
print('PASS: full 512-vocabulary CE, padded target excluded, independent CE, correct count.')
