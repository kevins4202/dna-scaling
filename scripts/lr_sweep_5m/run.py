"""Use the tested sweep trainer with an independently frozen original-data 5M study."""
import importlib.util,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'scripts/lr_sweep'
sys.path.insert(0,str(BASE))
spec=importlib.util.spec_from_file_location('tested_sweep_trainer',BASE/'run.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
OUT=ROOT/'reports/lr-sweep-5m-v1';DATA=ROOT/'data/lr-sweep-5m-v1'
def guard():
 p=json.loads((OUT/'protocol.json').read_text())
 for n,h in p['inputs_sha256'].items():assert runner.sha(ROOT/n)==h,n
 assert p['known_train_validation_source_group_overlap']==p['known_train_test_source_group_overlap']==0
 return p
runner.OUT=OUT;runner.DATA=DATA;runner.guard=guard
if __name__=='__main__':runner.main()
