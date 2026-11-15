"""Fresh native reload must replay the completed control's initial validation exactly."""
import importlib.util,pathlib,torch
ROOT=pathlib.Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-5m-init-recovery-v1'
spec=importlib.util.spec_from_file_location('recovery_adapter',ROOT/'scripts/gtdb_5m_recovery/run.py');adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter);runner=adapter.runner
runner.OUT=OUT/'scratch/zero-replay';runner.OUT.mkdir(parents=True,exist_ok=True)
for n in ['run-protocol.json','dataset.json','control.json']:(runner.OUT/n).write_bytes((ROOT/'reports/gtdb-5m-lr-wd-v1'/n).read_bytes())
setup=runner.setup_model_and_optimizer
class Verified(Exception):pass
def verify(*a,**kw):
 result=setup(*a,**kw);engine=result[0]
 quick=runner.rows(ROOT/'data/gtdb-study-v1/validation-quick.jsonl');old=runner.read(ROOT/'reports/gtdb-5m-lr-v1/5m-lr1e-3/eval-step0-validation-quick.json')['evaluation']['records'];indices=[0,len(quick)//2,len(quick)-1]
 before=runner.helpers.parameter_digest(engine.module);masters=adapter.master_digest(engine)
 with torch.no_grad():actual=runner.evaluate(engine,[quick[i] for i in indices])
 diffs=[]
 for i,r in zip(indices,actual['records']):
  assert r['id']==old[i]['id'] and r['tokens']==old[i]['tokens'];diffs.append(abs(r['nll_sum']-old[i]['nll_sum'])/r['tokens'])
 assert max(diffs)<1e-6,diffs
 assert before==runner.helpers.parameter_digest(engine.module) and masters==adapter.master_digest(engine)
 assert not runner.helpers.counters(engine) or all(s==0 for s in runner.helpers.counters(engine))
 runner.write(OUT/'zero-replay.json',{'strict_native_reload':True,'optimizer_updates':0,'original_control_step0_mean_nll_differences':diffs,'max_mean_nll_difference':max(diffs),'limit':1e-6,'parameter_buffer_sha256':before,'fp32_masters_sha256':masters,'recovery_sha256':runner.sha(OUT/'recovery.json')})
 print('ZERO_REPLAY_VERIFIED',diffs,flush=True);raise Verified()
runner.setup_model_and_optimizer=verify
try:runner.main()
except Verified:
 if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
