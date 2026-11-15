"""Freeze an exact control-matching initial native state, with zero updates."""
import hashlib,importlib.util,json,pathlib,torch
ROOT=pathlib.Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-5m-init-recovery-v1';CANONICAL=ROOT/'checkpoints/gtdb-5m-init-recovery-v1/canonical-zero'
spec=importlib.util.spec_from_file_location('registered_5m_factorial',ROOT/'scripts/gtdb_lr_wd/run.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
runner.OUT=OUT/'scratch/freeze';runner.OUT.mkdir(parents=True,exist_ok=True)
for n in ['run-protocol.json','dataset.json','control.json']:(runner.OUT/n).write_bytes((ROOT/'reports/gtdb-5m-lr-wd-v1'/n).read_bytes())
original_setup=runner.setup_model_and_optimizer;original_digest=runner.helpers.parameter_digest;holder={}
def masters(engine):
 h=hashlib.sha256()
 for t in engine.optimizer.state_dict()['single_partition_of_fp32_groups']:
  assert t.dtype==torch.float32;h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def setup(*a,**kw):
 config=kw['global_config'];config.save=str(CANONICAL);config.iteration=0
 result=original_setup(*a,**kw);holder.update(engine=result[0],config=config);result[0].lr_scheduler=None;return result
runner.setup_model_and_optimizer=setup
class Frozen(Exception):pass
def freeze(module):
 engine=holder['engine'];digest=original_digest(module);control=runner.read(ROOT/'reports/gtdb-5m-lr-v1/5m-lr1e-3/initial.json')
 assert digest==control['parameter_buffer_sha256'];steps=runner.helpers.counters(engine);assert not steps or all(x==0 for x in steps)
 assert not CANONICAL.exists(),'Canonical initial checkpoint is immutable'
 before=masters(engine);runner.save_ds_checkpoint(0,engine,holder['config'])
 assert original_digest(module)==digest and masters(engine)==before
 files=list((CANONICAL/'global_step0').glob('*.pt'));assert len(files)>=2
 runner.write(OUT/'canonical-zero.json',{'optimizer_updates':0,'optimizer_steps':steps,'seed':6200,'parameter_buffer_sha256':digest,'fp32_masters_sha256':before,'checkpoint_dir':str(CANONICAL.relative_to(ROOT)),'files_sha256':{str(f.relative_to(ROOT)):runner.sha(f) for f in files},'original_protocol_sha256':runner.sha(ROOT/'reports/gtdb-5m-lr-wd-v1/run-protocol.json')})
 print('CANONICAL_ZERO_SAVED',digest,flush=True);raise Frozen()
runner.helpers.parameter_digest=freeze
try:runner.main()
except Frozen:
 if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
