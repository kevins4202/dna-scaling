"""Load the pinned zero-update native state, then run the unchanged factorial trainer."""
import hashlib,importlib.util,json,pathlib,torch,random,numpy as np
from savanna import mpu
from savanna.checkpointing import check_checkpoint_args
ROOT=pathlib.Path(__file__).resolve().parents[2];RECOVERY=ROOT/'reports/gtdb-5m-init-recovery-v1'
spec=importlib.util.spec_from_file_location('registered_5m_factorial',ROOT/'scripts/gtdb_lr_wd/run.py');runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
original_guard=runner.guard;original_setup=runner.setup_model_and_optimizer;original_wandb_init=runner.wandb.init

def guard():
 p=original_guard();r=runner.read(RECOVERY/'recovery.json')
 assert runner.sha(runner.OUT/'run-protocol.json')==r['original_protocol_sha256']
 for n,h in r['files_sha256'].items():assert runner.sha(ROOT/n)==h,n
 return p

def master_digest(engine):
 h=hashlib.sha256()
 for t in engine.optimizer.state_dict()['single_partition_of_fp32_groups']:
  assert t.dtype==torch.float32;h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()

def setup(*a,**kw):
 config=kw['global_config'];result=original_setup(*a,**kw);engine,optimizer,_=result;engine.lr_scheduler=None
 receipt=runner.read(RECOVERY/'canonical-zero.json')
 # The Savanna convenience loader treats iteration0 as missing via `0 or None`.
 # Use its same native DeepSpeed restore and explicit client/RNG validation.
 checkpoint,client=engine.load_checkpoint(str(ROOT/receipt['checkpoint_dir']),tag='global_step0',load_optimizer_states=True,load_lr_scheduler_states=False,load_module_strict=True)
 assert checkpoint is not None and client['iteration']==0 and engine.global_steps==0
 check_checkpoint_args(global_config=config,checkpoint_args=client['args'])
 random.setstate(client['random_rng_state']);np.random.set_state(client['np_rng_state']);torch.set_rng_state(client['torch_rng_state']);torch.cuda.set_rng_state(client['cuda_rng_state']);mpu.get_cuda_rng_tracker().set_states(client['rng_tracker_states'])
 config.iteration=0
 actual=runner.helpers.parameter_digest(engine.module);assert actual==receipt['parameter_buffer_sha256']
 assert master_digest(engine)==receipt['fp32_masters_sha256']
 steps=runner.helpers.counters(engine);assert not steps or all(x==0 for x in steps)
 print('PINNED_ZERO_INITIALIZATION_VERIFIED',actual,flush=True)
 return result

def wandb_init(*a,**kw):
 kw['config']=dict(kw.get('config',{}),initialization_recovery_sha256=runner.sha(RECOVERY/'recovery.json'),canonical_zero_receipt_sha256=runner.sha(RECOVERY/'canonical-zero.json'),initialization_recovery='exact control-matching zero-update native checkpoint; original parameters, masters, RNG, data and schedule; no trained-weight warm start',execution_host='vivace')
 return original_wandb_init(*a,**kw)
runner.guard=guard;runner.setup_model_and_optimizer=setup;runner.wandb.init=wandb_init
if __name__=='__main__':runner.main()
