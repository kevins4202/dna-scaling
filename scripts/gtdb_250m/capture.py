"""Pin a fresh zero-update native 250M state before starting the LR candidates."""
import importlib.util,pathlib,torch
ROOT=pathlib.Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('runner250',ROOT/'scripts/gtdb_250m/run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
original=m.setup_model_and_optimizer
class Done(Exception):pass
def capture(*a,**kw):
 c=kw['global_config'];folder=ROOT/'checkpoints/gtdb-250m-v1/canonical-zero'
 assert not folder.exists(),'Do not overwrite canonical initialization'
 c.save=str(folder);c.iteration=0
 result=original(*a,**kw);engine=result[0]
 count=sum(x.numel() for x in engine.module.parameters());assert count==244334860,count
 digest=m.helpers.parameter_digest(engine.module);masters=m.master_digest(engine)
 assert not m.helpers.counters(engine) or all(x==0 for x in m.helpers.counters(engine))
 m.save_ds_checkpoint(0,engine,c)
 assert m.helpers.parameter_digest(engine.module)==digest and m.master_digest(engine)==masters
 files=list((folder/'global_step0').glob('*.pt'));assert len(files)>=2
 m.write(m.OUT/'canonical-zero.json',{'optimizer_updates':0,'parameter_count':count,'parameter_buffer_sha256':digest,'fp32_masters_sha256':masters,'checkpoint_dir':str(folder.relative_to(ROOT)),'files_sha256':{str(x.relative_to(ROOT)):m.sha(x) for x in files},'protocol_sha256':m.sha(m.OUT/'run-protocol.json')})
 print('CANONICAL_250M_ZERO_SAVED',count,digest,flush=True);raise Done()
m.setup_model_and_optimizer=capture
try:m.main()
except Done:
 if torch.distributed.is_initialized():torch.distributed.destroy_process_group()
