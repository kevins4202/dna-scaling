"""Test the corrected production constructor, including FP32 masters, under allocator poisoning."""
from pathlib import Path
import os,sys,types
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/gtdb_mup'))
variant=os.environ['MUP_AUDIT_VARIANT'];assert variant in ['production-clean','production-poison']
source=(Path(__file__).parent/'native_snapshot.py').read_text().replace('gtdb-5m-mup-v1','gtdb-mup-initialization-audit-v1/'+variant)
source=source.replace(" assert mode in ['capture','coord','smoke','smoke-verify','train','verify']"," assert mode=='coord'")
source=source.replace("setup=adapter.install(template,lambda x:manifest.extend(x))","setup=adapter.install(template,lambda x:manifest.extend(x));wrap_constructor(training)")
source=source.replace("engine.lr_scheduler=None","""engine.lr_scheduler=None
 assert all(bool(p.isfinite().all()) for p in engine.module.parameters())
 masters=engine.optimizer.state_dict()['single_partition_of_fp32_groups']
 assert masters and all(p.dtype==torch.float32 and bool(p.isfinite().all()) for p in masters)
 skips={n:{'count':p.numel(),'nonzero':int(p.count_nonzero())} for n,p in engine.module.named_parameters() if n.endswith('.conv_bias')}
 assert len(skips)==8 and all(x['nonzero']==0 for x in skips.values())
 write(trial/'production-init.json',{'parameter_count':sum(p.numel() for p in engine.module.parameters()),'parameters_and_buffers_sha256':ref.helpers.parameter_digest(engine.module),'fp32_masters_sha256':ref.master_digest(engine),'all_parameters_and_fp32_masters_finite':True,'skip_coefficients':skips,'protocol_sha256':ph,'optimizer_updates':0,'allocator_poisoned':VARIANT=='production-poison'})
 torch.distributed.destroy_process_group();return""")
def wrap_constructor(training):
 if variant!='production-poison':return
 import torch
 original=training.get_model
 def get_model(*args,**kwargs):
  empty=torch.empty
  def poison(*a,**kw):
   x=empty(*a,**kw)
   if x.is_floating_point():x.fill_(float('nan'))
   return x
  torch.empty=poison
  try:return original(*args,**kwargs)
  finally:torch.empty=empty
 training.get_model=get_model
module=types.ModuleType('production_initialization_test');module.__file__=str(p if False else Path(__file__).resolve());module.__dict__.update(wrap_constructor=wrap_constructor,VARIANT=variant);exec(compile(source,module.__file__,'exec'),module.__dict__)
if __name__=='__main__':module.main()
