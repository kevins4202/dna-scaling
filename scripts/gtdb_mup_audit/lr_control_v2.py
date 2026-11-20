"""Isolated constant-LR initialization/scaling audit; never launches the scaling grid."""
from pathlib import Path
import os,sys,types
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/gtdb_mup'),str(Path(__file__).parent)]
import instrument
variant='lr1e3-zero33-v2';assert os.environ['MUP_AUDIT_VARIANT']==variant
source=(Path(__file__).parent/'native_snapshot.py').read_text()
source=source.replace("gtdb-5m-mup-v1","gtdb-mup-initialization-audit-v1/"+variant)
# Configs are the unchanged registered width-family configs, outside the audit output namespace.
source=source.replace("ROOT/'configs/gtdb-mup-initialization-audit-v1/"+variant+"'","ROOT/'configs/gtdb-5m-mup-v1'")
source=source.replace(" assert mode in ['capture','coord','smoke','smoke-verify','train','verify']"," assert mode=='coord'")
source=source.replace("end=33 if mode=='coord' else","end=33 if mode=='coord' else")
source=source.replace("base_lr=adapter.scheduled_base_lr(step,peak)","base_lr=peak")
source=source.replace("name=Path(c.save).name;peak=c.lr;","name=Path(c.save).name;c.lr=.001;c.optimizer[\"params\"][\"lr\"]=.001;peak=c.lr;")
needle="setup=adapter.install(template,lambda x:manifest.extend(x))"
assert needle in source
source=source.replace(needle,needle+";instrument.install('zero',c,trial,ph)")
source=source.replace("engine.lr_scheduler=None","engine.lr_scheduler=None;instrument.begin(engine,c,trial,ph)")
source=source.replace("tracked={n:p.detach().clone() for n,p in engine.module.named_parameters() if n in wanted};assert len(tracked)==4","tracked={n:p.detach().clone() for n,p in engine.module.named_parameters()}")
source=source.replace("c.iteration=step;current_step[0]=step","c.iteration=step;current_step[0]=step;instrument.STEP=step")
source=source.replace("if n in ['sequential.0','sequential.2','sequential.7','sequential.13','sequential.15']:","if n in ['sequential.0']+['sequential.'+str(i) for i in range(2,14)]+['sequential.15']:")
source=source.replace("assert len(handles)==5","assert len(handles)==14")
source=source.replace("def collect(module,args,output):","def collect(module,args,output):\n     if instrument.ACTIVE:return")
source=source.replace("engine.get_global_grad_norm()","instrument.norm(engine)")
source=source.replace("training.train_step(c,timers,iterator,engine,optimizer,None,None,profiler)","instrument.train_step(c,timers,iterator,engine,optimizer,None,None,profiler)")
source=source.replace("seconds=time.monotonic()-start;loss=", "instrument.probe(engine,step);seconds=time.monotonic()-start;loss=")
source=source.replace("run.finish();torch.distributed.destroy_process_group()","instrument.finish(trial,ph);run.finish();torch.distributed.destroy_process_group()")
if variant.startswith('untied-zero-cold33-fa2'):
 source=source.replace("end=33 if mode=='coord' else","end=33 if mode=='coord' else")
 source=source.replace("assert coordinates and all(math.isfinite(v['mean_abs']) and v['mean_abs']>0 for v in coordinates)","assert coordinates and all(math.isfinite(v['mean_abs']) and (v['mean_abs']==0. if v['module']=='logits' and v['step']==1 else v['mean_abs']>0.) for v in coordinates)")
if variant.startswith('untied'):
 source=source.replace("if c.hidden_size==224:assert actual_count==5223358,actual_count","if c.hidden_size==224:assert actual_count==5338046,actual_count")
 source=source.replace("embedding=dict(engine.module.named_parameters())['sequential.0.word_embeddings.weight']","embedding=dict(engine.module.named_parameters())['sequential.16.weight']")
runner=types.ModuleType('constant_lr_audit');runner.__file__=str(Path(__file__).resolve());runner.__dict__.update(instrument=instrument,variant=variant);exec(compile(source,runner.__file__,'exec'),runner.__dict__)
if __name__=='__main__':runner.main()
