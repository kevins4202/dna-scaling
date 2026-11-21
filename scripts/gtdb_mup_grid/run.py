"""Registered native12-layer muP pilot; explicit per-group scheduler, W&B and native resume."""
import os,sys,contextlib,signal,time,json,hashlib,random,importlib.util,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import adapter
import torch,numpy as np,wandb,yaml
import savanna.training as training
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.checkpointing import save_ds_checkpoint,load_checkpoint,check_checkpoint_args
from savanna import mpu
from savanna.utils import Timers
from savanna.profiler import EmptyProfiler
spec=importlib.util.spec_from_file_location('gtdb_reference',ROOT/'scripts/gtdb_250m/run.py');ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
STUDY='gtdb-official-mup-grid-v1'
WIDTH=int(os.environ['MUP_GRID_WIDTH']);assert WIDTH in [224,320,384,448,512]
CELL=os.environ['MUP_GRID_CELL']
CASE=json.loads((ROOT/'reports'/STUDY/'cases.json').read_text())[CELL]
OUT=ROOT/'reports'/STUDY/f'w{WIDTH}';LOG=ROOT/'logs'/STUDY/f'w{WIDTH}';CKPT=ROOT/'checkpoints'/STUDY/f'w{WIDTH}'
DATA=ROOT/'data/gtdb-study-v1'
sha=ref.sha;write=ref.write;read=ref.read;rows=ref.rows
TOTAL=CASE['steps'];WARMUP=CASE['warmup_steps']
QUICK={0,WARMUP,*range(250,TOTAL,250),TOTAL};FULL={max(1,TOTAL//3),max(1,2*TOTAL//3),TOTAL}
def scheduled(step,peak):return adapter.scheduled_base_lr(step,peak,total=TOTAL,warmup=WARMUP)
STOP=False

def restore_rng(client):
 random.setstate(client['random_rng_state']);np.random.set_state(client['np_rng_state']);torch.set_rng_state(client['torch_rng_state']);torch.cuda.set_rng_state(client['cuda_rng_state']);mpu.get_cuda_rng_tracker().set_states(client['rng_tracker_states'])

def guard():
 p=read(OUT/'protocol.json')
 assert sha(OUT/'family-shapes.json')==p['family_sha256']
 for name,h in p['files_sha256'].items():assert sha(ROOT/name)==h,name
 return p

def main():
 global STOP
 mode=os.environ.get('GTDB_MUP_MODE','train');protocol=guard();ph=sha(OUT/'protocol.json')
 assert protocol['full_grid_launch_allowed'] and protocol['authorization_scope']=='all25_cells_base_lr3e3'
 assert mode in ['capture','smoke','smoke-verify','train','verify']
 c=GlobalConfig.consume_global_config();c.configure_distributed_args();c.build_tokenizer();c.iteration=0
 name=Path(c.save).name;peak=c.lr;assert peak==.003 and name==CELL
 assert protocol['cases'][name]['width']==WIDTH and protocol['cases'][name]['steps']==TOTAL
 assert c.use_mup and c.num_layers==12 and c.seq_length==4096 and c.gradient_accumulation_steps==8
 assert c.to_upper is None and c.lowercase_loss_reweighting==1. and c.weight_decay==.1
 if mode=='coord':c.seed=int(os.environ.get('GTDB_MUP_COORD_SEED','6200'));assert c.seed in [6200,6201]
 else:assert c.hidden_size==WIDTH and c.seed==6200
 tag=f'coord-w{c.hidden_size}-s{c.seed}' if mode=='coord' else ('smoke-recipe33-'+name if mode.startswith('smoke') else name)
 trial=OUT/tag;trial.mkdir(parents=True,exist_ok=True)
 folder=CKPT/tag;folder.mkdir(parents=True,exist_ok=True);c.save=str(folder);c.log_dir=str(LOG/tag);c.load=None
 initialize_megatron(global_config=c);torch.set_num_threads(4)
 template=read(OUT/'family-shapes.json')
 manifest=[]
 setup=adapter.install(template,lambda x:manifest.extend(x))
 with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):engine,optimizer,_=setup(global_config=c,use_cache=False,iteration=0)
 engine.lr_scheduler=None
 actual_count=sum(p.numel() for p in engine.module.parameters())
 assert actual_count=={224:5223358,320:10411060,384:14852568,448:20080508,512:26094880}[WIDTH],actual_count
 assert all('mup_lr_multiplier' in g for g in engine.optimizer.param_groups)
 write(trial/'mup-parameters.json',{'width':c.hidden_size,'base_width':224,'parameter_count':actual_count,'parameters':manifest,'protocol_sha256':ph})
 if mode=='capture':
  assert not (OUT/'canonical-zero.json').exists()
  folder=CKPT/'canonical-zero';assert not folder.exists();c.save=str(folder)
  save_ds_checkpoint(0,engine,c)
  files=list((folder/'global_step0').glob('*.pt'));assert len(files)>=2
  write(OUT/'canonical-zero.json',{'optimizer_updates':0,'parameter_count':actual_count,'parameter_buffer_sha256':ref.helpers.parameter_digest(engine.module),'fp32_masters_sha256':ref.master_digest(engine),'checkpoint_dir':str(folder.relative_to(ROOT)),'files_sha256':{str(f.relative_to(ROOT)):sha(f) for f in files},'protocol_sha256':ph})
  torch.distributed.destroy_process_group();return
 if mode!='coord':
  zero=read(OUT/'canonical-zero.json');assert zero['protocol_sha256']==ph
  if protocol['zero_sources'].get(str(WIDTH)):
   source_zero=read(ROOT/protocol['zero_sources'][str(WIDTH)])
   for key in ['parameter_buffer_sha256','fp32_masters_sha256','files_sha256','checkpoint_dir']:assert zero[key]==source_zero[key],key
  for f,h in zero['files_sha256'].items():assert sha(ROOT/f)==h
  checkpoint,client=engine.load_checkpoint(str(ROOT/zero['checkpoint_dir']),tag='global_step0',load_optimizer_states=True,load_lr_scheduler_states=False,load_module_strict=True)
  assert checkpoint and client['iteration']==0 and engine.global_steps==0
  check_checkpoint_args(global_config=c,checkpoint_args=client['args']);restore_rng(client)
  assert ref.helpers.parameter_digest(engine.module)==zero['parameter_buffer_sha256']
  assert ref.master_digest(engine)==zero['fp32_masters_sha256']
 end=33 if mode=='coord' else 2 if mode.startswith('smoke') else TOTAL
 resume=0
 if mode!='coord':
  receipts=[]
  for f in trial.glob('step*-checkpoint.json'):
   d=read(f);assert d['protocol_sha256']==ph
   for n,h in d['files_sha256'].items():assert sha(ROOT/n)==h,n
   receipts.append(d['step'])
  resume=max(receipts,default=0)
  if resume:
   c.load=str(folder);c.iteration=resume
   with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):loaded=load_checkpoint(c,engine,optimizer,None,iteration=resume)
   assert loaded==resume
  else:
   write(trial/'initial.json',{'seed':c.seed,'parameter_count':actual_count,'parameter_buffer_sha256':ref.helpers.parameter_digest(engine.module),'fp32_masters_sha256':ref.master_digest(engine),'protocol_sha256':ph})
 # Drop legacy unsupported values; set the science peak independently of the zero-state group lrs.
 adapter.apply_lr(engine.optimizer.param_groups,scheduled(resume,peak))
 group_manifest=[{'group':i,'lr_multiplier':g['mup_lr_multiplier'],'weight_decay':g['weight_decay'],'parameter_elements':sum(p.numel() for p in g['params'])} for i,g in enumerate(engine.optimizer.param_groups)]
 expected_matrix_multiplier=224/WIDTH
 assert any(abs(g['mup_lr_multiplier']-expected_matrix_multiplier)<1e-12 for g in engine.optimizer.param_groups)
 assert all(any(abs(g['mup_lr_multiplier']-m)<1e-12 for m in [1.,expected_matrix_multiplier]) for g in engine.optimizer.param_groups)
 write(trial/'optimizer-groups.json',{'groups':group_manifest,'base_weight_decay':.1,'optimizer':'DeepSpeed FusedAdam adam_w_mode=True; official mup.MuAdam with FusedAdam backend','protocol_sha256':ph})
 runid=hashlib.sha256((STUDY+'/'+str(WIDTH)+'/'+tag+'/'+ph).encode()).hexdigest()[:16]
 run=wandb.init(entity='ksong_',project='dna-scaling',id=runid,name='gtdb-mup-'+tag,group=STUDY,job_type='coordinate-check' if mode=='coord' else 'checkpoint-verification' if 'verify' in mode else 'smoke' if mode=='smoke' else 'train',resume='allow',config={'training_config':yaml.safe_load((ROOT/'configs'/STUDY/f'{name}.yml').read_text()),'parameterization':'official mup APIs with native Hyena integration','protocol_sha256':ph,'layers':12,'width':c.hidden_size,'base_width':224,'parameters':actual_count,'base_peak_lr':peak,'base_weight_decay':.1,'betas':[.9,.95],'eps':1e-8,'seed':c.seed,'context_bases':4096,'global_batch_targets':32768,'steps':end,'science_horizon_steps':TOTAL,'warmup_steps':WARMUP,'coordinate_learning_rate_mode':'constant_peak_no_warmup' if mode=='coord' else None,'native_group_scaling':group_manifest,'data':'nested prefix of frozen screened GTDB2B stream; fixed genome/species-heldout validation','host':__import__('socket').gethostname(),'physical_gpu':os.environ['CUDA_VISIBLE_DEVICES'],'full_grid_launch_allowed':True,'nominal_training_targets':CASE['nominal_targets'],'actual_training_targets':TOTAL*32768,'fit_partition':CASE['fit_partition'],'comparison_scope':'All25 independent size/data endpoints; same officialmuP recipe, baseLR3e-3, own1percent warmup/cosine horizon'},settings=wandb.Settings(disable_code=True,disable_git=True,console='off',init_timeout=120,x_stats_gpu_device_ids=[int(os.environ['CUDA_VISIBLE_DEVICES'])]))
 write(trial/'wandb.json',{'id':run.id,'url':run.url,'protocol_sha256':ph})
 run.define_metric('tokens_seen');run.define_metric('optimizer_step')
 for pat in ['train/*','eval/*','perf/*','mup/*']:run.define_metric(pat,step_metric='tokens_seen')
 artifact=wandb.Artifact('mup-groups-'+tag,type='parameterization');artifact.add_file(str(trial/'mup-parameters.json'));artifact.add_file(str(trial/'optimizer-groups.json'));run.log_artifact(artifact)
 panels={n:rows(DATA/(n+'.jsonl')) for n in ['validation','validation-quick','training-panel']}
 if mode.startswith('smoke'):panels={k:v[:2] for k,v in panels.items()}
 def eval_at(step,panel):
  path=trial/f'eval-step{step}-{panel}.json'
  if path.exists():
   d=read(path);assert d['protocol_sha256']==ph;return d['evaluation']
  with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):result=ref.evaluate(engine,panels[panel])
  write(path,{'step':step,'processed_tokens':step*32768,'panel':panel,'evaluation':result,'protocol_sha256':ph})
  metrics={'tokens_seen':step*32768,'optimizer_step':step}
  for key in ['ordinary_nll','genome_macro_nll','perplexity','accuracy','genomes','tokens']:metrics['eval/'+panel+'/'+key]=result[key]
  run.log(metrics);print('MUP_EVAL',tag,step,panel,result['genome_macro_nll'],flush=True);return result
 def checkpoint(step):
  c.iteration=step
  with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):save_ds_checkpoint(step,engine,c)
  files=list((folder/f'global_step{step}').glob('*.pt'));assert len(files)>=2
  write(trial/f'step{step}-checkpoint.json',{'step':step,'protocol_sha256':ph,'files_sha256':{str(f.relative_to(ROOT)):sha(f) for f in files}})
  if mode=='train':
   import shutil
   old=sorted((x for x in folder.glob('global_step*') if x.is_dir()),key=lambda x:int(x.name.replace('global_step','')))
   for x in old[:-2]:
    receipt=trial/(x.name.replace('global_step','step')+'-checkpoint.json')
    if receipt.exists():receipt.rename(receipt.with_suffix('.retired.json'))
    shutil.rmtree(x)
 if 'verify' in mode:
  assert resume==end
  expected=read(trial/f'eval-step{end}-validation.json')['evaluation'];before=ref.helpers.parameter_digest(engine.module);masters=ref.master_digest(engine);counters=ref.helpers.counters(engine);assert counters and min(counters)==max(counters)==end
  def forbid(*a,**kw):raise RuntimeError('No optimizer updates during verification')
  engine.step=forbid;engine.optimizer.step=forbid
  actual=ref.evaluate(engine,panels['validation']);diffs=[]
  for x,y in zip(actual['records'],expected['records']):
   assert x['id']==y['id'] and x['tokens']==y['tokens'];diffs.append(abs(x['nll_sum']/x['tokens']-y['nll_sum']/y['tokens']))
  assert len(actual['records'])==len(expected['records']) and max(diffs)<1e-6
  assert ref.helpers.parameter_digest(engine.module)==before and ref.master_digest(engine)==masters and ref.helpers.counters(engine)==counters
  write(trial/'verification.json',{'strict_reload':True,'native_optimizer_layout':True,'parameter_and_master_unchanged':True,'max_window_nll_difference':max(diffs),'limit':1e-6,'protocol_sha256':ph})
  write(trial/'complete.json',{'complete':True,'steps':end,'processed_tokens':end*32768,'final_validation_nll':actual['genome_macro_nll'],'verification_sha256':sha(trial/'verification.json'),'protocol_sha256':ph})
  run.summary.update({'verified_complete':True,'final_validation_nll':actual['genome_macro_nll'],'training_status':'verified_complete'})
 else:
  assert not (trial/'complete.json').exists()
  if resume:
   old=trial/'training.jsonl'
   if old.exists():
    history=rows(old);tail=[r for r in history if r['optimizer_step']>resume]
    if tail:
     archive=trial/f'uncheckpointed-before-resume-{time.time_ns()}.jsonl';archive.write_text(''.join(json.dumps(r)+'\n' for r in tail))
     old.write_text(''.join(json.dumps(r)+'\n' for r in history if r['optimizer_step']<=resume))
  if resume==0 and mode!='coord':
   eval_at(0,'validation-quick');eval_at(0,'training-panel')
   if mode=='train':eval_at(0,'validation')
  # Verify native tied readout scaling on real activations, not just configuration flags.
  if mode=='coord' or mode=='smoke':
   captured={};norm_module=dict(engine.module.named_modules())['sequential.15']
   handle=norm_module.register_forward_hook(lambda module,args,out:captured.update(norm=out.detach()))
   text=panels['validation-quick'][0]['text'];raw=torch.tensor([list(text.encode('ascii'))+[1]*(4097-len(text))],device='cuda')
   with torch.no_grad():
    actual=engine.module((raw[:,:-1],torch.arange(4096,device='cuda')[None,:],None))
    actual=actual[0] if isinstance(actual,(tuple,list)) else actual
    embedding=dict(engine.module.named_parameters())['sequential.0.word_embeddings.weight']
    expected=torch.nn.functional.linear(captured['norm']/embedding.infshape.width_mult(),embedding)
    maximum=float((actual.float()-expected.float()).abs().max());assert maximum<1e-6,maximum
   handle.remove();write(trial/'forward-contract.json',{'tied_readout_max_abs_difference':maximum,'limit':1e-6,'attention_softmax_scale':1/32,'width':c.hidden_size,'protocol_sha256':ph})
  coordinates=[];updates=[];current_step=[0];handles=[]
  if mode=='coord':
   def hook(name):
    def collect(module,args,output):
     t=output[0] if isinstance(output,(tuple,list)) else output
     if isinstance(t,torch.Tensor) and t.is_floating_point():coordinates.append({'step':current_step[0],'module':name,'mean_abs':float(t.detach().float().abs().mean())})
    return collect
   for n,mod in engine.module.named_modules():
    if n in ['sequential.0','sequential.2','sequential.7','sequential.13','sequential.15']:handles.append(mod.register_forward_hook(hook(n)))
   assert len(handles)==5
   handles.append(engine.module.register_forward_hook(hook('logits')))
  data=np.memmap(ROOT/'data/gtdb-100m-v1/train-100m.bin',dtype=np.uint8,mode='r').reshape((-1,4097))
  assert end*8<=len(data)
  def batches():
   for sample in range(resume*8,end*8):yield {'text':torch.from_numpy(np.array(data[sample],dtype=np.int64))[None,:]}
  iterator=batches();timers=Timers(use_wandb=False,tensorboard_writer=None);profiler=EmptyProfiler()
  def stop_signal(*args):
   global STOP
   STOP=True
  signal.signal(signal.SIGTERM,stop_signal);signal.signal(signal.SIGINT,stop_signal)
  with (trial/'training.jsonl').open('a') as history:
   for step in range(resume+1,end+1):
    c.iteration=step;current_step[0]=step
    tracked={}
    if mode=='coord':
     wanted=['sequential.0.word_embeddings.weight','sequential.2.mixer.dense_projection.weight','sequential.3.mixer.mixer.filter.h','sequential.4.mixer.mixer.filter.R']
     tracked={n:p.detach().clone() for n,p in engine.module.named_parameters() if n in wanted};assert len(tracked)==4
    base_lr=peak if mode=='coord' else scheduled(step,peak)
    adapter.apply_lr(engine.optimizer.param_groups,base_lr);start=time.monotonic()
    with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):losses,skipped=training.train_step(c,timers,iterator,engine,optimizer,None,None,profiler)
    if mode=='coord':
     for n,p in engine.module.named_parameters():
      if n in tracked:updates.append({'step':step,'parameter':n,'mean_abs_update':float((p.detach().float()-tracked[n].float()).abs().mean())})
    seconds=time.monotonic()-start;loss=float(losses['lm_loss'])
    if skipped!=0 or not math.isfinite(loss):
     write(trial/'numerical-failure.json',{'step':step,'loss':str(loss),'skipped':int(skipped),'base_lr':base_lr,'protocol_sha256':ph,'status':'nonfinite_or_skipped_update','no_rate_or_recipe_change':True});run.summary['training_status']='numerical_failure';run.finish();raise ArithmeticError('Nonfinite loss or skipped optimizer update')
    assert all(abs(g['lr']-base_lr*g['mup_lr_multiplier'])<1e-15 for g in engine.optimizer.param_groups)
    grad=float(engine.get_global_grad_norm())
    if not math.isfinite(grad):
     write(trial/'numerical-failure.json',{'step':step,'gradient_norm':str(grad),'base_lr':base_lr,'protocol_sha256':ph,'status':'nonfinite_gradient','no_rate_or_recipe_change':True});run.summary['training_status']='numerical_failure';run.finish();raise ArithmeticError('Nonfinite gradient')
    event={'optimizer_step':step,'tokens_seen':step*32768,'train/nll':loss,'train/base_learning_rate':base_lr,'train/gradient_norm':grad,'perf/update_seconds':seconds,'perf/tokens_per_second':32768/seconds,'perf/gpu_memory_allocated_bytes':torch.cuda.memory_allocated()}
    for i,g in enumerate(engine.optimizer.param_groups):event[f'mup/group{i}_lr']=g['lr'];event[f'mup/group{i}_weight_decay']=g['weight_decay']
    history.write(json.dumps(event,allow_nan=False)+'\n');history.flush();run.log(event)
    if step%25==0 or step<=3:print('MUP_TRAIN',tag,step,loss,base_lr,flush=True)
    if mode!='coord':
     if STOP or (ROOT/'logs'/STUDY/'STOP').exists() or (trial/'STOP').exists():
      checkpoint(step);write(trial/'paused.json',{'step':step,'fresh_native_checkpoint':True,'protocol_sha256':ph});run.summary['training_status']='paused_with_checkpoint';run.finish();torch.distributed.destroy_process_group();return
     if step in QUICK or step==end:eval_at(step,'validation-quick');eval_at(step,'training-panel')
     if step in FULL or step==end:eval_at(step,'validation')
     if step%250==0 or step in [WARMUP,end]:checkpoint(step)
  for h in handles:h.remove()
  if mode=='coord':
   assert coordinates and all(math.isfinite(v['mean_abs']) and v['mean_abs']>0 for v in coordinates)
   write(trial/'coordinates.json',{'width':c.hidden_size,'seed':c.seed,'samples':coordinates,'parameter_updates':updates,'protocol_sha256':ph})
   for row in updates:run.log({'tokens_seen':row['step']*32768,'mup/update/'+row['parameter']:row['mean_abs_update']})
   for row in coordinates:run.log({'tokens_seen':row['step']*32768,'mup/activation/'+row['module']:row['mean_abs']})
  run.summary.update({'training_finished':True,'final_optimizer_step':end,'final_tokens_seen':end*32768,'training_status':'awaiting_reload_verification' if mode!='coord' else 'coordinate_samples_collected'})
 run.finish();torch.distributed.destroy_process_group()
if __name__=='__main__':main()
