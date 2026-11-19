"""Single-GPU GTDB LR trials with live W&B and native-layout checkpoint replay."""
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import collections
import numpy as np
import torch
import wandb
import yaml
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import setup_model_and_optimizer, train_step
from savanna.checkpointing import save_ds_checkpoint, load_checkpoint
from savanna.utils import Timers
from savanna.profiler import EmptyProfiler

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/gtdb-20b-v1'
OUT=ROOT/'reports/gtdb-250m-v1'
LOG=ROOT/'logs/gtdb-250m-v1'
RATES={'lr3e-4':3e-4,'lr1e-3':1e-3,'lr3e-3':3e-3}
STEPS=152587
FULL={0,15259,38147,76293,114440,152587}
QUICK={0,1526,7629,15259,22888,30517,38147,45776,53405,61035,68664,76293,83923,91552,99182,106811,114440,122070,129699,137328,144958,152587}
spec=importlib.util.spec_from_file_location('gtdb_reference_evaluator',ROOT/'scripts/loss_budget/common.py')
frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
spec=importlib.util.spec_from_file_location('gtdb_native_checkpoint_helpers',ROOT/'scripts/lr_sweep/run.py')
helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)
sha=frozen.sha
write=frozen.write

def read(p):
    return json.loads(Path(p).read_text())

def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]

def guard():
    p=read(OUT/'run-protocol.json')
    for n,h in p['files_sha256'].items():
        assert sha(ROOT/n)==h,n
    d=read(OUT/'dataset.json')
    for n,h in d['files_sha256'].items():
        assert sha(ROOT/n)==h,n
    return p

def learning_rate(step,peak):
    warmup=1526
    if step<=warmup:
        return peak*step/warmup
    return peak*(.1+.9*.5*(1+math.cos(math.pi*(step-warmup)/(STEPS-warmup))))

def evaluate(engine,panel):
    result=frozen.evaluate(engine,panel)
    by_id={r['id']:r for r in panel}
    grouped=collections.defaultdict(list)
    domains=collections.defaultdict(list)
    for r in result['records']:
        loss=r['nll_sum']/r['tokens']
        grouped[r['group']].append(loss)
        domains[by_id[r['id']]['kingdom']].append(loss)
    means=[sum(x)/len(x) for x in grouped.values()]
    result['genome_macro_nll']=sum(means)/len(means)
    result['genomes']=len(means)
    result['perplexity']=math.exp(result['genome_macro_nll'])
    result['domain_nll']={k:sum(v)/len(v) for k,v in domains.items()}
    return result

def master_digest(engine):
    h=hashlib.sha256()
    for x in engine.optimizer.state_dict()['single_partition_of_fp32_groups']:
        assert x.dtype==torch.float32
        h.update(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

native_setup=setup_model_and_optimizer
def setup_model_and_optimizer(*a,**kw):
    import random
    from savanna import mpu
    from savanna.checkpointing import check_checkpoint_args
    result=native_setup(*a,**kw);engine=result[0];engine.lr_scheduler=None
    if os.environ.get('GTDB250_CAPTURE')=='1':return result
    receipt=read(OUT/'canonical-zero.json')
    for n,h in receipt['files_sha256'].items():assert sha(ROOT/n)==h,n
    checkpoint,client=engine.load_checkpoint(str(ROOT/receipt['checkpoint_dir']),tag='global_step0',load_optimizer_states=True,load_lr_scheduler_states=False,load_module_strict=True)
    assert checkpoint and client['iteration']==0 and engine.global_steps==0
    check_checkpoint_args(global_config=kw['global_config'],checkpoint_args=client['args'])
    random.setstate(client['random_rng_state']);np.random.set_state(client['np_rng_state']);torch.set_rng_state(client['torch_rng_state']);torch.cuda.set_rng_state(client['cuda_rng_state']);mpu.get_cuda_rng_tracker().set_states(client['rng_tracker_states'])
    assert helpers.parameter_digest(engine.module)==receipt['parameter_buffer_sha256']
    assert master_digest(engine)==receipt['fp32_masters_sha256']
    assert not helpers.counters(engine) or all(x==0 for x in helpers.counters(engine))
    return result

def main():
    p=guard()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in [str(i) for i in range(8)]
    smoke=os.environ.get('CIS6200_GTDB_SMOKE')=='1'
    verify=os.environ.get('CIS6200_GTDB_VERIFY')=='1'
    c=GlobalConfig.consume_global_config();c.configure_distributed_args();c.build_tokenizer();c.iteration=0
    name=Path(c.save).name
    label=name.split('-',1)[1]
    peak=RATES[label]
    assert c.load is None and c.train_iters==STEPS and c.gradient_accumulation_steps==8 and c.train_micro_batch_size_per_gpu==1 and c.seq_length==4096
    assert c.to_upper is None, 'Data already uppercase; use ordinary cross entropy'
    end=2 if smoke else (76293 if os.environ.get('GTDB250_SCREEN')=='1' and not verify else STEPS)
    trial_name=('smoke-' if smoke else '')+name
    trial=OUT/trial_name;trial.mkdir(parents=True,exist_ok=True)
    folder=ROOT/'checkpoints/gtdb-250m-v1'/trial_name;folder.mkdir(parents=True,exist_ok=True)
    c.save=str(folder);c.log_dir=str(LOG/trial_name);c.load=None
    initialize_megatron(global_config=c);torch.set_num_threads(4)
    ph=sha(OUT/'run-protocol.json')
    with open(os.devnull,'w') as sink, contextlib.redirect_stdout(sink):
        engine,optimizer,scheduler=setup_model_and_optimizer(global_config=c,use_cache=False,iteration=0)
    engine.lr_scheduler=None
    assert sum(x.numel() for x in engine.module.parameters())==244334860
    actual_decay=sorted({float(pg.get('weight_decay',0)) for pg in engine.optimizer.param_groups})
    assert c.weight_decay in actual_decay and set(actual_decay)<={0.,c.weight_decay}
    write(trial/'optimizer-groups.json',{'requested_weight_decay':c.weight_decay,'actual_group_weight_decays':actual_decay,'protocol_sha256':sha(OUT/'run-protocol.json')})
    panels={n:rows(DATA/(n+'.jsonl')) for n in ['validation','validation-quick','training-panel']}
    if smoke:
        panels={k:v[:2] for k,v in panels.items()}
    receipts=[]
    for f in trial.glob('step*-checkpoint.json'):
        r=read(f);assert r['protocol_sha256']==ph
        for n,h in r['files_sha256'].items():assert sha(ROOT/n)==h,n
        receipts.append(r['step'])
    resume=max(receipts,default=0)
    if resume:
        c.load=str(folder);c.iteration=resume
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
            loaded=load_checkpoint(c,engine,optimizer,None,iteration=resume)
        assert loaded==resume
    else:
        initial={'seed':6200,'parameter_count':sum(x.numel() for x in engine.module.parameters()),'parameter_buffer_sha256':helpers.parameter_digest(engine.module),'protocol_sha256':ph}
        initial_path=trial/'initial.json'
        if initial_path.exists():assert read(initial_path)==initial
        else:write(initial_path,initial)
        if not smoke:
            for other in OUT.glob('250m-*/initial.json'):
                assert read(other)['parameter_buffer_sha256']==initial['parameter_buffer_sha256'],'Initialization differs across rates'
    runid=hashlib.sha256(('gtdb-250m-v1/'+trial_name+'/'+ph).encode()).hexdigest()[:16]
    run=wandb.init(entity='ksong_',project='dna-scaling',id=runid,name='gtdb-'+trial_name,group='gtdb-250m-v1',job_type='checkpoint-verification' if verify else 'smoke' if smoke else 'train',resume='allow',
        config={'study':'gtdb-250m-v1','peak_lr':peak,'weight_decay':c.weight_decay,'initial_parameter_buffer_sha256':read(trial/'initial.json')['parameter_buffer_sha256'],'steps':end,'context_bases':4096,'batch_tokens':32768,'warmup_steps':1526,'schedule':'linear warmup then cosine to 10% peak','seed':6200,'protocol_sha256':ph,'dataset_sha256':sha(OUT/'dataset.json'),'objective':'ordinary uppercase next-base cross entropy','evaluation':'fixed genome-heldout windows, BF16 weights with reference FFT64','physical_gpu':int(os.environ['CUDA_VISIBLE_DEVICES']),'training_config':yaml.safe_load((ROOT/('configs/gtdb-250m-v1/'+name+'.yml')).read_text()),'parameter_count':sum(x.numel() for x in engine.module.parameters())},
        settings=wandb.Settings(disable_code=True,disable_git=True,console='off',init_timeout=120,x_stats_gpu_device_ids=[int(os.environ['CUDA_VISIBLE_DEVICES'])]))
    run.define_metric('tokens_seen');run.define_metric('optimizer_step')
    for pattern in ['train/*','eval/*','perf/*']:
        run.define_metric(pattern,step_metric='tokens_seen')
    run.summary.update({'baseline/validation_unigram_nll':read(OUT/'dataset.json')['baselines']['fixed_validation_unigram_nll'],'baseline/uniform_ACGT_nll':math.log(4)})
    write(trial/'wandb.json',{'id':run.id,'url':run.url,'protocol_sha256':ph})
    def eval_at(step,panel_name):
        path=trial/f'eval-step{step}-{panel_name}.json'
        if path.exists():
            saved=read(path);assert saved['protocol_sha256']==ph
            return saved['evaluation']
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
            result=evaluate(engine,panels[panel_name])
        write(path,{'step':step,'processed_tokens':step*32768,'panel':panel_name,'protocol_sha256':ph,'evaluation':result})
        metrics={'tokens_seen':step*32768,'optimizer_step':step}
        for key in ['ordinary_nll','genome_macro_nll','perplexity','accuracy','genomes','tokens']:
            metrics['eval/'+panel_name+'/'+key]=result[key]
        for domain,value in result['domain_nll'].items():
            metrics['eval/'+panel_name+'/'+domain+'_nll']=value
        run.log(metrics)
        print('GTDB_EVAL',trial_name,step,panel_name,result['genome_macro_nll'],flush=True)
        return result
    if verify:
        assert resume==end
        expected=read(trial/f'eval-step{end}-validation.json')['evaluation']
        before=helpers.parameter_digest(engine.module);steps=helpers.counters(engine)
        assert steps and min(steps)==max(steps)==end
        def forbid(*args,**kwargs):raise RuntimeError('Verification cannot update weights')
        engine.step=forbid;engine.optimizer.step=forbid
        actual=evaluate(engine,panels['validation'])
        assert len(actual['records'])==len(expected['records']) and actual['tokens']==expected['tokens']
        differences=[]
        for a,b in zip(actual['records'],expected['records']):
            for key in ['id','group','category','tokens']:assert a[key]==b[key]
            differences.append(abs(a['nll_sum']/a['tokens']-b['nll_sum']/b['tokens']))
        maximum=max(differences)
        assert maximum<1e-6,maximum
        assert helpers.parameter_digest(engine.module)==before and helpers.counters(engine)==steps
        write(trial/'verification.json',{'strict_reload':True,'native_optimizer_layout':True,'optimizer_updates':0,'max_window_nll_difference':maximum,'limit':1e-6,'protocol_sha256':ph})
        write(trial/'complete.json',{'complete':True,'steps':end,'processed_tokens':end*32768,'final_validation_nll':actual['genome_macro_nll'],'verification_sha256':sha(trial/'verification.json'),'protocol_sha256':ph})
        run.summary.update({'verified_complete':True,'final_validation_nll':actual['genome_macro_nll'],'strict_reload_max_nll_difference':maximum})
        print('GTDB_VERIFIED',trial_name,end,maximum,flush=True)
    else:
        assert not (trial/'complete.json').exists(),'Completed trials are immutable'
        if resume==0:
            eval_at(0,'validation-quick');eval_at(0,'training-panel')
        data=np.memmap(DATA/'train-20b.bin',dtype=np.uint8,mode='r').reshape((-1,4097))
        def batches():
            for sample in range(resume*8,end*8):
                yield {'text':torch.from_numpy(np.array(data[sample],dtype=np.int64))[None,:]}
        batches_iter=batches();timers=Timers(use_wandb=False,tensorboard_writer=None);profiler=EmptyProfiler()
        with (trial/'training.jsonl').open('a') as history:
            for step in range(resume+1,end+1):
                c.iteration=step;lr=learning_rate(step,peak)
                for pg in engine.optimizer.param_groups:pg['lr']=lr
                start=time.monotonic()
                with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
                    losses,skipped=train_step(c,timers,batches_iter,engine,optimizer,scheduler,None,profiler)
                seconds=time.monotonic()-start
                assert skipped==0 and torch.isfinite(losses['lm_loss'])
                assert all(abs(pg['lr']-lr)<1e-12 for pg in engine.optimizer.param_groups)
                grad=engine.get_global_grad_norm()
                grad=float(grad) if grad is not None else None
                assert grad is not None and math.isfinite(grad)
                event={'optimizer_step':step,'tokens_seen':step*32768,'train/nll':float(losses['lm_loss']),'train/learning_rate':lr,'train/weight_decay':c.weight_decay,'train/gradient_norm':grad,
                       'perf/tokens_per_second':32768/seconds,'perf/update_seconds':seconds,'perf/gpu_memory_allocated_bytes':torch.cuda.memory_allocated(),'perf/gpu_peak_memory_bytes':torch.cuda.max_memory_allocated()}
                history.write(json.dumps(event,allow_nan=False)+'\n');history.flush();run.log(event)
                if step in [1,2,5,10] or step%25==0 or step==end:
                    ss=helpers.counters(engine);assert ss and min(ss)==max(ss)==step
                    print('GTDB_TRAIN',trial_name,step,'lr',lr,'nll',event['train/nll'],flush=True)
                if step in QUICK or step==end:
                    eval_at(step,'validation-quick');eval_at(step,'training-panel')
                if step in FULL or step==end:
                    eval_at(step,'validation')
                if step in QUICK or step==end:
                    with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):save_ds_checkpoint(step,engine,c)
                    files=list((folder/f'global_step{step}').glob('*.pt'));assert len(files)>=2
                    write(trial/f'step{step}-checkpoint.json',{'step':step,'protocol_sha256':ph,'files_sha256':{str(f.relative_to(ROOT)):sha(f) for f in files}})
        run.summary.update({'training_finished':end==STEPS,'screening_finished':end==76293,'final_optimizer_step':end,'final_tokens_seen':end*32768})
    run.finish();torch.distributed.destroy_process_group()

if __name__=='__main__':main()
