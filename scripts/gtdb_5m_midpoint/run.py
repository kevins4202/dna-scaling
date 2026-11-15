"""Native-layout inference only at the existing 49.152M-token checkpoints."""
import contextlib,hashlib,importlib.util,json,os,pathlib,collections,math
import torch
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import setup_model_and_optimizer
from savanna.checkpointing import load_checkpoint
ROOT=pathlib.Path(__file__).resolve().parents[2];OUT=ROOT/'reports/gtdb-5m-midpoint-v1'
spec=importlib.util.spec_from_file_location('unchanged_small_loss_reference',ROOT/'scripts/loss_budget/common.py');frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
sha=frozen.sha;write=frozen.write

def read(p):return json.loads(pathlib.Path(p).read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def guard():
 p=read(OUT/'protocol.json')
 for n,h in p['inputs_sha256'].items():assert sha(ROOT/n)==h,n
 return p

def digest(items):
 h=hashlib.sha256()
 for n,t in items:
  h.update(str(n).encode());h.update(str(t.dtype).encode());h.update(str(list(t.shape)).encode());h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
 return h.hexdigest()
def counters(engine):
 s=engine.optimizer.state_dict();assert all(t.dtype==torch.float32 for t in s['single_partition_of_fp32_groups'])
 return [float(v['step']) for v in s['base_optimizer_state']['state'].values() if 'step' in v]
def evaluate(engine,panel):
 result=frozen.evaluate(engine,panel);by={r['id']:r for r in panel};groups=collections.defaultdict(list);domains=collections.defaultdict(list)
 for r in result['records']:
  loss=r['nll_sum']/r['tokens'];groups[r['group']].append(loss);domains[by[r['id']]['kingdom']].append(loss)
 result.update(genome_macro_nll=sum(sum(a)/len(a) for a in groups.values())/len(groups),genomes=len(groups),domain_nll={k:sum(a)/len(a) for k,a in domains.items()})
 result['perplexity']=math.exp(result['genome_macro_nll']);return result

p=guard();ph=sha(OUT/'protocol.json');c=GlobalConfig.consume_global_config();c.configure_distributed_args();c.build_tokenizer();c.iteration=0
name=pathlib.Path(c.save).name;trial=next(t for t in p['trials'] if t['name']==name);out=OUT/name;out.mkdir(parents=True,exist_ok=True)
assert os.environ['CUDA_VISIBLE_DEVICES']==str(trial['gpu']) and c.load is None
initialize_megatron(global_config=c);torch.set_num_threads(4)
with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):engine,optimizer,scheduler=setup_model_and_optimizer(global_config=c,use_cache=False,iteration=0)
engine.lr_scheduler=None
c.load=str(ROOT/trial['checkpoint_dir']);c.iteration=1500
with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):loaded=load_checkpoint(c,engine,optimizer,None,iteration=1500)
assert loaded==1500 and sum(x.numel() for x in engine.module.parameters())==5413780
state=torch.load(ROOT/trial['checkpoint_dir']/'global_step1500/mp_rank_00_model_states.pt',map_location='cpu',weights_only=False)['module'];actual=engine.module.state_dict();assert actual.keys()==state.keys()
for n,t in actual.items():
 if torch.is_tensor(t):assert torch.equal(t.cpu(),state[n].to(t.dtype)),n
before=digest(engine.module.state_dict().items());steps=counters(engine);assert steps and min(steps)==max(steps)==1500
masters=digest(enumerate(engine.optimizer.state_dict()['single_partition_of_fp32_groups']))
def forbid(*args,**kwargs):raise RuntimeError('Optimizer updates forbidden in checkpoint evaluation')
engine.step=forbid;engine.optimizer.step=forbid;engine.module.requires_grad_(False)
panel=rows(ROOT/'data/gtdb-study-v1/validation.jsonl');verify=os.environ.get('GTDB_MIDPOINT_VERIFY')=='1'
with torch.no_grad(),open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
 if verify:
  previous=read(out/'result.json');assert previous['protocol_sha256']==ph
  indices=[0,len(panel)//2,len(panel)-1];replay=evaluate(engine,[panel[i] for i in indices]);differences=[]
  for i,a in zip(indices,replay['records']):
   b=previous['evaluation']['records'][i];assert a['id']==b['id'] and a['tokens']==b['tokens'];differences.append(abs(a['nll_sum']-b['nll_sum'])/a['tokens'])
  assert max(differences)<1e-6,differences
 else:
  quick=rows(ROOT/'data/gtdb-study-v1/validation-quick.jsonl');indices=[0,len(quick)//2,len(quick)-1];old=read(ROOT/trial['quick_reference'])['evaluation']['records'];assert len(old)==len(quick)
  replay=evaluate(engine,[quick[i] for i in indices]);differences=[]
  for i,a in zip(indices,replay['records']):
   b=old[i];assert a['id']==b['id'] and a['tokens']==b['tokens'];differences.append(abs(a['nll_sum']-b['nll_sum'])/a['tokens'])
  assert max(differences)<1e-6,differences
  write(out/'preflight.json',{'saved_quick_replay_max_mean_nll_difference':max(differences),'protocol_sha256':ph,'optimizer_step':1500})
  result=evaluate(engine,panel)
assert before==digest(engine.module.state_dict().items()) and counters(engine)==steps
assert masters==digest(enumerate(engine.optimizer.state_dict()['single_partition_of_fp32_groups']))
guard()
if verify:
 write(out/'verification.json',{'strict_native_reload':True,'optimizer_updates':0,'unchanged_optimizer_step':1500,'parameters_buffers_and_fp32_masters_unchanged':True,'replay_mean_nll_differences':differences,'max_mean_nll_difference':max(differences),'limit':1e-6,'protocol_sha256':ph,'result_sha256':sha(out/'result.json')})
 write(out/'complete.json',{'complete':True,'trial':name,'step':1500,'processed_tokens':49152000,'validation_nll':previous['evaluation']['genome_macro_nll'],'protocol_sha256':ph,'verification_sha256':sha(out/'verification.json')})
 print('VERIFIED',name,max(differences),flush=True)
else:
 assert len(result['records'])==4096 and result['genomes']==512 and result['tokens']==16773120
 write(out/'result.json',{'trial':name,'original_study':trial['study'],'step':1500,'processed_tokens':49152000,'evaluation':result,'preflight_max_mean_nll_difference':max(differences),'native_optimizer_layout':True,'optimizer_updates':0,'parameter_buffer_sha256':before,'protocol_sha256':ph})
 print('EVALUATED',name,result['genome_macro_nll'],flush=True)
torch.distributed.destroy_process_group()
