import hashlib,json,pathlib,torch,datetime
root=pathlib.Path(__file__).resolve().parents[2];out=root/'reports/gtdb-initialization-audit-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=torch.load(out/'lr6e-4-gpu0.pt',map_location='cpu',weights_only=False)
b=torch.load(root/'checkpoints/gtdb-100m-v1/100m-lr6e-4/global_step610/mp_rank_00_model_states.pt',map_location='cpu',weights_only=False)['module']
name='sequential.3.mixer.mixer.filter.decay';x=a['state'][name];y=b[name]
unchanged_buffers=[n for n in a['buffer_names'] if not torch.equal(a['state'][n].contiguous().view(torch.uint8),b[n].contiguous().view(torch.uint8))]
assert unchanged_buffers==[name]
a['state'][name]=y
h=hashlib.sha256()
for n,t in a['state'].items():h.update(n.encode());h.update(str(t.dtype).encode());h.update(str(list(t.shape)).encode());h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
reference=json.loads((root/'reports/gtdb-100m-v1/100m-lr6e-4/initial.json').read_text())
assert h.hexdigest()==reference['parameter_buffer_sha256']
failed=root/'reports/gtdb-100m-v1/100m-lr3e-4/initial.json';archived=out/'failed-lr3e-4-initial.json'
assert not (root/'reports/gtdb-100m-v1/100m-lr3e-4/training.jsonl').exists()
if not archived.exists():
 assert json.loads(failed.read_text())['parameter_buffer_sha256']=='ccef29bfadd38490487f9e916795f22b68193b7a3d26045d0c773bf99bca118d'
 failed.rename(archived)
files=[root/'scripts/gtdb_init_fix/run.py',root/'scripts/gtdb_init_fix/worker.sh',root/'scripts/init_audit/capture.py',out/'reference-decay.pt',archived,root/'reports/gtdb-100m-v1/100m-lr6e-4/step610-checkpoint.json']
files+=list(out.glob('lr*.json'))
correction={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'original_protocol_sha256':reference['protocol_sha256'],'reference_initial_parameter_buffer_sha256':h.hexdigest(),'reference_buffer_file':str((out/'reference-decay.pt').relative_to(root)),'diagnosis':{'trainable_weights':'All match the original reference exactly: replacing only one buffer recovers the complete original initialization hash.','different_buffer':name,'dtype':str(x.dtype),'shape':list(x.shape),'different_entries':int((x!=y).sum()),'maximum_absolute_difference':float((x-y).abs().max()),'fresh_native_repeats':'Identical for both rates and physical GPUs 0 and 7','cpu_thread_probe':'1,2,4,8 threads reproduce the current buffer exactly; do not reproduce the original buffer','trigger':'Original one-time buffer-construction discrepancy not reproduced; underlying trigger remains undetermined.','optimizer_master_weights_changed':False,'rng_states_changed':False},'repair':'Restore this fixed non-parameter buffer from the immutable step610 checkpoint before strict full-state initialization validation. Keep original trainer/config/data/schedules and running trial unchanged.','failed_attempt':'Zero optimizer updates; original initial receipt archived, original logs retained.','resource_assignment':{'100m-lr3e-4':'presto GPU7','100m-lr1e-3':'presto GPU4','100m-lr6e-4':'existing presto GPU0, untouched'},'files_sha256':{str(p.relative_to(root)):sha(p) for p in files}}
p=out/'correction.json';assert not p.exists();p.write_text(json.dumps(correction,indent=2)+'\n');print(json.dumps(correction['diagnosis'],indent=2))
