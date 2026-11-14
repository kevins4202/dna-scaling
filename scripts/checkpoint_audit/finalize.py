"""Independently gate and summarize the no-training checkpoint replay correction."""
import datetime, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/checkpoint-audit-v1';OLD=ROOT/'reports/loss-budget-v1'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
p=read(OUT/'protocol.json');ph=sha(OUT/'protocol.json');th=sha(OLD/'protocol.json')
for n,h in p['inputs_sha256'].items():assert sha(ROOT/n)==h,n
integrity=read(OUT/'original-integrity.json')
assert integrity['training_protocol_sha256']==th
assert integrity['all_original_registered_inputs_unchanged'] and integrity['all_12_completed_checkpoint_receipts_verified']
d=read(OUT/'5m-low-diagnosis.json');v=d['variants']
assert all(x==0 for x in v['engine']['expected_mean_nll_differences'])
assert v['engine_module']['expected_mean_nll_differences']==v['engine']['expected_mean_nll_differences']
assert v['engine_cloned_parameters']['expected_mean_nll_differences']==v['bare_assign']['expected_mean_nll_differences']
assert any(x!=0 for x in v['bare_assign']['expected_mean_nll_differences'])
assert all(x['equal_saved'] for x in d['parameter_comparison'].values())
assert all(x['equal_saved'] and x['bare_equal_engine'] for x in d['buffer_comparison'].values())
branches={};receipts={}
for name in ['5m-low','100m-low','5m-high','100m-high']:
 f=OUT/f'{name}-verification.json';r=read(f)
 assert r['audit_protocol_sha256']==ph and r['training_protocol_sha256']==th
 assert r['strict_reload'] and r['parameter_and_buffer_values_and_dtypes_match_saved_state']
 assert r['optimizer_updates']==0 and r['optimizer_steps_forbidden'] and r['exact_repeat']
 assert r['native_optimizer_step_min']==r['native_optimizer_step_max']==4051
 assert r['fp32_master_weights_verified'] and r['validation_records']==319
 assert r['full_validation_replay_max_record_mean_nll_difference']<1e-6
 for n,h in r['checkpoint_files_sha256'].items():assert sha(ROOT/n)==h,n
 original=read(OLD/f'{name}.json');base=original['history'][0]['evaluation']['validation']['ordinary_nll']
 branches[name]={'validation_nll':r['validation_nll'],'baseline_nll':base,'delta_nll':r['validation_nll']-base,'max_record_mean_nll_difference':r['full_validation_replay_max_record_mean_nll_difference'],'exact_repeat':True,'verification_sha256':sha(f)}
 compatibility=dict(r,model_checkpoint_sha256=r['checkpoint_files_sha256'][f'checkpoints/loss-budget-v1/{name}/global_step4051/mp_rank_00_model_states.pt'],optimizer_checkpoint_sha256=r['checkpoint_files_sha256'][f'checkpoints/loss-budget-v1/{name}/global_step4051/bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt'],protocol_sha256=th,correction='See reports/checkpoint-audit-v1/protocol.json; original bare-model verifier is superseded by scripts/checkpoint_audit/replay.py')
 write(OLD/f'{name}-verification.json',compatibility)
 receipts[f.name]=sha(f)
result={'complete':True,'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'root_cause':'BF16 forward results depend on parameter storage layout. Original DeepSpeed optimizer-managed flat storage reproduces recorded losses; independently allocated clones reproduce the bare-model mismatch with identical parameter and buffer values. The exact low-level kernel was not profiled.','fix':'Restore original optimizer-managed parameter layout for checkpoint replay, skip absent scheduler state, forbid optimizer steps. Original FFT64 reference evaluator and 1e-6 numerical limit unchanged.','new_training_updates':0,'validation_records_per_branch':319,'full_passes_per_branch':2,'branches':branches,'audit_protocol_sha256':ph,'training_protocol_sha256':th,'original_integrity_receipt_sha256':sha(OUT/'original-integrity.json'),'diagnosis_sha256':sha(OUT/'5m-low-diagnosis.json'),'verification_receipts_sha256':receipts,'finalizer_source_sha256':sha(Path(__file__))}
write(OUT/'verification-final.json',result)
write(OLD/'verification-correction.json',{'original_failed_verifier_source_sha256':p['inputs_sha256']['scripts/loss_budget/verify.py'],'replacement':'scripts/checkpoint_audit/replay.py','audit_protocol_sha256':ph,'audit_final_sha256':sha(OUT/'verification-final.json'),'training_protocol_unchanged':True,'original_failed_verification_log_retained_on_allegro':True,'optimizer_updates':0})
lines=['# Checkpoint replay correction','', 'All four final checkpoints passed two complete evaluations of the original 319 validation records. No training updates occurred. The original per-record mean NLL difference limit remains 1e-6.','', 'The bare-model verifier changed parameter storage layout. A controlled 5M probe reproduced original recorded losses exactly with the DeepSpeed training layout. Cloning the same parameters into separate allocations reproduced the bare-model mismatch. Every parameter and buffer value was identical. This isolates a BF16 layout-sensitive numerical effect; the exact low-level kernel has not been profiled.','', 'The replacement restores the optimizer-managed training layout, skips the deliberately absent learning-rate scheduler state, and forbids optimizer steps. It uses the unchanged FFT64 reference evaluator. Original weights, reports, training protocol, checkpoint receipts and failed verification evidence are preserved.','', '| Branch | Recorded/replayed validation NLL | Final minus baseline | Largest record replay difference |','|---|---:|---:|---:|']
for name,r in branches.items():lines.append(f"| {name} | {r['validation_nll']:.9f} | {r['delta_nll']:+.9f} | {r['max_record_mean_nll_difference']:.9g} |")
lines += ['', 'The verification correction does not change the recorded scientific results or establish that the models were optimally trained. Tiny model-quality differences still require uncertainty analysis. This numerical issue is distinct from the earlier FFT/BF16 future-suffix sensitivity investigation.','', 'Use scripts/checkpoint_audit/queue.sh on Vivace for the corrected replay; scripts/loss_budget/verify.py is retained as the original failed verifier. Full evidence is in protocol.json, 5m-low-diagnosis.json, original-integrity.json, branch verification records and verification-final.json.','']
(OUT/'RESULTS.md').write_text('\n'.join(lines))
print('AUDIT_COMPLETE',json.dumps(branches),flush=True)
