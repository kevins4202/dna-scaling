from common import *
guard();ph=sha(OUT/'protocol.json');audit=read(OUT/'overlap-audit.json')
assert audit['known_source_group_overlap']==0 and audit['qualifying_final_alignment_hits']==0
with (DATA/'stream-5m.bin').open('rb') as a,(DATA/'stream-100m.bin').open('rb') as b:
 while True:
  part=a.read(1048576)
  if not part:break
  assert part==b.read(len(part)),'Shared stream prefix differs'
for size in STEPS:
 name=size+'-lr1e-4';out=ROOT/'reports/lr-sweep-smoke-v1'
 r=read(out/f'{name}-verification.json');assert r['complete'] and r['protocol_sha256']==ph
 assert r['optimizer_step']==2 and r['verification_optimizer_updates']==0
 assert r['validation_records']==3 and r['max_record_mean_nll_difference']<1e-6
 p=read(out/f'{name}-progress.json');assert [r['step'] for r in p['training']]==[1,2]
 for row in p['training']:assert abs(row['lr']-learning_rate(row['step'],STEPS[size],RATES['lr1e-4']))<1e-12
write(OUT/'readiness.json',{'ready':True,'data_overlap_gates_passed':True,'shared_stream_prefix_identical':True,'both_sizes_two_training_updates_and_strict_reload_passed':True,'protocol_sha256':ph})
print('PRODUCTION_TRAINING_READY',flush=True)
