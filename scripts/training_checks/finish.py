import hashlib,json,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/home/ksong37/cis6200');OUT=ROOT/'reports/training-checks-v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(n):return json.loads((OUT/n).read_text())
for protocol in ['protocol.json','loss-precision-protocol.json']:
 for n,h in read(protocol)['inputs_sha256'].items():assert sha(ROOT/n)==h,n
r={s:read(f'tiny-{s}.json') for s in ['5m','100m']}
p={s:read(f'precision-{s}.json') for s in r}
v={s:read(f'precision-loss-tiny-{s}.json') for s in r}
a={s:read(f'precision-loss-original-{s}.json') for s in r}
for s in r:
 assert r[s]['steps']==400 and r[s]['protocol_sha256']==sha(OUT/'protocol.json')
 assert r[s]['final_checkpoint_sha256']==sha(ROOT/f'checkpoints/training-checks-v1/{s}/final.pt')
 assert r[s]['original_checkpoint_sha256_after']==read('protocol.json')['inputs_sha256'][f'checkpoints/{s}/global_step3051/mp_rank_00_model_states.pt']
 assert v[s]['checkpoint_sha256']==r[s]['final_checkpoint_sha256']
 assert a[s]['checkpoint_sha256']==r[s]['original_checkpoint_sha256_after']
 for mode in ['bf16_fft32','bf16_fft64']:
  assert len(v[s]['results'][mode]['per_record'])==4
  assert len(a[s]['results'][mode]['per_record'])==31
figure,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for s,color in [('5m','#2563eb'),('100m','#dc2626')]:
 steps=[x['step'] for x in r[s]['history']]
 for split,style in [('fit','-'),('unseen_diagnostic','--')]:
  axes[0].plot(steps,[x['evaluation'][split]['ordinary_nll'] for x in r[s]['history']],style,color=color,label=f'{s} {split.replace("_diagnostic", "")}')
  axes[1].plot(steps,[100*x['evaluation'][split]['accuracy'] for x in r[s]['history']],style,color=color)
axes[0].axhline(.3,color='gray',linewidth=1,label='registered fitting target')
axes[0].set(xlabel='Optimizer updates',ylabel='Ordinary next-token NLL (nats)',title='Tiny fitting test: loss',yscale='log');axes[0].legend(fontsize=8)
axes[1].set(xlabel='Optimizer updates',ylabel='Next-token accuracy (%)',title='Tiny fitting test: accuracy',ylim=(0,102))
figure.savefig(OUT/'tiny-fitting.png',dpi=180);plt.close(figure)
lines=['# Training sanity checks and precision diagnosis','','Fresh runs completed for 5M and 100M, with 400 optimizer updates each on physical GPU7. Original checkpoints and datasets remain unchanged. This tests fitting ability, not genome-wide generalization or compute-optimal scaling.','','## Tiny-set fitting results','','Both models use the original Savanna/DeepSpeed model/optimizer setup, train_step, forward_step, backward_step and optimizer update. Two fixed 4096-character windows (one eukaryotic, one metagenomic) from the original training pool are repeated. Input length remains 4096 with EOD0 as the final target. The diagnostic changes accumulation from eight to two sequences and compresses the original cosine schedule to 400 steps; Adam peak/minimum LR 0.0006/0.00006, weight decay 0.1, BF16, case weighting, clipping and architecture are retained. Initialization is fresh with seed 6200. No original validation or test data is used for fitting or recipe selection. The two separate comparison records may share source groups with fit records and are not an independent biological benchmark.','','| Model | Initial ordinary fitting NLL | Final ordinary fitting NLL | Final fitting accuracy | Final separate-record NLL |','|---|---:|---:|---:|---:|']
for s in r:
 h=r[s]['history'];i=h[0]['evaluation']['fit'];f=h[-1]['evaluation']['fit'];u=h[-1]['evaluation']['unseen_diagnostic'];lines.append(f"| {s} | {i['ordinary_nll']:.6f} | {f['ordinary_nll']:.6f} | {100*f['accuracy']:.3f}% | {u['ordinary_nll']:.6f} |")
lines+=['','Predeclared sanity target: ordinary fitting NLL below 0.3 after 400 updates. Final weights are saved separately, strictly reloaded, and reevaluated with both native FFT32 and float64 FFT convolutions:','','| Model | Reloaded fitting NLL, native BF16/FFT32 | Reloaded fitting NLL, BF16/FFT64 |','|---|---:|---:|']
for s in r:
 means={m:statistics.mean(x['ordinary_nll'] for x in v[s]['results'][m]['per_record'] if x['split']=='fit') for m in ['bf16_fft32','bf16_fft64']}
 lines.append(f"| {s} | {means['bf16_fft32']:.6f} | {means['bf16_fft64']:.6f} |")
lines+=['','A fitting pass demonstrates that the pipeline can learn and memorize these records. Worsening performance on the separate records is expected overfitting here. Passing does not prove that the original 100M-token budget, optimizer settings, or data are sufficient.','','## BF16 future-suffix sensitivity','','Changing only inputs after position 2048 while preserving the first 2048 inputs gives:','','| Model | BF16/FFT32 prefix probability L1 mean | BF16/FFT64 | FP32/SDPA/FFT32 | FP32/SDPA/FFT64 |','|---|---:|---:|---:|---:|']
for s in r:
 vals=[x['prefix_probability_l1_mean'] for x in p[s]['results']];lines.append('| '+s+' | '+' | '.join(f'{x:.9g}' for x in vals)+' |')
lines+=['','The only change between the first two columns is a process-local higher-precision FFT convolution. It removes the measured future-suffix effect on this probe. Layer traces place the first difference in the first long-Hyena convolution. FP32 also reduces the effect substantially. These controls support FFT numerical error amplified by BF16 rounding, rather than an intentionally bidirectional model. This is one probe sequence per size, not a universal numerical guarantee. No upstream kernels or saved experiment checkpoints were modified.','','## Does correcting convolution precision change the old model comparison?','','The previous audit fixed 31-record validation diagnostic was evaluated in both precision modes with the original completed checkpoints:','','| Model | Ordinary panel NLL BF16/FFT32 | Ordinary panel NLL BF16/FFT64 |','|---|---:|---:|']
for s in r:
 lines.append(f"| {s} | {a[s]['results']['bf16_fft32']['mean_ordinary_nll']:.6f} | {a[s]['results']['bf16_fft64']['mean_ordinary_nll']:.6f} |")
lines+=['','This is an equal-record diagnostic panel, not the original corpus-weighted test set. Precision controls quantify evaluation sensitivity; they do not establish how training trajectories would change with different precision.','','## What the original fixed-token experiment can establish','','All five original models received 99,975,168 tokens and 3,051 updates. This fixes exposure, not compute and not convergence. It can compare sizes at one token budget, but it cannot establish each size was adequately trained or reproduce an IsoFLOP/compute-optimal scaling law. Approximate tokens per parameter range from 18.47 for 5M to 1.03 for 100M; these ratios flag a potentially uneven budget but are not a universal DNA training prescription.','','The final batches were noisy, and the cosine learning rate had fallen tenfold. Smoothed training losses still declined modestly near the end; the available evidence does not demonstrate a true plateau. Shared hyperparameters are controlled, but not necessarily appropriate for every size. The next scaling study must measure matched training/validation curves across both model size and token budget, using validation-only recipe selection and a numerical precision policy. No large new sweep is part of these checks.','','## Evidence and engineering corrections','','protocol.json and its preserved predecessors bind training settings, sources, data and original checkpoints. The loss-precision supplement has a separate protocol. Early preparation/configuration/adapter failures occurred before optimization; logs and explicit correction receipts are retained. Final parameter hashes, diagnostic histories, per-layer numerical traces and per-record losses are in the neighboring JSON files.','']
(OUT/'RESULTS.md').write_text('\n'.join(lines))
(OUT/'verification-final.json').write_text(json.dumps({'all_registered_inputs_unchanged':True,'original_checkpoints_unchanged':True,'tiny_checkpoints_hash_verified':True,'strict_reload_and_precision_evaluation':True,'fitting_targets':{s:r[s]['sanity_target_met'] for s in r},'artifact_sha256':{p.name:sha(p) for p in OUT.glob('*.json') if p.name!='verification-final.json'}},indent=2)+'\n')
print('VERIFIED_TRAINING_CHECKS', {s:r[s]['sanity_target_met'] for s in r})
