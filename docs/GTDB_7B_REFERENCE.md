# Released 7B evaluation on fixed GTDB validation

This evaluates the frozen `evo2_7b_base` checkpoint on the exact full validation panel used by the new GTDB 5M and 100M experiments. It does not train the released model, generate DNA, score the test split, or use the CNN.

The panel contains 512 genomes, eight windows per genome, and 4,096 bases per window. Each forward pass uses batch 1 and a 4,096-position input. Exactly 4,095 within-window next-base targets are scored; the appended padding target is excluded. There is no BOS, cache, lowercase weighting, or ACGT-only renormalization. The loss is FP32 full-512-vocabulary cross-entropy, summed in FP64. The primary result is the mean window loss within each genome, followed by the mean across genomes. The fixed panel has equal window counts and lengths, so the token-weighted aggregate agrees with the genome macro average up to floating-point summation differences.

Runtime follows the official non-FP8 BF16 parameter policy. Long convolutions use float64/complex128 reference FFTs. The 128-tap medium filter uses a process-local direct causal FP64 grouped convolution, the exact same trained filter and D skip, with the result cast to the native incoming dtype at the operator boundary. TF32 is disabled. This numerical correction is explicit; it does not change the primary loss definition or weights. Checkpoint loading verifies all required values, including the official attention Q/K/V row permutation; only unused FP8 metadata and an exactly redundant tied output embedding are permitted extra keys. No checkpoint weights or vendor sources are modified; the medium-filter operator is replaced in this evaluator process only.

Every window is saved atomically with the input protocol hash. Completion additionally requires finite logits, CE agreement with independent FP64 logsumexp within 2e-6, three exact-repeat/suffix-causality probes, checkpoint hash integrity, and a separate process reloading and replaying three windows with less than 1e-6 mean NLL difference. A separate completion step reconstructs the aggregate from the saved window records.

Commands on Allegro:

```bash
bash scripts/gtdb_7b/queue.sh
```

The worker holds research, distance-study, study, and physical-GPU-0/1/2/7 locks. It assigns original window indices modulo four to independent workers; every forward remains batch 1. Three common probe windows verify agreement across all four GPUs within the same 1e-6 per-window mean-NLL limit. It uses the existing isolated `.venv-evo2`, existing verified checkpoint, and pinned Evo2/Vortex sources. Artifacts are in `reports/gtdb-7b-reference-v1`; logs are in `logs/gtdb-7b-reference-v1`. The protocol binds the evaluator source and exact validation-panel hashes to the existing 100M dataset manifest.

The initial single-GPU execution was preserved under `single-gpu-execution-archive` before registering four independent shards to shorten the wall time. Its records are retained as evidence; the four-shard run re-scores the complete unchanged panel.

A pre-evaluation attempt failed because the value checker had not accounted for the official attention row permutation. No windows were scored. Its protocol, source, and failure log are preserved under `pre-evaluation-loader-check-failure`; the corrected check verifies the precise official transformation, with no relaxed tolerance.

This is an external pretrained reference. Its pretraining history and token budget differ, and its pretraining may include these GTDB genomes. The same evaluation calculation does not establish a controlled comparison of parameter count or guarantee heldout data for 7B. The 100M models are still training, and their intermediate checkpoints also use a different cosine schedule from the completed 5M trials.

The first complete FFT-medium pass failed the unchanged suffix-causality check (maximum prefix probability L1 0.0390 versus limit 1e-6). Its protocol, source, all 4,096 window records, and failure logs are preserved under `rejected-fft-causality` and the study logs. These scores are not accepted benchmark results. Layer hooks localized the first discrepancy to a medium convolution. Disabling TF32/cuDNN or rounding inverse-FFT output to FP32 did not fix it. The equivalent direct FP64 medium filter produced exactly zero prefix probability difference on all three prespecified probes. An independent explicit lag-sum test verifies kernel orientation, D skip, output dtype, and exact prefix invariance. The corrected protocol requires preflight probes before any window scoring, then re-scores the entire fixed panel and retains the original completion/reload limits.

## Verified results: fixed GTDB validation comparison (November 15, 2026)

All rows use the same 4,096 windows from 512 genomes and the same ordinary full-512-vocabulary next-base cross-entropy calculation. Lower loss is better.

| Model | Training exposure at checkpoint | Validation NLL (nats) | Next-base accuracy |
|---|---:|---:|---:|
| 5M (best completed GTDB trial) | 0.100B | 1.2545 | 40.98% |
| 100M (6e-4; training continues) | 1.000B | 1.2195 | 43.34% |
| Released Evo 2 7B base | External pretraining | 0.8434 | 63.17% |

The 100M value is an intermediate 1B-token checkpoint, not its final 2B-token result. The released model has a different pretraining history/budget, and these GTDB genomes may occur in its pretraining. This is a matched evaluation, not controlled parameter-only scaling. The 7B evaluator required a recorded direct FP64 medium-convolution reference to pass causal checks; weights, windows, loss, and acceptance thresholds are unchanged. Cross-GPU agreement, exact repeatability, causality probes, and independent checkpoint reload passed. See [evaluation details](GTDB_7B_REFERENCE.md).
