# Limited learning-rate and additional-training experiment

Registered November 4, 2026. This is a continuation diagnostic for 5M and 100M, not a retraining of the full five-model family or a compute-optimal scaling-law fit.

## Question and fixed design

Does additional exposure to the existing corpus improve held-out next-base prediction after the original 99,975,168 processed tokens, and does the answer depend on the continuation learning rate?

Four branches start from the original step-3,051 checkpoints, restoring model parameters, optimizer master weights, Adam moments and RNG state:

| Model | Branch | Continuation learning rate |
|---|---|---|
| 5M | low | constant 0.00006, the original final rate |
| 5M | high | ramp from 0.00006 to 0.0003 over 100 updates, then hold |
| 100M | low | constant 0.00006 |
| 100M | high | same ramp to 0.0003 |

The original scheduler is restored as part of loading, then explicitly detached. This new registered schedule is not presented as the old cosine schedule continuing unchanged. Each branch runs 1,000 additional updates with the original context length 4,096, microbatch 1, accumulation 8, effective batch 8, Adam betas/weight decay/clipping and lowercase-weighted training objective. Thus each gets exactly 32,768,000 additional processed tokens, reaching 132,743,168 total. Checkpoints and evaluations occur after 0, 250, 500 and 1,000 additional updates.

All branches consume the identical precomputed stream, generated with seed 6,231 by shuffling original training records, concatenating their ASCII characters with EOD0, and taking overlapping 4,097-token samples with stride 4,096. This is additional exposure to existing DNA, not additional unique DNA or an exact continuation of the old sampler order. The stream, sampling order, inputs, scripts and configurations are bound by reports/loss-budget-v1/protocol.json before optimization starts.

## Evaluation and interpretation

The primary metric is ordinary full-vocabulary next-character NLL, token-weighted across all 319 prepared validation records (195 source groups). Targets are actual within-record next characters; padding and synthetic EOD targets are excluded. Evaluation preserves BF16 model computation while substituting float64 FFT convolutions as a process-local numerical reference. Training keeps the original native BF16/FFT32 computation. The original test split is not used or read for selection.

A fixed 64-record training panel is also evaluated, with all categories represented and unique source groups within that panel. It is a training diagnostic, not an independent held-out benchmark. Training and validation source-group overlap was verified to be zero. Category details and per-record/source evidence are retained.

Every branch is compared to its own frozen step-zero evaluation. All four rates and budgets are reported. Paired, category-stratified whole-source-group bootstrap intervals use 2,000 draws and seed 6,242. Intervals are exploratory and unadjusted across rates, model sizes and checkpoints. A final ordinary NLL reduction of at least 0.001 nats is a predeclared practical diagnostic flag, not a universal statistical threshold.

A positive result demonstrates local benefit from more exposure under a tested continuation setting. A null or negative result does not prove convergence, that extra unique data would not help, or that the tested rates are globally optimal. One seed and approximately 33% additional exposure cannot establish a scaling law.

## Execution and evidence

Runs use physical GPU7 sequentially under research/distance locks. Original model checkpoints, datasets, CNN artifacts and previous reports remain intact. Branch checkpoints and optimizer state are written under checkpoints/loss-budget-v1; logs and reports use corresponding loss-budget-v1 directories. Resume requires verified checkpoint receipts and unchanged registered inputs. Routine engineering corrections retain original protocols and failure evidence.

## Checkpoint replay verification correction

November 12, 2026: all four completed branches passed strict checkpoint replay on Vivace GPU 7 using the original optimizer-managed parameter layout. Two full passes of all 319 validation records per branch exactly reproduced the recorded losses, with no optimizer updates and no tolerance changes. The previous bare-model mismatch was a BF16 parameter-storage-layout effect. Original inputs and all 12 checkpoint receipts passed integrity checks. See [CHECKPOINT_REPLAY.md](CHECKPOINT_REPLAY.md), `reports/checkpoint-audit-v1/verification-final.json`, and `reports/loss-budget-v1/verification-correction.json`. Use `scripts/checkpoint_audit/queue.sh` for corrected verification; the old bare verifier is preserved as failed evidence.
