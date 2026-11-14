# Training metrics on Weights & Biases

Private project: [https://forge.coreweave.com/wandb/ksong_/dna-scaling](https://forge.coreweave.com/wandb/ksong_/dna-scaling). Historical import completed November13,2026. No training or data preparation was restarted.

All231 imported training runs were independently read back from W&B: 5,854 history rows and 36,300 scalar values matched the saved evidence. Integer values were compared exactly; floating-point values used relative1e-8/absolute1e-9. Source hashes and per-run URLs are in `reports/wandb-sync/verification-final.json`.

| W&B group | Runs | Contents |
|---|---:|---|
| original-language-models |5| Original5M,10M,25M,50M,100M training |
| fresh-5m-lr-grid |3| Fresh5M peak-LR1e-4,3e-4,6e-4 sweep |
| continuation-budget |4|5M/100M low/high-LR continuation experiments |
| tiny-fitting-diagnostics |2| Two-sequence fitting sanity tests |
| adapted-cnn |2| EarlierCNN-v1 and final adaptedCNN training |
| cnn-pilot-controls |5| Early pilot seeds and natural-null/shuffled controls |
| original-cnn-reproduction |210| Original benchmark CNN folds |

## Metrics and interpretation

Language-model plots use processed tokens as the default horizontal axis, with optimizer steps also logged. CNN plots use epochs. Histories contain training loss, learning rate, validation loss/NLL and accuracy, per-category evaluations, calibrationAUROC and throughput where those values were recorded. Test scores are historical summaries, not newly computed test evaluations.

`train/weighted_batch_loss` is the original lowercase-weighted optimization objective. `eval/validation/ordinary_nll` is unweighted full-vocabulary next-character NLL with padding/EOD excluded. These are different quantities. The original upstream validation/test losses appear under `legacy_eval` because their weighting and evaluation procedure differ from the later full319-record/referenceFFT64 evaluation. `exp_weighted_loss` is retained as a legacy field and must not be interpreted as standard perplexity.

Tiny fitting runs are memorization diagnostics. Their unseen diagnostic records came from the original training pool, not an independent population-validation benchmark. Early CNN controls and original benchmark folds are separately grouped because they answer different questions.

These are retrospective imports. W&B run creation times reflect upload time; graph axes reflect the recorded optimizer steps, processed tokens or epochs. Historical gradients/GPU telemetry that were not saved cannot be reconstructed. Importer system telemetry is disabled. Raw DNA, model weights and raw debug logs were not uploaded; scalar histories, configurations and evidence hashes were uploaded.

## Reuse

`scripts/wandb_sync/extract.py` extracts original models, continuation runs, LR trials, tiny fitting diagnostics and CNN reproduction histories. `extract_additional.py` extracts earlier CNN pilot/control records. `sync.py` uses stable run IDs and upload receipts to avoid duplicate finished imports. `verify.py` reads back every uploaded scalar event and numeric summary. The preserved normalized bundle is `reports/wandb-sync/all-training.jsonl`.

Completed training configurations and their frozen scientific protocols were not edited to enable W&B. Future newly authorized training should enable its live logger when its new configuration is registered; the current upload does not restart the stopped100M work.
