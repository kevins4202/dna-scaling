# Checkpoint replay discrepancy and correction

Verified November 12, 2026 on Vivace physical GPU 7. No additional training occurred.

## Cause

The old bare-model checkpoint verifier changed parameter storage layout. Its largest 5M-low per-record mean validation NLL discrepancy was 0.00023331239743895615, above the original 0.000001 limit, despite exact saved-parameter identity.

A controlled probe on three original validation records reproduced the recorded NLLs exactly after restoring the original DeepSpeed optimizer-managed parameter layout. Calling the underlying module directly also matched, so the forward wrapper itself was not responsible. Cloning the same parameters into separate allocations reproduced the bare-model differences exactly, with every parameter and persistent buffer value unchanged. 327 of 370 parameter allocations differed in alignment modulo 256 bytes between original flat storage and the bare model. This isolates a BF16 layout-sensitive numerical effect. The exact low-level kernel was not profiled; the evidence does not identify one specific CUDA kernel as faulty.

## Correction and validation

The replacement `scripts/checkpoint_audit/replay.py` restores the original optimizer-managed storage layout, skips the deliberately absent scheduler state, and explicitly forbids optimizer steps. The original FFT64 reference evaluator, validation records, model weights, and 1e-6 per-record mean NLL limit remain unchanged.

All four final checkpoints (5M/100M, low/high LR) passed two full evaluations of all 319 validation records, totaling 2,552 record evaluations. The maximum replay difference was exactly zero for every branch, and both evaluations were identical. Parameters and buffers matched saved values and dtypes before and after evaluation; Adam counters remained 4,051, and FP32 master-weight types were checked. All 23 original registered inputs and all 12 completed checkpoint receipts independently passed their original hashes on Allegro.

The recorded losses and their scientific interpretation are unchanged. This correction does not demonstrate optimal training or explain away the small model-size gap. It is a separate issue from the earlier FFT/BF16 future-suffix sensitivity investigation.

## Evidence and rerun

- `reports/checkpoint-audit-v1/RESULTS.md` and `verification-final.json`: final results and gate checks.
- `reports/checkpoint-audit-v1/5m-low-diagnosis.json`: controlled layout comparison.
- `reports/checkpoint-audit-v1/original-integrity.json`: original-input/checkpoint integrity receipt.
- `reports/loss-budget-v1/verification-correction.json`: links original and corrected verification chains.
- `reports/loss-budget-v1/verification-final.json`: original report completion checks, now passed.
- `logs/checkpoint-audit-v1/original-failed-verification.log`: preserved original failure; diagnostic attempt logs are also retained.

Use `bash scripts/checkpoint_audit/queue.sh` on Vivace for corrected verification. It acquires an exclusive lock, checks that physical GPU 7 is idle, evaluates only, and does not start training. Run `python scripts/checkpoint_audit/finalize.py` after all branches pass. The old `scripts/loss_budget/verify.py` remains unchanged as historical failed evidence; it is superseded by the corrected replay script. Original registered training scripts and protocol were not silently overwritten.
