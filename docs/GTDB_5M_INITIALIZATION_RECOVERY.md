# Recovery of the missing 5M LR/weight-decay cell

The missing trial is `5m-lr3e-3-wd1e-1`: peak LR 0.003, weight decay 0.1. Its original Presto attempt stopped at the initial-state equality assertion before any optimizer updates. No mismatching state or fingerprint was saved, so the historical differing tensor and trigger cannot be reconstructed. The original failure receipt and log remain preserved on Presto and are copied to `reports/gtdb-5m-init-recovery-v1/original-failure`.

Three fresh native zero-update initializations on idle Vivace GPU 7 were captured: two using the missing configuration and one using the completed lower-LR follow-up configuration. All matched the completed original control's full parameter/buffer hash exactly:

`3b13a158a132149a221b5532b015387b11ee89ee6bd72662f48edabea80bfe50`

The recovery pins initialization to an immutable native DeepSpeed checkpoint saved at step zero from that verified fresh state. This includes the model, FP32 optimizer master weights, and RNG. No trained control weights are used. The adapter strictly restores the zero checkpoint and checks the complete parameter/buffer hash and FP32 master-weight hash. It then invokes the original, unchanged factorial trainer, whose control equality check remains active. On resume, the original trainer subsequently restores the selected trained checkpoint normally. No mismatch tolerance is relaxed.

The pinned checkpoint passed independent native reload and replay of three saved original-control step-zero quick-validation windows with exactly zero mean-NLL difference (original limit 1e-6), with no optimizer updates and unchanged model/master values. Direct DeepSpeed loading handles step zero explicitly; the existing Savanna convenience loader treats `iteration=0` as missing because it uses `iteration or total_iters`. Vendor sources and completed outputs are unchanged.

The original protocol `cc9a2f1c9df8bc53827586a3efd8aa8f80da479eb13f23da1309696e79791673` is preserved. `recovery.json` adds an explicit source/checkpoint binding and records the execution change from occupied Presto to one idle Vivace GPU. The training settings remain seed 6200, the frozen GTDB stream/order and evaluation panels, 31-step linear warmup, cosine decay to 10% of peak, original zero-decay exclusions, and 3,051 updates / 99,975,168 training targets. Training and all original validation metrics log live to the same W&B project/group; recovery hashes and execution host are included in the run config.

The worker holds a per-GPU lock, the original study queue lock, and a recovery lock. Fresh-process final full-validation checkpoint verification remains scheduled after training with the original per-window mean-NLL limit below 1e-6. The original failed marker on Presto is retained until verified completion, preventing the old queue from duplicating this run.

Artifacts: `reports/gtdb-5m-init-recovery-v1`; logs: `logs/gtdb-5m-init-recovery-v1`; training output: `reports/gtdb-5m-lr-wd-v1/5m-lr3e-3-wd1e-1`. The existing W&B login on Vivace is used without credential transfer.

## Verified outcome

The recovered trial completed all 3,051 updates and 99,975,168 targets. Final full-validation genome-macro NLL is **1.2544454919506505**, with accuracy **0.4095794342376374**. Independent native checkpoint reload reproduced every full-validation window with zero mean-NLL difference, below the unchanged1e-6 limit. W&B run `3c45ff96de00bbac` records training and verification.
