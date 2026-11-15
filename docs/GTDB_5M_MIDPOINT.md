# Original 5M learning-rate trials at the saved midpoint

The requested approximately 50M-token evaluation uses the existing step-1,500 checkpoints, containing 49,152,000 processed training targets. Model size remains 5,413,780 parameters. There is no saved checkpoint at exactly 50M tokens. Scope is the original three peak learning rates (1e-4, 3e-4, 1e-3), all with weight decay 0.1; later LR/weight-decay follow-ups are excluded.

The evaluator restores each native model and optimizer checkpoint in the original DeepSpeed storage layout. It disables the learning-rate scheduler as the original trainer did, forbids optimizer updates, and checks model values, optimizer counters and FP32 master weights. Three windows from the saved step-1,500 quick-validation result must replay within 1e-6 mean NLL before scoring. The full panel is unchanged: 4,096 windows from 512 GTDB validation genomes, context 4,096, 4,095 scored next-base targets per window, ordinary full-512-vocabulary FP32 cross-entropy and FP64 summation. The small-model reference FFT64 evaluator and genome aggregation are unchanged. The test panel is not read.

A separate process reloads each checkpoint again and replays three full-validation windows within the same 1e-6 limit. All source and checkpoint hashes are bound by `reports/gtdb-5m-midpoint-v1/protocol.json`. Results and logs use that study name. The original checkpoints and completed results remain untouched. A pre-evaluation startup failure caused by attempting to restore a nonexistent scheduler state is preserved under `pre-evaluation-scheduler-failure`; the original disabled-scheduler behavior is retained by the corrected driver.

These are halfway measurements from runs whose warmup/cosine schedules were planned for approximately 100M tokens. They are not substitutes for independently scheduled training runs ending at 50M tokens.

Code: `scripts/gtdb_5m_midpoint/{prepare.py,run.py,queue.sh,report.py}`. The queue uses idle Allegro GPUs 0, 1 and 7 with per-GPU and study locks. W&B scalar logging uses the already authenticated Presto account without transferring credentials.

## Verified midpoint results

| Peak learning rate | Validation NLL at 49.152M training tokens | Accuracy |
|---|---:|---:|
| 1e-4 | 1.271881581 | 39.6858% |
| 3e-4 | 1.265549561 | 40.1626% |
| 1e-3 | 1.263977956 | 40.2567% |

All three saved-quick and fresh-process validation replays matched exactly (zero mean-NLL difference). Results are in `reports/gtdb-5m-midpoint-v1/RESULTS.md` and W&B group `gtdb-5m-midpoint-v1`. No training updates were performed.
