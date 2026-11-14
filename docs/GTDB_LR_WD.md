# GTDB 5M learning-rate / weight-decay follow-up

Authorized November 14, 2026. Run three additional cells of a two-by-two comparison, reusing the completed 1e-3 peak-LR / 0.1 weight-decay trial as the control. Its final full-validation NLL is 1.2562938526122998.

| Peak LR | Weight decay | Role |
|---|---|---|
| 1e-3 | 0.1 | Completed original control, reused |
| 1e-3 | 0.01 | New run |
| 3e-3 | 0.1 | New run |
| 3e-3 | 0.01 | New run |

All new runs use the exact frozen GTDB stream, 99,975,168 targets, 3,051 optimizer updates, seed 6200 and identical batch order, 4,096-base context, 32,768 targets/update, 31-update warmup and cosine decay ending at 10% of peak. The original 512-genome full and 64-genome quick validation panels, ordinary uppercase next-base loss, reference FFT64 evaluation and native checkpoint-reload method are retained. Test losses remain unscored. No archive download, window extraction or sequence screening is repeated.

The architecture and optimizer are unchanged. The existing zero-decay exclusions for normalization, biases and configured Hyena filters are retained; only the ordinary decayed parameter groups receive the new weight-decay value. At model startup the runner checks the actual optimizer-group decay values and that the initial weights match the completed control. Batch NLL, learning rate, weight decay, gradient norm, throughput and GPU memory are logged every update, along with the existing fixed-panel metrics.

Execution: one idle Presto GPU, acquired when free; all three runs execute sequentially on that device. A single queue is protected against duplicate launches. At registration all GPUs were occupied; status was WAITING_FOR_ONE_IDLE_PRESTO_GPU. The queue starts automatically after an idle device is available and does not interrupt existing workloads. A failed trial keeps its logs/checkpoints and is recorded as failed; the queue does not silently lower its LR or change any scientific conditions.

W&B project: https://forge.coreweave.com/wandb/ksong_/dna-scaling . New group: gtdb-5m-lr-wd-v1. Original control: https://forge.coreweave.com/wandb/ksong_/dna-scaling/runs/8249231658e66359 .

Sources: scripts/gtdb_lr_wd/ and configs/gtdb-5m-lr-wd-v1/. Registered inputs/control: reports/gtdb-5m-lr-wd-v1/. Current execution state: logs/gtdb-5m-lr-wd-v1/status on Presto. The original study, datasets, checkpoints and results are preserved. This remains one seed per cell; the comparison does not quantify training-seed variability.
