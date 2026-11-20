> Current status, 2026-11-19: blocked by the unresolved μP initialization/scaling audit. A warmup-only parent preflight cannot release transfer. See [audit](GTDB_MUP_INITIALIZATION_AUDIT.md).

# Dependent25M muP transfer comparison

Authorized November19,2026: queue the nominal25M transfer comparison after both5M runs finish, log everything to W&B, allow multiple GPUs, and launch no scaling grid until the user explicitly confirms transfer works.

## Registered comparison

Two fresh12-layer, width512 models (26,094,880 expected trainable parameters), fixed muP base width224. Test the same base peak rates1e-3 and3e-3. After both5M endpoints pass strict native reload verification, select their lower final full512-genome validation NLL; label that baseLR the transferred setting and the other the control. Exact numerical ties choose the lower rate.

Both25M cases train for99,975,168 targets /3,051 updates, using exactly the5M100M-token GTDB prefix/order, same fixed validation panels, seed6200, context4096, batch32,768,31-step warmup and cosine to10% peak. A fresh shared width512 native zero-state initializes both; trained5M weights are never reused. Test data remains unused.

Retain the frozen study-local muP adapter and native fused AdamW settings. Width multiplier512/224 gives hidden-matrix LR multiplier224/512=0.4375: effective hidden peak LRs0.0004375 and0.0013125; vector-like peak rates remain0.001 and0.003. BaseWD0.1 gives hidden-matrix effectiveWD0.2285714 and vectorWD0.1, preserving exclusions. Epsilon1e-8, betas0.9/0.95, gradient clip1, BF16 with FP32 masters, no dropout.

## Dependency and parallelism

Queue on Presto, maximum2 science GPUs among2,3,4,6, with existing physicalGPU locks and per-study queue lock. Reserve no GPU while waiting for parent results. Check parent preflight/protocol identity, both3051-step completions, verification hashes, full-panel provenance and critical recipe hashes before choosing the transferred setting. Recipe mismatches block activation rather than silently changing the experiment.

After parents are ready, capture the width512 zero-state, execute a2-update native smoke and separate-process strict reload at the unchanged1e-6 per-window NLL limit. Then run the two science cases concurrently if two GPUs are idle, or sequentially if only one is idle. Each case requires final full-validation native replay before completion.

All phases use W&B groupgtdb-25m-mup-transfer-v1: dependent queue status, parent loss-based selection, full configs, base/effective groupLRs andWD, training loss, gradients, throughput, GPU memory, validation NLL/perplexity/accuracy and verification evidence. Tracker: https://forge.coreweave.com/wandb/ksong_/dna-scaling/runs/c325d12f419b4ced . Individual science links appear when those runs actually start.

## Interpretation and hard stop

Report deltaNLL=transferredLR minus alternativeLR with2,000 category-stratified paired genome-bootstrap draws, seed6220. Classify same-rate support, evidence against transfer, or inconclusive ranking within this two-rate comparison. This uses one training seed; bootstrap intervals measure evaluation-genome uncertainty, not initialization variability. It does not establish transfer across every training duration or an optimum outside the tested pair.

The queue has no grid-launch path. Regardless of outcome, comparison.json records full_grid_launch_allowed=false and the queue stops at TRANSFER_COMPLETE_AWAITING_USER_CONFIRMATION. A human decision is required before any19-cell/full-grid training.

## Observed queue state

PID3006353 on Presto was verified alive with W&B connected and status WAITING_FOR_5M_PREFLIGHT, GPUs reserved0. The5M parent currently failed its registered coordinate ratio check (sequential.13,step3,ratio9.1008 vs limit4). No5M science run has started. This transfer queue does not bypass or relax that gate and cannot start25M training until parent issues are resolved and both5M runs complete.

Three CPU tests passed locally and on Presto: parent-preflight blocking, dependency/verification integrity and final-loss selection, and the width512 runner geometry/base-width contract. Scientific source/config parity was checked before queue launch.

Sources: scripts/gtdb_mup_transfer/. Configs: configs/gtdb-25m-mup-transfer-v1/. Receipts: reports/gtdb-25m-mup-transfer-v1/. Both parent and transfer protocols remain versioned; this queue does not modify the frozen5M implementation.

Parent coordinate correction (2026-11-19): the5M harness now follows the registered31-update warmup and checks33 updates through peak LR, retaining the4.0 threshold. The transfer queue was re-registered with the corrected parent source; prior registration is retained in `pre-training-parent-repair-1`. The transfer wrapper retains its original smoke namespace. No25M science settings or full-grid authorization changed.
