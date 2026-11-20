> Current status, 2026-11-19: initialization audit unresolved at constant3e-3. The previous warmup-only pass is not μP certification. The pilot is checkpointed/paused, and pilot/transfer/grid launch holds are active. See [initialization audit](GTDB_MUP_INITIALIZATION_AUDIT.md). The production coordinate check now uses constant peak LR without warmup and explicitly initialized Hyena skip parameters. Old protocols remain historical and cannot authorize a corrected run.

# GTDB 12-layer 5M muP comparison

Authorized November18,2026: implement width-muP and queue base peak learning rates1e-3 and3e-3 with live W&B. This pilot replaces the proposed repeated standard-parameterization LR searches; it does not authorize launching the rest of the size/data grid.

Both science runs use12 layers, width224, expected5,223,358 parameters, one complete original12-layer Hyena/attention motif, head dimension32, tied512-token embedding/output, seed6200 and a shared fresh zero-update native checkpoint. Native construction/count is verified by the queued preflight before science training. No old trained weights are reused.

Training: original frozen GTDB100M prefix (99,975,168 next-base targets),3,051 updates, context4,096, microbatch1, accumulation8, global32,768 targets/update. Ordinary full512-vocabulary next-base CE; existing fixed512-genome full and64-genome quick validation; test unused. FusedAdam with AdamW-style decoupled decay, betas0.9/0.95, epsilon1e-8, baseWD0.1 with existing exclusions, global gradient clip1, BF16 with FP32 optimizer masters, no dropout.31-update linear warmup then cosine to10% of peak at3,051.

## Isolated muP implementation

No shared Savanna source or installed environment package is changed. `scripts/gtdb_mup/adapter.py` adapts native model construction and optimizer creation in this process only. Official Microsoft mup source is pinned at19814971934ef91dd546f88e913fc963e096d11c under `third_party/mup`, retaining its MIT license.

Base width224. Every trainable tensor gets an infinite-shape annotation derived from the audited native tensor geometry, with exact name/shape validation. Hidden projection matrices have two width axes; embeddings, norms, biases, channelwise filter parameters and depthwise convolutions have one. Filter-order/kernel/context axes remain finite. Native hidden-matrix initializers already give width^-1/2 scaling; tied embedding initialization is corrected to constant base-width variance and the native tied-readout path applies1/width_multiplier. Norms/channelwise filters retain their native width-independent initialization rules. This is an explicitly tested hybrid adaptation, not a published theorem for this precise Hyena implementation.

Fused AdamW parameter groups match upstream MuAdamW default scaling: matrix-like LR divided by width_multiplier and WD multiplied by width_multiplier; vector-like groups retain baseLR/baseWD, with zero-decay exclusions unchanged. At the224-wide base model, all multipliers equal1. The scheduler applies the base schedule times each group's fixed multiplier every update; optimizer restore preserves those multipliers. This avoids overwriting all effective LRs with one scalar. Both base and effective groupLR/WD are logged.

Attention uses1/32 softmax scaling on the actual FlashAttention module. Updating only Savanna's generic norm_factor would not affect that kernel path. Native tied-readout outputs are checked against an explicit reference projection at the unchanged1e-6 limit.

## Queue gates and verification

Six CPU tests now pass on Presto, including a regression that requires the coordinate harness to use the science scheduler through peak LR. The original tests cover: full parameter-role audit at widths224/384/512, equality with officialMuAdamW per-parameter LR/WD, scheduler/native-state-style optimizer restoration preserving ratios, and actual attention-scale configuration. These are implementation tests, not proof of hyperparameter transfer.

Queue process: one worker on Presto; waits for an entirely idle GPU among2,3,4,6 with study and per-GPU locks. Existing250M/500M remain stopped. Before science runs:

1. 33-update coordinate diagnostics at widths224,384,512 and seeds6200/6201, with peak baseLR3e-3 and the exact science31-update warmup/cosine schedule, including peak update31 and two subsequent updates. Record activation magnitudes and representative weight updates. Coarse gate: finite positive activations, maximum/minimum mean activation ratio across widths at most4 for each observed layer/step; nonzero hidden-matrix updates. Passing is a finite-width sanity check, not a guarantee of optimum-LR transfer.
2. Capture a fresh native zero-update state for width224.
3. Two-update smoke and separate-process native reload/full two-window replay with per-window NLL difference below1e-6.
4. Only after all gates pass, run1e-3 then3e-3 sequentially to100M targets and independently reload/replay each final full-validation panel before marking completion.

Full evaluation at steps1000,2000,3051; quick/training-panel evaluation every250 updates and after warmup. Native checkpoints every250 updates, after warmup and at endpoints. Cooperative STOP marker/signal checkpoints at an update boundary. Preserve/receipt any uncheckpointed JSONL tail before resuming. No tolerance relaxation or silent optimizer/data/schedule changes are allowed.

W&B group `gtdb-5m-mup-v1` in private project `dna-scaling`: queue status, complete training configs, provenance artifacts, coordinate activations/updates, training NLL, gradient norm, base/effective LRs and decay, throughput/GPU memory, validation NLL/perplexity/accuracy, and final strict-reload evidence. Queue tracker: https://forge.coreweave.com/wandb/ksong_/dna-scaling/runs/953cf01dd7e7c3cf . Science run links are written to each trial's wandb.json when actually started.

## Observed launch state

Queue PID208084 on Vivace was verified alive, W&B connected and status WAITING_FOR_IDLE_GPU. CPU tests passed. Native GPU preflight and science training had not started at this observation. Do not describe the pending GPU checks as passed.

Protocol: reports/gtdb-5m-mup-v1/protocol.json. Queue receipts/status: queue-launch.json,queue-status.json,queue-wandb.json,cpu-tests.json. Source/config parity was checked on Vivace before queue start. No new model run is launched outside this registered comparison.

## November19 repair and move to Presto

The original Vivace queue acquired capacity but failed its first coordinate training update at05:31 Eastern. PyTorch rejected an inplace embedding multiply by1 on a custom-autograd view. No science optimizer updates occurred. The old protocol, source snapshot, coordinate metadata and failed log are retained under reports/gtdb-5m-mup-v1/pre-training-repair-1 and in original commit5bb0b73.

The isolated adapter now omits only that unit input multiplier. Input embedding variance, tied-readout1/width scaling, optimizer rules, bothscienceLRs, data and all numerical limits are unchanged. A regression test exercises the custom-autograd-view backward path; all5 CPU tests passed on Presto. The correction is explicitly registered by a new protocol hash, with the original retained. No shared environment or vendor/Savanna source was changed.

The old Vivace queue is inactive and disabled by its STOP marker. Exactly one corrected queue was started on Presto, PID2964264, using its existing W&B login and CUDA toolkit. Candidate GPUs2,3,4,6; GPU0 is not used. GPU2 was acquired and the first native coordinate case (width224,seed6200) completed all3 optimizer updates successfully. Remaining native preflight and bothscience runs proceed sequentially; no science result is claimed yet.

Current W&B queue: https://forge.coreweave.com/wandb/ksong_/dna-scaling/runs/255cafbf39570601 . Current first coordinate check: https://forge.coreweave.com/wandb/ksong_/dna-scaling/runs/7bcbbbd35dd2c107 . Original Vivace tracker remains a failed historical attempt, not current status.

## Coordinate harness correction, 2026-11-19

The original coordinate harness bypassed warmup and applied peak3e-3 from update1,31 times the science first-update LR. This produced the failed9.100805 activation ratio. No science run had begun. A controlled A/B retained the same initial parameter/buffer and FP32-master hashes, optimizer, data, precision and fixed4.0 ratio limit. Immediate-peak cold start reproduced instability; all6 scheduled width/seed cases completed33 updates with finite losses1.3113–1.3452. Maximum pooled activation ratio across all observed layers and33 steps was1.692016; worst single-seed ratio1.972507. This supports a harness/recipe mismatch. It does not establish empirical LR transfer.

The production harness now calls the science scheduler without a coordinate-mode bypass and tests33 updates instead of3. The4.0 activation criterion and1e-6 reload criterion are unchanged. Adapter math, initialization, science LRs,3051-update budget, optimizer, data and validation are unchanged. Failed source/protocols and diagnostic evidence are preserved under `reports/gtdb-5m-mup-v1/pre-training-repair-2` and `reports/gtdb-mup-coordinate-diagnosis-v1`. Diagnostic scripts were executed against the preserved pre-correction source snapshot; their original protocol hashes remain unchanged.

The original zero-update checkpoint blobs were hash-verified and carried forward with an explicit receipt, including FP32 optimizer masters and RNG. A fresh smoke uses `smoke-recipe33-5m-lr1e-3`, preserving old smoke/checkpoint evidence. The dependent25M queue was paused and re-registered against the corrected parent source. It still requires both verified5M endpoints; full-grid launch remains disabled pending explicit confirmation.

Verified restart at2026-11-19 20:45 UTC: all6 production coordinate cases completed33 scheduled updates. All198 layer/step ratios passed unchanged4.0; maximum1.499263. Fresh native smoke/reload had exactly0.0 per-window NLL difference, unchanged1e-6 limit, and unchanged weights/FP32 masters. Actual science `5m-lr1e-3` optimizer updates were observed on Presto GPU2, logging to https://forge.coreweave.com/wandb/ksong_/dna-scaling/runs/d011f0bade679e6f . LR3e-3 remains next in the registered sequential queue. The25M queue now reports WAITING_FOR_BOTH_5M_RESULTS and reserves no GPU. These are launch/preflight results, not completed100M-token results or evidence of LR transfer. Final repair verification receipt: `reports/gtdb-5m-mup-v1/pre-training-repair-2/verification-final.json`.
