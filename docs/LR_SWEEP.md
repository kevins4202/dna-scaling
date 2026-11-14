# Expanded-data learning-rate sweep

Prepared November 13, 2026. SSH connectivity restored. The registered data-preparation pipeline is running on Vivace; production training has not started yet.

## Registered design to execute on Vivace

Six fresh seed-6200 trials: 5M and 100M parameters, each with peak learning rates 0.0001, 0.0003, and 0.0006. The 5M trials receive 3,051 updates (99,975,168 processed tokens); 100M receives 61,035 updates (1,999,994,880 tokens). Each update processes 32,768 tokens. These exploratory approximately20-tokens-per-parameter budgets are not established DNA optima.

The schedule warms up linearly for round(1% of updates): 31 updates for5M and610 for100M. Cosine decay then reaches10% of the peak exactly at the last update. The rate is assigned and checked before each update; the native automatic scheduler is detached. Architecture, native upstream BF16/FFT32 training, context4096, microbatch1/accumulation8, Adam betas0.9/0.95, epsilon1e-8, weight_decay0.1, clipping1 and original lowercase0.1 training objective remain fixed. Identical initial model/buffer hashes are required across rates within each size.

## Expanded data and overlap gate

Prepare100M and2B DNA characters from pinned OpenGenome2 revision84d2a7e690c8bb395d1f4868822dfa031ea561c6, using the same normalized published pretraining category weights as the original sampler. The smaller stream is an exact byte prefix of the larger one, and rates within each size use the identical stream. Processed-token counts include document separators, so they differ slightly from DNA-character counts.

Candidate pools cover up to32 seeded shards per category and all40 eukaryotic shards. Sampling uses equal per-shard quotas, bounded prefixes and seeded random window priorities; it is not a uniform full-dataset token sample. Known source rows and nonempty record identifiers from old training, held-out data and distribution references are excluded. Windows below32 bases are omitted. Canonical reverse-complement exact-window deduplication is applied.

Screen against the old LM training corpus, original loss validation/test sequences, continuation prompts/natural references, CNN-v1 records, all original reproduced-CNN benchmark sequences (natural and synthetic), and independent distribution references. Test content is used only for contamination exclusion, never performance tuning.

Both minimap2 asm10 and a sensitive sr configuration (k11,w5,min-chain20,min-DP20,n2) run with alignment output and no secondary alignments. Reject windows with an alignment of at least128 bases and at least90% identity. For32-127-base windows, reject alignments covering at least90% of query length at at least90% identity. Final selected training windows undergo a fresh full screen; zero qualifying hits are required before any production training. Known source-group intersections must also be zero. This means no detected overlap at declared thresholds, not proof of zero homology or phylogenetic independence. Original-source annotation and heuristic alignment sensitivity are incomplete.

Exact per-category quotas, GC/non-ACGT statistics and three-base frequency comparisons against the existing independent references are retained. Distribution flags are descriptive, not equivalence tests or targets for selecting data to match validation results.

## Evaluation and execution

Freeze the original319-record validation panel. Report ordinary unweighted full-vocabulary next-character NLL with the original FFT64 reference evaluator and BF16 optimizer-managed parameter layout. Exclude padding and EOD targets. A fixed64-record diagnostic panel comes from the new training subset. No test loss or downstream test scores are computed.

Both sizes must pass two-update training smoke checks and fresh-process strict checkpoint replay before production. Six workers are assigned physical Vivace GPUs0-5, one trial each, waiting if their assigned GPU is occupied; smoke checks useGPU6. Per-queue, per-trial and per-GPU locks prevent duplicate project jobs. No unrelated processes are stopped. Checkpoints restore model, FP32 masters, Adam moments and RNG; data resumes at the matching deterministic offset. Completed outputs are preserved.

Each final checkpoint must independently replay all319 validation records within the unchanged1e-6 per-record mean NLL limit, using the original optimizer-managed storage layout. Final completion is gated on all six verified trials. Report all rates and select each size's rate by its final validation NLL. Intermediate common-token checkpoints are diagnostic; unequal total data and LR trajectories mean this is not a pure parameter-count scaling comparison. One seed and two sizes cannot establish compute optimality.

The entry point is `bash scripts/lr_sweep/queue.sh` on Vivace. It registers source/input hashes before data preparation, prepares and screens data, freezes data hashes, runs smoke checks, then launches the six workers. Inspect `logs/lr-sweep-v1/status`, `preparation-status`, `preparation.log`, per-trial status/log files, and `reports/lr-sweep-v1`. Resume uses the same entry point after inspecting live processes and locks.

## Current verification

Local syntax checks and five CPU tests passed: schedule endpoints/monotonicity, overlap thresholds, reverse-complement deduplication, whole-source-group identifiers and exact nested-stream construction. Server deployment and the same five CPU tests passed on Vivace. Data preparation is running under the registered design. Real alignment gates, backward-pass smoke checks and production trials remain pending; the pipeline launches training automatically only after those gates pass.

## November13 execution update

The three5M trials completed and passed independent319-record checkpoint verification. To start promptly, they used the already prepared original100M-character training corpus, rather than waiting for the new corpus. Results: `reports/lr-sweep-5m-v1/RESULTS.md`; best observed final validation NLL1.320707482 at peak6e-4. This supersedes the earlier planned shared-prefix statement for the actual model-size comparison. Within-size LR comparisons remain controlled; cross-size data and budget differences preclude a pure parameter-count interpretation.

The100M sweep has its own coordinator in `scripts/lr_sweep_100m_launch/queue.sh`, waiting for the expanded2B dataset. Preparation required an additional organelle-quota refill after its original eight-round operational cap. The recovery reuses completed screening evidence and preserves all thresholds and quotas. Its correction receipt is `reports/lr-sweep-v1/refill-recovery.json`. No100M production training is claimed until that gate passes.
