# GTDB genome-heldout loss study

## Decision and inspected data

Use a new GTDB-focused experiment to investigate next-base prediction loss. No training had started at initial split registration. See the execution updates below for the current host and launch. Earlier mixed-corpus models, datasets and results remain separate.

The combined OpenGenome2 category is named `gtdb_v220_imgpr`, but its JSON rows identify contigs rather than whole assemblies. The existing sampled candidate file contains 142,603 windows from 35,018 source records. Randomly splitting these records would not establish genome-disjoint evaluation.

OpenGenome2 revision `84d2a7e690c8bb395d1f4868822dfa031ea561c6` supplies assembly-named raw FASTA files. Its v220 update archive is 25,597,573,120 bytes; three older v214 archives total approximately 83.5 GB. The accompanying metadata identifies 28,177 v220-update assemblies and 28,177 distinct species labels, including 26,680 bacteria and 1,497 archaea across 10,641 genera. This metadata is not a complete inventory of the older v214 archives.

The archive inspection checked 15 assembly filenames against the metadata and decoded four genomes. Those four range from 1.37M to 10.10M bases and from one to 493 contigs. Their GC fractions range from 34.2% to 69.7%. These are examples, not a representative estimate of the entire corpus. Whole-archive membership, usable sequence volume and sequence overlap have not yet been verified.

IMG/PR is a plasmid collection. Its raw file is approximately 1.68 GB compressed; plasmid host identity is not always available. Including unknown-host plasmids could undermine a genome-heldout claim. The first primary pool therefore explicitly uses only the mappable GTDB v220 update cohort. IMG/PR and older GTDB data remain excluded until their identities can be checked against the frozen holdouts. This is narrower than the combined category requested, to make the genome-heldout guarantee meaningful.

Sources: [pinned OpenGenome2 files](https://huggingface.co/datasets/arcinstitute/opengenome2/tree/84d2a7e690c8bb395d1f4868822dfa031ea561c6/fasta), [IMG/PR paper](https://doi.org/10.1093/nar/gkad964).

## Registered genome assignments

| Split | Bacteria | Archaea | Total |
|---|---:|---:|---:|
| Train | 24,012 | 1,347 | 25,359 |
| Validation | 1,334 | 75 | 1,409 |
| Test | 1,334 | 75 | 1,409 |

The split unit is kingdom/species, stratified by kingdom and phylum using fixed seeded hashes and proportional largest-remainder allocation. Every contig and window from an assembly inherits its assignment. No species group crosses splits. Related genera and conserved sequences can still occur on both sides; this is species-heldout evaluation, not a claim of evolutionary independence or zero shared DNA.

Assignments are in `reports/gtdb-study-v1/{train,validation,test}-genomes.jsonl`. The generation script, metadata and inspection hashes are bound by `protocol.json` and `verification.json`. Regeneration refuses to overwrite different registered artifacts.

## Same evaluation for every model size

Keep the reserved validation and test genome pools fixed for all future sizes and budgets. Materialize one fixed full-validation panel of 512 eligible genomes, eight nonoverlapping 4,096-base windows per genome, selected deterministically and stratified by kingdom/phylum. This is 16,777,216 input bases and 16,773,120 next-base targets when each window's first base is context only. Use a fixed 64-genome subset for frequent progress checks. Create a separate 512-genome test panel once; do not use test scores to select learning rates, checkpoints or budgets.

These are registered selection rules, not completed sequence panels. Genome eligibility and exact coordinates must be established from sequence data before panel IDs and hashes are frozen. A genome must supply eight eligible windows within contigs; windows do not cross contig boundaries or contain ambiguous bases. Selection and replacement depend on eligibility, never model loss. Keep eligible/reserve counts and domain composition visible.

Primary metric: ordinary unweighted next-base cross entropy in nats, averaged within genome then equally across genomes. Also report perplexity, token-weighted NLL, bacterial/archaeal breakdowns and genome-level uncertainty. Compare models on the exact same targets, context, normalization and numerical evaluation path. Include a simple base-frequency baseline so loss improvements have a reference. New training is proposed to use ordinary next-base loss consistently, rather than silently mixing the old lowercase-weighted objective with ordinary evaluation.

## Larger-model plan, proposed before training

| Approximate model size | Initial token budget | Ratio |
|---|---:|---:|
| 5M | 100M | 20 tokens/parameter |
| 10M | 200M | 20 |
| 25M | 500M | 20 |
| 50M | 1B | 20 |
| 100M | 2B | 20 |

These are starting budgets, not established DNA-optimal allocations. Confirm unique eligible training bases before promising each budget. Keep architecture family and 4,096-base context comparable. Start with the 5M experiment; do not automatically launch the whole family.

Build a deterministic sequence of distinct windows in shuffled rounds across many training genomes. Each larger budget extends that training sequence, keeping smaller budgets as prefixes. Do not let a small budget consist of only a few complete genomes. Record actual per-genome/base coverage and any repeated exposure. Normalize case consistently and retain low-complexity ACGT sequence; record exclusions rather than silently changing the biological distribution.

Use warmup and cosine decay, ending at 10% of peak learning rate, with validation-only learning-rate selection and live W&B logging. Register the exact optimizer, batch size, warmup, rate grid and seeds before launching. Log ordinary train/validation NLL, tokens, learning rate, gradient norm, throughput and compute. Preserve the verified DeepSpeed checkpoint-storage layout for reload evaluation.

Compare both fixed-token and size-dependent-budget results. A midpoint of a long cosine run does not have the same schedule as a shorter completed run, so save such curves as descriptive; use separately registered matched-endpoint runs for a controlled claim. If larger models still improve at their endpoints, extend budgets with a recorded schedule rather than declaring a plateau from a short run. One run at each size/budget does not by itself establish a scaling law.

The released 7B model can be scored as an external reference, but these GTDB genomes may occur in its pretraining. Its scores cannot carry the same heldout guarantee as our newly trained models.

## Remaining data work

1. Inventory the complete v220 archive, verify filenames against assigned assemblies, and record file hashes and usable base counts.
2. Extract the fixed evaluation windows and nested training windows, with assembly and coordinate provenance. Perform a focused train-versus-heldout duplicate/near-match check before finalizing the training pool. Do not restart the old mixed-data preparation or its broad screening pipeline.
3. Freeze actual sequence-panel hashes, eligibility exclusions, training-data ordering and the 5M run configuration. No training until these are concrete.
4. Admit older GTDB assemblies or IMG/PR only through an explicit extension that excludes the frozen heldout species/assemblies and checks relevant sequence matches. Unknown-host plasmids require a separate evaluation claim. Do not resplit validation when adding data.

This registration creates genome assignments and a shared evaluation recipe. It does not claim that a training-ready FASTA/window corpus, sequence-level leakage verification or a new training run is complete.


## Authorized 5M sweep execution

The user subsequently authorized finishing DNA preparation and launching a three-rate 5M sweep on one Vivace GPU. New outputs are isolated under `reports/gtdb-5m-lr-v1`, `logs/gtdb-5m-lr-v1`, and `checkpoints/gtdb-5m-lr-v1`. The metadata split registration above remains unchanged. `dataset.json` will bind actual panels and training coordinates, and `run-protocol.json` will bind code/configurations before training.

Trials use peak rates 1e-4, 3e-4 and 1e-3, identical fresh seed 6200 and training order, 3,051 updates of 32,768 context/target tokens each (99,975,168 total), 31-update linear warmup and cosine decay to 10% of peak. The original 5,413,780-parameter architecture and native Adam/ZeRO BF16 setup are retained. Each training sample contains 4,097 bases within one contig, yielding 4,096 next-base targets without cross-contig transitions.

Full fixed validation runs at updates 0, 1000, 2000 and 3051; the fixed 64-genome quick panel runs at 0, 31, every 250 updates and the endpoint. Training-panel evaluations use the same reference FFT64 evaluator. Every optimizer update logs ordinary NLL, learning rate, gradient norm, throughput and GPU memory to the `gtdb-5m-lr-v1` group in the existing W&B dna-scaling project. Final checkpoints undergo a fresh-process full-panel strict replay with the existing 1e-6 per-window limit and optimizer-managed parameter layout. No test losses are computed.

Preparation inventories every archive member, extracts windows without ambiguous bases or contig crossings, and screens training candidates against the fixed validation/test windows using minimap2 asm10, requiring at least 90% query span at 90% alignment identity for exclusion, plus exact/reverse-complement window deduplication. This is a focused window screen, not proof of no shared conserved DNA across entire genomes.

All three rates run sequentially on one physical GPU acquired only when memory, utilization, and compute-process checks show it is idle. Existing jobs are not interrupted. The old mixed-data 100M preparation remains stopped. Current state is recorded in `logs/gtdb-5m-lr-v1/status` and `preparation-status`; a queued launch is not evidence that optimizer steps have begun.


## Prepared dataset and launch status

Preparation completed: the pinned archive hash matches its published LFS SHA256 and contains 28,174 assemblies totaling 83,588,467,432 bases. Three metadata-only accessions have no member: GCF_026712145.1 (test), GCF_031157395.1 and GCF_031157455.1 (train). Their original assignments remain reserved; no split was redrawn. Available pools are 25,357 train, 1,409 validation and 1,408 test genomes. The missing-member correction reused the completed extraction and is recorded in archive-coverage-correction.json.

The 5M stream contains 24,408 samples from 24,408 distinct training genomes, providing 99,975,168 next-base targets. The full validation panel is frozen at 512 genomes and 4,096 windows, with a 64-genome/512-window quick subset. The independent test panel contains 512 genomes and 4,096 windows; no model test loss has been scored. Nine candidate training windows met the registered near-match exclusion threshold. Dataset hashes, coordinates and checks are in reports/gtdb-5m-lr-v1/{dataset.json,verification-data.json,sequence-screen.json,run-protocol.json}.

W&B preparation receipt was uploaded and read back successfully: https://forge.coreweave.com/wandb/ksong_/dna-scaling/runs/6756e4be2e3a7092 . No language-model updates have started: at the latest inspection all eight Vivace GPUs were occupied, and the single live queue was WAITING_FOR_ONE_IDLE_GPU. It will perform the two-update GPU smoke/reload check and then run all three LR trials sequentially after acquiring one idle device. Check live status rather than interpreting this dated note as current execution state.


## Presto launch, November 13

At the user's request, the Vivace queue (PID 3045044) was cancelled before any updates; its process group exited and queue lock was released. Cancellation is recorded in vivace-cancelled.json. The original data, validation panels and run-protocol hashes were preserved while moving execution to Presto. The existing isolated Python environment and CUDA toolkit were copied, with the toolkit installed under the project toolchains directory rather than modifying system dependencies.

Presto GPU 0 (GPU-035cef14-f8c5-8896-0d4e-ca81410f691d) passed the two-update smoke test and fresh-process checkpoint replay with zero window-NLL difference. W&B authentication was configured after explicit user authorization, and both locally saved smoke runs were synced successfully. The three-rate full sweep is now executing sequentially on that one GPU via presto_queue.sh; no Vivace training queue remains active. The first trial has completed initial fixed-validation evaluations and begun optimizer updates; at least 58 updates and 1,900,544 training tokens were confirmed in live W&B history. Live run: https://forge.coreweave.com/wandb/ksong_/dna-scaling/runs/4220a22d8af6e4c0 .

Migration, environment and cloud-readback receipts are presto-migration.json, presto-environment.json and presto-launch.json. The environment receipt predates authentication; the launch receipt records the authenticated online run. Check logs/gtdb-5m-lr-v1/status on Presto for live status.
