# Loss-first scaling reproduction

Priority set November 4, 2026: establish a defensible next-base prediction-loss scaling experiment before further CNN, free-generation quality, downstream or RL work. Existing models and evaluation evidence remain available.

## Reference experiments

- Primary DNA reference: Nguyen et al., Sequence modeling and design from molecular to genome scale with Evo (Science, 2024), Figure 1F–G and the scaling-laws methods. https://arcinstitute.org/publications/science.ado9336.pdf
- General loss-scaling reference: Kaplan et al., Scaling Laws for Neural Language Models (2020). https://arxiv.org/abs/2001.08361
- Compute-allocation reference: Hoffmann et al., Training Compute-Optimal Large Language Models (2022). https://arxiv.org/abs/2203.15556
- DNA architecture/data-quality scaling: Munsamy et al., Scaling Laws and Architectural Frontiers in Metagenomic Foundation Models (ICML, 2026). https://proceedings.mlr.press/v306/munsamy26a.html
- Data-reuse scaling: Muennighoff et al., Scaling Data-Constrained Language Models (2023; revised 2025). https://arxiv.org/abs/2305.16264
- Evo 2 architecture/context scaling evidence: Brixi et al., Genome modelling and design across all domains of life with Evo 2 (Nature, 2026). https://doi.org/10.1038/s41586-026-10176-5
- CNN source, a separate generation-evaluation study: Tzanakakis et al., Fundamental limitations of genomic language models for realistic sequence generation, bioRxiv v2 (2026). https://www.biorxiv.org/content/10.64898/2026.01.17.700093v2

The Evo reference compares held-out perplexity while varying model size and training tokens within compute budgets. Our existing five fixed-token runs do not reproduce that design. They also use StripedHyena 2 and an OpenGenome2 subset, whereas the original Evo study uses its own architecture/data setup. Reproducing a protocol at reduced scale must be labeled an adaptation unless those conditions are matched; neither published coefficients nor a DNA scaling exponent should be assumed universal.

## Existing baseline, freshly checked

Each model trained for 3,051 updates and 99,975,168 processed tokens. This controls tokens, not compute. Training logs contain 610 recorded points per model, through step 3,050; final evaluation summaries cover the completed step-3,051 checkpoint. One training seed per size is available.

| Model | Parameters | Processed tokens / parameter | Weighted validation loss | Weighted test loss |
|---|---:|---:|---:|---:|
| 5M | 5,413,780 | 18.47 | 1.240848 | 1.187362 |
| 10M | 10,331,804 | 9.68 | 1.241422 | 1.187922 |
| 25M | 24,886,444 | 4.02 | 1.239092 | 1.185391 |
| 50M | 51,927,104 | 1.93 | 1.238016 | 1.184360 |
| 100M | 97,352,024 | 1.03 | 1.238316 | 1.184974 |

**Metric correction from the November 4 audit:** these logged numbers downweight lowercase targets to 0.1 and divide by token count, not total case weight. They must not be described as ordinary cross-entropy or exponentiated as standard perplexity.

Loss differences are small and not strictly monotonic. These endpoint numbers alone neither establish a scaling law nor explain the flattening. The released 7B reference has a different training history and is not an extra controlled point. No matched next-base loss for it has yet been reported.

## First milestone: audit the current loss measurement and learning curves

1. Confirm the actual causal target shift, loss mask, treatment of padding/EOD/ambiguous symbols, full tokenizer vocabulary, and natural-log versus bits units. Compare the training/evaluation implementation with an independent per-token loss calculation on the same examples. Generation-time ACGT renormalization must not silently change the reported language-model loss.
2. Verify checkpoint/config/parameter identity for each size and inspect training and held-out learning curves against processed tokens. Compare matched checkpoints rather than noisy single training batches. Check whether capacity changes improve fitting on a fixed small diagnostic dataset.
3. Establish simple uniform/unigram/short-context baselines on the same held-out sources. Inspect per-category and per-source losses and source-group uncertainty, preserving training/evaluation exclusions. Use validation data for recipe choices; do not tune repeatedly on the existing test results.
4. Inspect whether results are limited by training exposure, optimization, data composition, or evaluation. Do not assume undertraining is the cause from token/parameter ratios alone, and do not require the data to produce a desired trend.

## Second milestone: register a small loss-scaling grid

After the audit, specify multiple model sizes and multiple token budgets using fixed data preparation, tokenizer, context and loss definition. Define compute accounting for the actual Hyena/attention architecture; do not import a Transformer FLOP estimate or a universal tokens-per-parameter ratio without justification. Compare parameter/token allocations at matched compute as well as the existing fixed-token comparison. Choose feasible budgets from measured runtime before launching.

Predeclare the validation-based training recipe, checkpoint evaluation schedule, any seed replications, fitting range and uncertainty method. Treat intermediate checkpoints from one training trajectory as dependent observations. Report actual loss curves before fitting a law; only fit when the available range and measurements support it. Any new training budget or learning-rate horizon uses a documented configuration and separate outputs, preserving completed runs. Do not silently extend a finished cosine schedule and label the result the original experiment.

## Completion criteria before returning to generation evaluation

- Independently checked next-base loss and a reproducible held-out evaluation panel.
- Learning curves and an explicitly labeled scaling comparison with controlled budgets and practical uncertainty.
- A clear account of agreement or disagreement with the selected published protocol, including architecture/data changes and compute limits.
- Generation/CNN/biological evaluation resumes as a later question: whether better prediction loss corresponds to better generated sequences.

This document registers the next priority and audit scope. It does not claim that the audit or a new loss-scaling sweep has been completed, and it does not launch additional training.

## Initial audit findings, November 4

All five checkpoints passed strict reload, independent weighted-loss agreement, finite active gradients, and evidence of parameter updates between steps 3000 and 3051. On a separate fixed 31-record validation diagnostic, ordinary unweighted full-vocabulary NLL is 1.316861 for 5M and 1.314723 for 100M. Thus case weighting does not explain away the flat scaling. A BF16 future-suffix perturbation check detected small nonzero prefix changes; numerical causality remains unresolved. This is not a clean bill of health for the training recipe. See [audit evidence and limitations](../reports/training-audit-v1/RESULTS.md). Before a larger sweep, register a tiny-set fitting check and matched training/validation measurements with precision and context controls.

## Tiny fitting and precision controls completed, November 4

Fresh 5M and 100M models both fit two training windows to 100% accuracy in 400 updates using the original optimizer and training functions. Fitting persists after strict reload and a float64 FFT control. The 100M model fits faster in the early recorded steps. This rules out a pipeline that cannot learn these windows; it does not validate the full training recipe.

The higher-precision FFT control removes the observed BF16 future-suffix sensitivity for both probe models. Corrected old-checkpoint losses on the fixed validation diagnostic remain nearly flat, 1.316870 versus 1.314757. Evaluation roundoff does not explain that gap. These results resolve the earlier audit's observed numerical symptom on the tested probes; they are not a universal precision guarantee or a training-trajectory comparison. See [complete evidence](../reports/training-checks-v1/RESULTS.md).

Next, register matched training/validation measurements across token budgets and a limited validation-based optimizer comparison. Preserve original runs and explicitly define precision for future training/evaluation. Do not infer a plateau from a declining cosine learning rate or adopt a universal tokens-per-parameter prescription from text-model studies. No larger training sweep has been launched.

## Reference audit, November 4

The formal proposal bibliography in proposal/main.tex already cites Evo and Evo 2. Kaplan, Hoffmann/Chinchilla, Muennighoff and Munsamy are not in that formal bibliography. The first two were already linked in these notes; data-reuse and the newer metagenomic scaling study were added during the current literature check. The proposal text/PDF has not been rewritten by this reference audit.

Kaplan reports empirical power-law trends in text prediction loss. Chinchilla fits a model/data loss surface and studies compute-efficient allocation. The original Evo paper provides the closest direct DNA next-base perplexity/IsoFLOP reproduction target, with more than 300 models across four architectures and model sizes from 6M to 1B. Evo 2 supplies further architecture/context loss-scaling evidence. Munsamy's metagenomic study compares architectures and derives data-quality-aware scaling relations; its conclusions must be read in its own data/training regime. None provides universal coefficients for our adapted small-model/OpenGenome2 setup.

The current continuation experiment increases processed exposure to an existing fixed corpus. It does not independently vary unique DNA corpus size or reproduce the published compute-optimal grid. Muennighoff is especially relevant to interpreting repeated exposure.
