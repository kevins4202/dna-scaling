# Released Evo 2 7B on fixed GTDB validation

| Metric | Result |
|---|---:|
| Genome macro next-base NLL (nats, lower is better) | 0.843361045 |
| Token-weighted next-base NLL | 0.843361045 |
| Perplexity | 2.324165 |
| Next-base accuracy | 63.166620% |
| Validation genomes | 512 |
| Windows | 4,096 |
| Scored next-base targets | 16,773,120 |

Exact fixed GTDB validation windows used by the smaller models; full 512-token vocabulary, no ACGT renormalization, ordinary unweighted CE, context 4096, batch 1, no BOS/cache. Native BF16 parameter policies, reference long FFT64, and direct causal FP64 128-tap medium convolution (same weights and native output dtype); the rejected FFT-medium path failed the unchanged causality check. Preflight and completion probes passed. Independent CE and fresh-load replay checks passed. The test split was not evaluated.

This is an external pretrained reference with a different training history and budget. Its pretraining may contain these genomes; this is not guaranteed heldout for 7B or a controlled size-only scaling comparison.
