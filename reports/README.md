# Project Reports & Figures

All human-readable reports, benchmark summaries, and figures live directly in this folder. Machine-readable `.json` protocol receipts, raw per-experiment outputs, and retired legacy experiments are preserved in [`archive/`](archive/).

## Main Reports (PDF)
- **[`project-report-5m-26m.pdf`](project-report-5m-26m.pdf)** — **Complete 8-page poster companion & results report** covering the controlled `5.2M–26.1M` official-$\mu$P StripedHyena 2 grid (`50M–2B` tokens), all 4 zero-shot biological benchmark suites, plain-English biology glossary, and a separate cross-walked comparison against pre-$\mu$P 24-layer models (`100M @ 2B`, `250M @ 1.25B`).
- **[`chinchilla-scaling-audit.pdf`](chinchilla-scaling-audit.pdf)** — **5-page technical deep dive** into the `5×5` Chinchilla power-law fit, holdout accuracy, profile-likelihood ridge, bootstrap uncertainty, and why exponents are unidentifiable in the pre-breakout regime.

## Markdown Benchmark Summaries
- **[`regulatory-benchmarks.md`](regulatory-benchmarks.md)** — Zero-shot regulatory expression & promoter Spearman correlations (`Kosuri`, `LaFleur`, `Urtecho`, `Hossain`, `Yu`, 0 leaks on full 2B overlap screen).
- **[`bio-benchmarks.md`](bio-benchmarks.md)** — Zero-shot genetic-code mutations, 3-bp codon periodicity, untouched GTDB 512-genome Test NLL, and non-CNN free-generation biological structure.
- **[`chinchilla-audit.md`](chinchilla-audit.md)** — `5×5` Chinchilla scaling-law fit & robustness summary.

## Figures & Source
- **[`figures/`](figures/)** — All high-resolution publication figures (`fig1`–`fig5` from the main report, Chinchilla diagnostics, and biological benchmark scaling curves).
- **[`source/`](source/)** — LaTeX `.tex` source files for both PDFs.
- **[`archive/`](archive/)** — Archived raw machine JSON receipts, protocol manifests, $\mu$P debugging audits, and retired October OpenGenome2/CNN runs.
