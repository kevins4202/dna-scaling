# Poster & Paper Figures (15 Bare-Bones PNGs)

All 15 figures are bare-bones, 250 DPI PNGs generated reproducibly by [build_poster_figures.py](../../scripts/analysis/build_poster_figures.py) and [build_arch_diagram.py](../../scripts/analysis/build_arch_diagram.py) covering our **42-run pure-cosine scaling grid** on a fixed 12-layer StripedHyena-2 architecture (zero in-plot commentary or footnotes). See [poster-plan.md](../poster-plan.md) for copy-pasteable poster text, captions, and layout, and [paper-plan.md](../paper-plan.md) for the written report outline (which adds `24L` depth, SP, and CompleteP analyses).

---

## `col1_loss_scaling/` — Poster Column 1 / Paper Section 4 *(4 Figures)*

| File | What It Shows | 1–2 Sentence Interpretation |
| :--- | :--- | :--- |
| [00_stripedhyena2_arch.png](col1_loss_scaling/00_stripedhyena2_arch.png) | Bare-bones 12-layer StripedHyena-2 stack + zoomed Pre-Norm block | Shows the 11 Hyena gated-conv layers + 1 FlashAttention-2 RoPE layer and explicitly calls out what is removed vs. replaced relative to a standard Transformer. |
| [01_val_loss_vs_tokens.png](col1_loss_scaling/01_val_loss_vs_tokens.png) | All 42 pure-cosine $\mu$P runs (`5.2M–102.5M × 50M–2B`) | Validation loss drops monotonically across all 42 runs (`1.263 → 1.199`), with model-size separation fanning open **8.6×** from `50M` to `2B` tokens (`3.2 → 27.6` milli-loss). |
| [02_compute_optimal_frontier.png](col1_loss_scaling/02_compute_optimal_frontier.png) | Compute (`6ND` FLOPs) vs. validation loss + lower-envelope Pareto frontier | Each width becomes compute-optimal once tokens clear DNA's local-statistics ceiling (`~1.27`), tracing a smooth Pareto frontier across two orders of magnitude in compute. |
| [03_chinchilla_vs_broken_law.png](col1_loss_scaling/03_chinchilla_vs_broken_law.png) | Out-of-sample extrapolation: Fit `5M–26M` (30 cells) → Test `58M, 103M` (12 held-out cells) | Fitted strictly on `5M–26M`, the 5-parameter Broken Power Law (Caballero et al., 2023) cuts held-out `58M–103M` RMSE **3.2×** (`6.48 → 2.03` milli-loss, `R² = 0.990` vs. `0.897`) and recovers balanced compute allocation ($N_{\text{opt}} \propto C^{0.50}, D_{\text{opt}} \propto C^{0.50}$). |

---

## `col2_four_regimes/` — Poster Column 2 / Paper Section 5 *(6 Figures — All 18 Models)*

| File | What It Shows | 1–2 Sentence Interpretation |
| :--- | :--- | :--- |
| [00_four_regimes_grid_2x2.png](col2_four_regimes/00_four_regimes_grid_2x2.png) | Combined 2×2 centerpiece across all **18 benchmarked models** | Biological realism splits into four distinct scaling regimes as Test NLL improves: early saturation, monotonic loss collapse, sharp sigmoid emergence, and apparent inverse scaling. |
| [01_regime1_early_saturation.png](col2_four_regimes/01_regime1_early_saturation.png) | Regime 1 standalone: `Synonymous vs. Stop AUROC` | Basic bacterial grammar (avoiding premature stop codons) is already solved by `5.2M / 50M` (`0.968–0.977` flat across all 18 models, `R² = 0.03`). |
| [02_regime2_universal_collapse.png](col2_four_regimes/02_regime2_universal_collapse.png) | Regime 2 standalone: `Synonymous vs. Missense (pos 1–2) AUROC` | Protein-coding mutation sensitivity climbs tightly and linearly with Test NLL (`0.432 → 0.521`, `R² = 0.972`). |
| [03_regime3_sigmoid_kosuri.png](col2_four_regimes/03_regime3_sigmoid_kosuri.png) | Regime 3 standalone: `Kosuri Expression (Spearman ρ)` | Gene-expression regulation follows a sharp sigmoid (`R² = 0.919` vs. linear `0.759`) turning on near `Test NLL ≈ 1.23` and reaching `+0.655` at `102.5M @ 2B`. |
| [04_regime4_inverse_scaling.png](col2_four_regimes/04_regime4_inverse_scaling.png) | Regime 4 standalone: `In-Frame 3-bp vs. 1-bp Frameshift AUROC` | AUROC drops smoothly from `0.995 → 0.937` (`Sig R² = 0.976`) because smarter models learn amino-acid constraints and begin penalizing in-frame 3-bp deletions too. |
| [05_codon_pos_nll_decomposition.png](col2_four_regimes/05_codon_pos_nll_decomposition.png) | Annotated ORF NLL at codon positions `1`, `2`, and `3` (wobble) across all 18 models | Amino-acid-determining `Pos 2` NLL drops **2.5× faster** than wobble `Pos 3` NLL (`slope 1.99` vs. `0.80`, `Sig R² = 0.999`), directly explaining why Regime 4 drops. |

---

## `col3_long_range_diagnosis/` — Poster Column 3 / Paper Section 6 *(5 Figures — `5.2M, 26.1M, 102.5M @ 2B`)*

| File | What It Shows | 1–2 Sentence Interpretation |
| :--- | :--- | :--- |
| [01_gc_drift_vs_distance.png](col3_long_range_diagnosis/01_gc_drift_vs_distance.png) | Mean `|GC − Prompt GC|` across `0 → 3.0 kb` (`W1–W6`) vs. Natural DNA | Generated DNA drifts steadily away from host GC, and scaling width **20×** (`5.2M → 102.5M`) fails to stop GC drift (`0.042 → 0.057`). |
| [02_kmer3_jsd_vs_distance.png](col3_long_range_diagnosis/02_kmer3_jsd_vs_distance.png) | `3-mer JSD` across `0 → 3.0 kb` (`W1–W6`) | Local 3-mer divergence persists across distance on all three scales (`~1.2–2.1` mbits). |
| [03_structure_gap_vs_distance.png](col3_long_range_diagnosis/03_structure_gap_vs_distance.png) | 9-feature `Structure Gap Score` across `0 → 3.0 kb` (`W1–W6`) | Composite structural realism deteriorates monotonically from `W1` to `W6` across every width (`102.5M`: `0.107 → 0.179`), showing short-window checks miss multi-kb breakdown. |
| [04_diagnosis_gc_drift.png](col3_long_range_diagnosis/04_diagnosis_gc_drift.png) | 5-condition prefix intervention (`Real 2048/512/128/32` vs. `Gen 2048`): GC drift | Truncating real context doubles GC drift (`~0.039 → ~0.077`), and self-conditioning (`Gen 2048`) degrades GC retention across all three widths. |
| [05_diagnosis_kmer3_jsd.png](col3_long_range_diagnosis/05_diagnosis_kmer3_jsd.png) | 5-condition prefix intervention (`Real 2048/512/128/32` vs. `Gen 2048`): 3-mer JSD | Real prefixes stay low (`0.71–0.92` mbits), whereas `Gen 2048` spikes **2.5–3.2×** (`2.01–2.93` mbits) across all widths—isolating exposure bias as the primary failure mode. |
