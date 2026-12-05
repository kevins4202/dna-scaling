# Poster & Paper Figures (15 Poster PNGs + 6 Paper-Only PNGs)

* **Poster set (`15` bare-bones 250-DPI PNGs):** Generated reproducibly by [build_poster_figures.py](../../scripts/analysis/build_poster_figures.py) and [build_arch_diagram.py](../../scripts/analysis/build_arch_diagram.py) covering our **42-run pure-cosine scaling grid** on a fixed 12-layer StripedHyena-2 architecture. See [poster-plan.md](../poster-plan.md).
* **Paper additions (`6` bare-bones 250-DPI PNGs in `paper_additions/`):** Generated reproducibly by [build_paper_figures.py](../../scripts/analysis/build_paper_figures.py) covering CompleteP ($\alpha=1$) + Bucket-1 width/depth scaling (`12L` & `24L`), SP comparisons, and CIS 6200 Topic 5 exposure-bias interventions (`Best-of-N`, `DPO`, `GRPO`). See [paper-plan.md](../paper-plan.md).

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
| [00_four_regimes_grid_2x2.png](col2_four_regimes/00_four_regimes_grid_2x2.png) | Combined 2×2 centerpiece across all **18 benchmarked models** | Biological realism splits into four distinct scaling regimes as Test NLL improves: early saturation, smooth linear scaling, sharp sigmoid emergence, and apparent inverse scaling. |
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

---

## `paper_additions/` — Written Paper Sections 4, 6 & 7 *(6 Figures — CompleteP, `24L` Depth, Topic 5 Post-Training)*

| File | What It Shows | 1–2 Sentence Interpretation |
| :--- | :--- | :--- |
| [01_completep_lr_transfer_p1_p2.png](paper_additions/01_completep_lr_transfer_p1_p2.png) | CompleteP Phase 1 + Phase 2a LR transfer (`12L 5.2M`, `12L 26.1M`, `24L 24.9M`) vs. `12L SP` | `base_lr = 5e-3` transfers cleanly across 5× width and 2× depth (`≤ 0.23` m-loss regret) and beats tuned `12L SP` by `-2.71` m-loss. |
| [02_completep_vs_mup_sp_2b.png](paper_additions/02_completep_vs_mup_sp_2b.png) | Matched `5M → 100M @ 2B` Val NLL across `12L/24L` Vanilla $\mu$P, CompleteP + Bucket-1, and `24L SP` | CompleteP improves `12L` by up to `-9.2` m-loss (`1.1900`, matching tuned `24L SP` `1.1897`) and `24L` by up to `-18.4` m-loss (`1.1969`), restoring parallel scaling slopes. |
| [03_completep_broken_law_extrap.png](paper_additions/03_completep_broken_law_extrap.png) | CompleteP strict `30`-cell (`5M–26M`) fit → held-out `58M & 103M @ 2B` extrapolation | Broken Power Law cuts held-out CompleteP extrapolation RMSE **7.4×** (`18.43 → 2.48` m-loss, `+2.47 / +2.48` errors). |
| [04_depth_tradeoff_12l_vs_24l_completep.png](paper_additions/04_depth_tradeoff_12l_vs_24l_completep.png) | 2×2 apples-to-apples `12L` vs. `24L` CompleteP (`Test NLL`, `Kosuri`, `W6 GC`, `Gen 2048 JSD`) | Clean depth-vs.-width trade-off: `12L` wins raw Test NLL, while `24L` wins `3.0 kb` GC retention (`L24-w544 = 0.037` flat) and lowers `Gen 2048` JSD at `100M` (`1.79` vs. `2.46`). |
| [05_posttrain_bon_scaling.png](paper_additions/05_posttrain_bon_scaling.png) | Inference-time `Best-of-N` (`N = 1, 2, 4, 8`) under `R_full` vs. `R_gc_only` + `Chunk Best-of-4` | Sequence `Best-of-8` halves GC drift and cuts JSD `44%`, while `Chunk Best-of-4` breaks self-conditioning directly (`W6` GC `4×` lower to `0.015`, `Gen 2048` JSD `>2×` lower to `1.54`). |
| [06_posttrain_method_comparison.png](paper_additions/06_posttrain_method_comparison.png) | 2×2 CIS 6200 Topic 5 head-to-head across 4 individual metrics (`W6 GC`, `Gen 2048 JSD`, `8-mer Rep`, `4-mer Ent`) | `T = 0.90` causes repeat collapse (`2×`) and worse drift; offline `DPO` overfits 3-mers (`6.09` mbits); online `GRPO` stabilizes GC & Structure Gap with zero alignment tax; `Chunk Best-of-4` wins overall. |
