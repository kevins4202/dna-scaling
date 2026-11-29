# Poster & Report Figures (Organized by Column / Section)

All figures are bare-bones, 250 DPI PNGs generated reproducibly by [build_poster_figures.py](../../scripts/analysis/build_poster_figures.py) with zero in-plot commentary or footnotes.

---

## `col1_loss_scaling/` — Poster Column 1 / Report Section 3 *(100% FINAL — No Waiting)*

| File | What It Shows | 1–2 Sentence Conclusion |
| :--- | :--- | :--- |
| [01_val_loss_vs_tokens.png](col1_loss_scaling/01_val_loss_vs_tokens.png) | 42 pure-cosine `12L` $\mu$P runs (`5.2M–102.5M × 50M–2B`) + `24L SP` stars | Validation loss drops monotonically across all 42 `12L` runs (`1.263 → 1.199`), with model-size separation fanning open **8.6×** past `500M` tokens (`3.2 → 27.6 m-nats`). |
| [02_compute_frontier_and_depth.png](col1_loss_scaling/02_compute_frontier_and_depth.png) | `12L` Pareto frontier + all 7 new `24L` $\mu$P 2B models + `24L SP` stars | Doubling depth at matched compute (`24L SP 97M`) shifts the frontier down by `~0.010` nats below `12L 102.5M`, whereas width-only `24L` $\mu$P (`5e-3`) sits above the `12L` frontier. |
| [03_chinchilla_vs_broken_law.png](col1_loss_scaling/03_chinchilla_vs_broken_law.png) | Observed vs. predicted NLL across all 42 cells: Additive Chinchilla (5p) vs. Bottleneck Broken Law (5p) | Replacing additive Chinchilla with a 5-parameter Bottleneck Broken Law cuts 42-cell RMSE **3.5×** (`3.73 → 1.11 m-nats`, `R² = 0.996`) and cuts out-of-sample extrapolation error in half (`7.93 → 3.93 m-nats`). |
| [04_fixed_2b_12l_vs_24l.png](col1_loss_scaling/04_fixed_2b_12l_vs_24l.png) | Matched `5M → 100M` parameter scaling at `2B` tokens (`12L` $\mu$P vs. `24L` $\mu$P vs. `24L SP`) | Both families follow tight power laws in $N$ (`R² ≥ 0.985`), but vanilla width-only $\mu$P scales **40% more slowly** at `24L` (`-0.0131` vs. `-0.0218` nats/decade). |
| [05_24l_500m_lr_check.png](col1_loss_scaling/05_24l_500m_lr_check.png) | `24L` $\mu$P `13.4M` (`w256`) at `500M` tokens across `1.0e-3`, `1.5e-3`, `2.5e-3` vs. `12L` baseline | Lowering `base_lr` from `2.5e-3 → 1.0e-3` makes `24L` $\mu$P monotonically worse (`1.2384 → 1.2431`), confirming that the `24L` $\mu$P NLL gap reflects depth-dependent $\mu$P scaling rather than a simple high-LR error. |

---

## `col2_four_regimes/` — Poster Column 2 / Report Section 4 *(100% FINAL — All 27 Models)*

| File | What It Shows | 1–2 Sentence Conclusion |
| :--- | :--- | :--- |
| [00_four_regimes_grid_2x2.png](col2_four_regimes/00_four_regimes_grid_2x2.png) | Combined 2×2 centerpiece across all **27 models** (`18` `12L` + `7` `24L` $\mu$P + `2` `24L SP`) | Biological realism splits into four distinct scaling behaviors as Test NLL improves, and all 7 new `24L` $\mu$P models fall cleanly onto the exact same four curves. |
| [01_regime1_early_saturation.png](col2_four_regimes/01_regime1_early_saturation.png) | Regime 1 standalone: `Synonymous vs. Stop AUROC` | Basic bacterial grammar (avoiding premature stop codons) is already solved by `5M / 50M` (`~0.97` flat across all 27 models, `R² = 0.007`). |
| [02_regime2_universal_collapse.png](col2_four_regimes/02_regime2_universal_collapse.png) | Regime 2 standalone: `Synonymous vs. Missense (pos 1–2) AUROC` | Protein-coding mutation sensitivity collapses tightly onto a single curve of Test NLL (`R² = 0.951`), with `24L` $\mu$P showing essentially zero offset from `12L` (`mean bias = +0.0004`). |
| [03_regime3_sigmoid_kosuri.png](col2_four_regimes/03_regime3_sigmoid_kosuri.png) | Regime 3 standalone: `Kosuri Expression (Spearman ρ)` | Gene-expression regulation follows a sharp sigmoid (`R² = 0.901` vs. linear `0.580`) turning on near `Test NLL ≈ 1.23`, and wider `12L 102.5M` beats deeper `24L SP 97M` (`+0.655` vs. `+0.622`) despite worse loss. |
| [04_regime4_inverse_scaling.png](col2_four_regimes/04_regime4_inverse_scaling.png) | Regime 4 standalone: `In-Frame 3-bp vs. 1-bp Frameshift AUROC` | AUROC drops smoothly from `0.995 → 0.917` across all 27 models (`Sig R² = 0.970`) because smarter models learn amino-acid constraints and begin penalizing in-frame 3-bp deletions. |
| [05_codon_pos_nll_decomposition.png](col2_four_regimes/05_codon_pos_nll_decomposition.png) | Annotated ORF NLL at codon positions `1`, `2`, and `3` (wobble) across all 27 models | Amino-acid-determining `Pos 2` NLL drops **2.5× faster** than wobble `Pos 3` NLL (`Sig R² = 0.998`), directly explaining why larger models learn real protein constraints and drive Regime 4's drop. |

---

## `col3_long_range_diagnosis/` — Poster Column 3 / Report Section 5 *(Ready Now w/ `24L` $\mu$P `58.5M`; Optional `w704` Swap at `~10:05 PM`)*

| File | What It Shows | 1–2 Sentence Conclusion |
| :--- | :--- | :--- |
| [01_gc_drift_vs_distance.png](col3_long_range_diagnosis/01_gc_drift_vs_distance.png) | Mean `|GC − Prompt GC|` across `0 → 3.0 kb` (`W1–W6`) | All three `12L` models (`5M–103M`) drift steadily away from host GC, whereas both `24L` models (`24L SP 97M` and `24L` $\mu$P `58.5M`) hold GC flat right near natural DNA out to `2.0–2.5 kb`. |
| [02_kmer3_jsd_vs_distance.png](col3_long_range_diagnosis/02_kmer3_jsd_vs_distance.png) | `3-mer JSD` across `0 → 3.0 kb` (`W1–W6`) | Local 3-mer distribution error rises with generated distance on `12L`, while `24L SP 97M` and `24L` $\mu$P `58.5M` maintain consistently lower divergence across `0–2.5 kb`. |
| [03_structure_gap_vs_distance.png](col3_long_range_diagnosis/03_structure_gap_vs_distance.png) | 9-feature `Structure Gap Score` across `0 → 3.0 kb` (`W1–W6`) | Composite structural realism deteriorates from `W1` to `W6` across every model, proving that short `512–1,024 bp` windows miss multi-kilobase generative breakdown. |
| [04_diagnosis_gc_drift.png](col3_long_range_diagnosis/04_diagnosis_gc_drift.png) | 5-condition prefix intervention (`Nat 2048/512/128/32` vs. `Gen 2048`): GC drift | Shortening natural context doubles GC drift (`~0.036 → ~0.075`), and conditioning on `2,048 bp` of generated DNA (`Gen 2048`) degrades GC retention across `12L` models while both `24L` models stay markedly flatter. |
| [05_diagnosis_kmer3_jsd.png](col3_long_range_diagnosis/05_diagnosis_kmer3_jsd.png) | 5-condition prefix intervention (`Nat 2048/512/128/32` vs. `Gen 2048`): 3-mer JSD | Natural prefixes of any length stay near baseline (`~0.5–1.3` mbits), whereas `Gen 2048` spikes sharply on every `12L` model (`2.0–2.9` mbits)—directly isolating exposure bias, which both `24L` models cut by `30–50%`. |
| [06_repeat_control_validation.png](col3_long_range_diagnosis/06_repeat_control_validation.png) | Metric control test: Natural DNA vs. Repeat-Perturbed DNA (`|ΔGC| = 0.0000`) | Injecting synthetic repeats with zero change in base composition spikes `Structure Gap` from `0.000 → 1.416`, validating that our metric catches structural collapse invisible to GC content. |
