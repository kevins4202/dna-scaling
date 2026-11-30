# Poster & Paper Figures (Organized by Column / Section)

All 15 figures are bare-bones, 250 DPI PNGs generated reproducibly by [build_poster_figures.py](../../scripts/analysis/build_poster_figures.py) with zero in-plot commentary or footnotes. See [poster-plan.md](../poster-plan.md) for full poster text, captions, and layout, and [paper-plan.md](../paper-plan.md) for the written report outline.

---

## `col1_loss_scaling/` — Poster Column 1 / Paper Section 4 *(100% FINAL)*

| File | What It Shows | 1–2 Sentence Interpretation |
| :--- | :--- | :--- |
| [01_val_loss_vs_tokens.png](col1_loss_scaling/01_val_loss_vs_tokens.png) | 42 pure-cosine `12L` $\mu$P runs (`5.2M–102.5M × 50M–2B`) + `24L SP 97.4M` star | Validation loss drops monotonically across all 42 `12L` runs (`1.263 → 1.199`), with model-size separation fanning open **8.6×** past `500M` tokens (`3.2 → 27.6` milli-loss). |
| [02_compute_frontier_and_depth.png](col1_loss_scaling/02_compute_frontier_and_depth.png) | `12L` Pareto frontier + all 7 `24L` $\mu$P `2B` models + `24L SP 97.4M` star | Doubling depth at matched compute (`24L SP 97.4M`) shifts the frontier down by `0.0095` NLL below `12L 102.5M`, whereas width-only `24L` $\mu$P (`5e-3`) sits above the `12L` frontier. |
| [03_chinchilla_vs_broken_law.png](col1_loss_scaling/03_chinchilla_vs_broken_law.png) | Observed vs. predicted NLL across all 42 cells: Additive Chinchilla (5p) vs. Bottleneck Broken Law (5p) | Replacing additive Chinchilla with a 5-parameter Bottleneck Broken Law cuts 42-cell RMSE **3.4×** (`3.78 → 1.11` milli-loss, `R² = 0.996`) and halves out-of-sample extrapolation error (`7.93 → 3.93` milli-loss). |
| [04_fixed_2b_12l_vs_24l.png](col1_loss_scaling/04_fixed_2b_12l_vs_24l.png) | Matched `5M → 100M` parameter scaling at `2B` tokens (`12L` $\mu$P vs. `24L` $\mu$P vs. `24L SP`) | Both families follow tight power laws in $N$ (`R² ≥ 0.985`), but vanilla width-only $\mu$P scales **40% more slowly** at `24L` (`-0.0131` vs. `-0.0218` loss/decade). |

---

## `col2_four_regimes/` — Poster Column 2 / Paper Section 5 *(100% FINAL — All 26 Models)*

| File | What It Shows | 1–2 Sentence Interpretation |
| :--- | :--- | :--- |
| [00_four_regimes_grid_2x2.png](col2_four_regimes/00_four_regimes_grid_2x2.png) | Combined 2×2 centerpiece across all **26 models** (`18` `12L` + `7` `24L` $\mu$P + `1` `24L SP 97.4M`) | Biological realism splits into four distinct scaling behaviors as Test NLL improves, and all 7 `24L` $\mu$P models fall cleanly onto the exact same four curves. |
| [01_regime1_early_saturation.png](col2_four_regimes/01_regime1_early_saturation.png) | Regime 1 standalone: `Synonymous vs. Stop AUROC` | Basic bacterial grammar (avoiding premature stop codons) is already solved by `5M / 50M` (`~0.97` flat across all 26 models, `R² = 0.03`). |
| [02_regime2_universal_collapse.png](col2_four_regimes/02_regime2_universal_collapse.png) | Regime 2 standalone: `Synonymous vs. Missense (pos 1–2) AUROC` | Protein-coding mutation sensitivity collapses tightly onto a single curve of Test NLL (`R² = 0.976`), with `24L` $\mu$P showing essentially zero offset from `12L` (`mean bias = +0.0004`). |
| [03_regime3_sigmoid_kosuri.png](col2_four_regimes/03_regime3_sigmoid_kosuri.png) | Regime 3 standalone: `Kosuri Expression (Spearman ρ)` | Gene-expression regulation follows a sharp sigmoid (`R² = 0.919` vs. linear `0.759`) turning on near `Test NLL ≈ 1.23`, and wider `12L 102.5M` beats deeper `24L SP 97.4M` (`+0.655` vs. `+0.622`) despite worse loss. |
| [04_regime4_inverse_scaling.png](col2_four_regimes/04_regime4_inverse_scaling.png) | Regime 4 standalone: `In-Frame 3-bp vs. 1-bp Frameshift AUROC` | AUROC drops smoothly from `0.995 → 0.917` across all 26 models (`Sig R² = 0.976`) because smarter models learn amino-acid constraints and begin penalizing in-frame 3-bp deletions. |
| [05_codon_pos_nll_decomposition.png](col2_four_regimes/05_codon_pos_nll_decomposition.png) | Annotated ORF NLL at codon positions `1`, `2`, and `3` (wobble) across all 26 models | Amino-acid-determining `Pos 2` NLL drops **2.5× faster** than wobble `Pos 3` NLL (`Sig R² = 0.999`), directly explaining why larger models learn real protein constraints and drive Regime 4's drop. |

---

## `col3_long_range_diagnosis/` — Poster Column 3 / Paper Section 6 *(100% FINAL)*

| File | What It Shows | 1–2 Sentence Interpretation |
| :--- | :--- | :--- |
| [01_gc_drift_vs_distance.png](col3_long_range_diagnosis/01_gc_drift_vs_distance.png) | Mean `|GC − Prompt GC|` across `0 → 3.0 kb` (`W1–W6`) | All `12L` models and overheated `24L` $\mu$P `97.4M` drift steadily away from host GC (`0.041 → 0.068`), whereas properly tuned `24L SP 97.4M` holds GC flat right near natural DNA out to `2.0 kb`. |
| [02_kmer3_jsd_vs_distance.png](col3_long_range_diagnosis/02_kmer3_jsd_vs_distance.png) | `3-mer JSD` across `0 → 3.0 kb` (`W1–W6`) | Local 3-mer divergence worsens with distance—climbing sharply on `24L` $\mu$P `97.4M` (`1.54 → 4.68` mbits)—while tuned `24L SP 97.4M` stays lowest across `0–2.5 kb`. |
| [03_structure_gap_vs_distance.png](col3_long_range_diagnosis/03_structure_gap_vs_distance.png) | 9-feature `Structure Gap Score` across `0 → 3.0 kb` (`W1–W6`) | Composite structural realism deteriorates monotonically from `W1` to `W6` across every model (`24L` $\mu$P `97.4M`: `0.095 → 0.219`), proving short `512–1,024 bp` windows miss multi-kilobase breakdown. |
| [04_diagnosis_gc_drift.png](col3_long_range_diagnosis/04_diagnosis_gc_drift.png) | 5-condition prefix intervention (`Nat 2048/512/128/32` vs. `Gen 2048`): GC drift | Shortening natural context doubles GC drift (`~0.038 → ~0.075`) across all models, and conditioning on `2,048 bp` of generated DNA (`Gen 2048`) worsens GC retention across every model except tuned `24L SP 97.4M`. |
| [05_diagnosis_kmer3_jsd.png](col3_long_range_diagnosis/05_diagnosis_kmer3_jsd.png) | 5-condition prefix intervention (`Nat 2048/512/128/32` vs. `Gen 2048`): 3-mer JSD | Natural prefixes stay low (`0.71–1.10` mbits), whereas `Gen 2048` spikes sharply on every model (`2.01–3.87` mbits; `3.5×` jump on `24L` $\mu$P `97.4M`)—directly isolating exposure bias, with tuned `24L SP 97.4M` cutting the spike lowest (`1.44` mbits). |
