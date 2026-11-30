# Paper Plan: Scaling Laws for Biological Realism in DNA Language Models

> **Target:** Final Written Course Paper / Report (due in ~2 weeks).  
> **Key Difference from the Poster:** The [Poster Plan](poster-plan.md) is 100% finalized and shippable today using our completed `50`-model archive (`42` `12L` $\mu$P + `7` `24L` $\mu$P + `24L SP 97.4M`). This **Paper Plan** preserves all three core findings and adds **Result 4 (Section 6)**: our controlled parameterization diagnosis showing *why* width-only $\mu$P underperforms at `24L` in StripedHyena-2 and how **CompleteP ($\alpha = 1$) + Bucket-1 Hyena-Filter scaling** restores clean depth+width transfer.

---

## Working Title & Abstract Outline

**Title:** *Scaling Laws for Biological Realism in Prokaryotic DNA Language Models: Four Capability Regimes, Exposure-Bias Drift, and Depth-Aware Parameterization*

**Abstract (4-Beat Arc):**
1. **Question:** Does minimizing next-token DNA cross-entropy uniformly buy biological realism across variant scoring, gene regulation, and multi-kilobase generation?
2. **Controlled Empirical Suite:** 42 pure-cosine `12L` StripedHyena-2 models (`5.2M–102.5M` × `50M–2B` tokens) plus matched `24L` depth ladders (`5.4M–97.4M` `@ 2B`) evaluated on five white-box biological suites.
3. **Three Core Biological Findings:** (a) Loss follows a 5-parameter Broken Neural Scaling Law (Caballero et al., 2023; `RMSE = 1.11` milli-loss, `R² = 0.996`) with a `~0.010` NLL depth advantage; (b) downstream biology splits into **four distinct scaling regimes** with explicit width-vs.-depth decoupling (`12L 102.5M` beats `24L SP 97.4M` on `Kosuri` despite worse loss); (c) multi-kilobase generation degrades mainly from **exposure bias** (`2.0–3.5×` worse than natural prefixes), which widening `12L` fails to solve.
4. **Parameterization Finding (Paper Addition):** Naive width-only $\mu$P breaks at `24L` in hybrid Hyena architectures by overheating channelwise conv/modal filters (`4.4:1` Filter:Matrix LR ratio) and double-shrinking residual init; **CompleteP ($\alpha = 1$) + Bucket-1 Hyena-filter scaling** eliminates this failure with zero extra hyperparameters.

---

## Section-by-Section Paper Blueprint

### Section 1. Introduction
* **Gap in the Literature:** Prior genomic LM scaling studies (Evo, Evo 2, Nucleotide Transformer) emphasize validation perplexity or black-box downstream fine-tuning; little is known about how *intrinsic, zero-shot* biological realism scales with parameters, tokens, depth, and generation length.
* **Why White-Box Benchmarks:** Avoids brittle black-box probes (e.g., CNN classifiers) and composition-only checks (`GC%`), isolating exact biological mechanisms (codon wobble, frameshifts, promoter+RBS activity, repeat collapse, exposure bias).
* **Summary of Contributions** (4 bullet points mirroring the Abstract).

---

### Section 2. Background & Plain-English Biological Primer
* Compact table defining prokaryotic genome density, codon positions (`Pos 1/2/3`), synonymous vs. missense vs. nonsense mutations, in-frame vs. frameshift indels, promoters/RBS (`Kosuri`), GC/3-mer divergence, and exposure bias.
* Brief architectural summary of **StripedHyena-2** (Evo 2's hybrid `hyena_se` / `hyena_mr` / `hyena` implicit-modal / `flash_v2` stack) and why sub-quadratic long-context operators make prokaryotic multi-kilobase modeling tractable.

---

### Section 3. Experimental Methodology & Five White-Box Evaluation Suites
1. **Frozen GTDB Dataset & Splits:** Genome-disjoint train / `512`-genome validation / `512`-genome test splits (`4,096 bp` windows, byte-level `CharLevelTokenizer`, `32,768` tokens/step, `seed = 6200`).
2. **Training Protocols:**
   * `12L` Main Grid (`42` pure-cosine runs, `5.2M–102.5M` × `50M–2B`, official $\mu$P `base_lr = 3e-3`).
   * `24L` Depth Ladder (`7` vanilla width-only $\mu$P runs `5.4M–97.4M @ 2B`, `base_lr = 5e-3`, plus `500M` LR-horizon check).
   * `24L SP` Reference (`97.4M @ 2B`, full 4-LR U-curve confirming interior optimum `lr = 1e-3`).
   * **CompleteP ($\alpha=1$) + Bucket-1 Redo Series** *(in progress — see Section 6)*.
   * External anchor: `Evo2-7B base` (`6.48B` params, `val NLL = 0.8434`).
3. **Five White-Box Biological Suites:**
   * *Suite 1:* Held-out GTDB Test NLL (genome-macro).
   * *Suite 2:* Annotated ORF codon-position NLL (`Pos 1, 2, 3`) and zero-shot coding variant AUROCs (`syn/stop`, `syn/mis12`, `syn/mis3`, `3bp/FS1`).
   * *Suite 3:* Regulatory expression prediction (`Kosuri` promoter×RBS combinatorial library, plus `Urtecho`, `LaFleur`, `Hossain`, `Yu` controls).
   * *Suite 4:* Multi-kilobase generation (`512 bp` prompt → `3,072 bp` continuation, `6` distance bins `W1–W6`, 9-feature **Structure Gap Score** + repeat-perturbation control validation).
   * *Suite 5:* 5-condition causal prefix intervention at `[2048:2560]` (`Nat 2048, 512, 128, 32` vs. `Gen 2048`).
4. **Reproducibility & Verification Gates:** Byte-identical `canonical-zero` checkpoints, SHA-256 protocol manifests, forward-contract unit tests (`0.0` error), and strict `< 1e-6` reload replay on every completed model.

---

### Section 4. Result 1 — Loss Scaling Frontier & Broken Neural Scaling Law (Caballero et al., 2023)
* **Figures:**
  * [01_val_loss_vs_tokens.png](figures/col1_loss_scaling/01_val_loss_vs_tokens.png) — 42-cell pure-cosine `12L` curves (`1.263 → 1.199`, `8.6×` width-gap expansion from `50M → 2B`).
  * [03_chinchilla_vs_broken_law.png](figures/col1_loss_scaling/03_chinchilla_vs_broken_law.png) — Additive Chinchilla (`RMSE = 3.78`, `R² = 0.951`, $\beta$ pinned at `0.02`) vs. 5-parameter Broken Power Law (Caballero et al., 2023; `RMSE = 1.11`, `R² = 0.996`, held-out 17-cell extrap error halved `7.93 → 3.93`, $\alpha = 0.450, \beta = 0.567 \Rightarrow N_{\text{opt}} \propto C^{0.56}, D_{\text{opt}} \propto C^{0.44}$).
  * [02_compute_optimal_frontier.png](figures/col1_loss_scaling/02_compute_optimal_frontier.png) — `12L` compute-optimal frontier (plus paper-only `24L` depth comparison figure once CompleteP + SP runs finish).
* **Table:** Full 42-cell validation NLL matrix + Additive Chinchilla vs. Broken Power Law parameter fits, held-out `57.8M / 102.5M / 2B` extrapolation table, and `Evo2-7B` (`6.48B`) sanity check (from [summary.json](../reports/archive/scaling-law-refit-v1/summary.json)).

---

### Section 5. Result 2 — Two-Stage Scaling: Four Biological Regimes & Width/Depth Decoupling
* **Figures (Ready):**
  * [00_four_regimes_grid_2x2.png](figures/col2_four_regimes/00_four_regimes_grid_2x2.png) — 2×2 centerpiece across all 26 models (plus standalone panels `01..04` for appendix if needed).
  * [05_codon_pos_nll_decomposition.png](figures/col2_four_regimes/05_codon_pos_nll_decomposition.png) — `Pos 2` NLL drops `2.5×` faster than wobble `Pos 3` (`slope 1.99` vs. `0.80`, `Sig R² = 0.999`), explaining Regime 4 (`3bp/FS1` drop from `0.995 → 0.917`).
* **Key Quantitative Points:**
  * Regime 1 (`syn/stop`, `p3_excess`, `kmer4_ent`): early saturation by `5M / 50M`.
  * Regime 2 (`pos2_nll`, `syn/mis12`, `syn/mis3`): universal loss collapse (`R² = 0.976–0.999`, `24L` bias `+0.0004`).
  * Regime 3 (`Kosuri ρ`): sharp logistic emergence (`R² = 0.919` vs. linear `0.759`, inflection `L_c ≈ 1.232`) AND **architecture decoupling** (`12L 102.5M` `+0.6545` > `24L SP 97.4M` `+0.6218` despite `9.4` milli-loss worse Test NLL).
  * Regime 4 (`3bp/FS1` + non-coding/promoter negative-control datasets `LaFleur`, `Hossain`, `Urtecho`, `Yu`): principled explanation of why apparent inverse scaling reflects real amino-acid sensitivity rather than grammar failure.
* **Table:** Full 26-model Stage-2 benchmark table + linear vs. 4-parameter logistic fit table (`R²`, RMSE, `L_c`, out-of-sample `24L SP` predictions).

---

### Section 6. Result 3 — Long-Range Generation Degradation & Exposure-Bias Diagnosis
* **Metric Control Table:** Repeat-perturbation control (`|ΔGC| = 0.0000`, Structure Gap `0.000 → 1.416`).
* **Figures (Ready):**
  * [01_gc_drift_vs_distance.png](figures/col3_long_range_diagnosis/01_gc_drift_vs_distance.png), [02_kmer3_jsd_vs_distance.png](figures/col3_long_range_diagnosis/02_kmer3_jsd_vs_distance.png), [03_structure_gap_vs_distance.png](figures/col3_long_range_diagnosis/03_structure_gap_vs_distance.png) — Distance deterioration (`W1–W6`: `0 → 3.0 kb`).
  * [04_diagnosis_gc_drift.png](figures/col3_long_range_diagnosis/04_diagnosis_gc_drift.png) and [05_diagnosis_kmer3_jsd.png](figures/col3_long_range_diagnosis/05_diagnosis_kmer3_jsd.png) — 5-condition prefix intervention isolating context forgetting vs. exposure bias.
* **Key Quantitative Points:**
  * Widening `12L` (`5.2M → 102.5M`) improves teacher-forced `Nat 2048` (`0.085 → 0.067`) without fixing `Gen 2048` (`0.163 → 0.167`; `2.5×` drift ratio).
  * Tuned `24L SP 97.4M` holds GC flat to `2.0 kb` and achieves the lowest `Gen 2048` Structure Gap (`0.125`) and 3-mer JSD (`1.44` mbits), whereas overheated `24L` $\mu$P `97.4M` suffers the worst self-conditioning blowup (`3.87` mbits, `3.2×` gap ratio).

---

### Section 7. Result 4 *(Paper-Only Addition)* — Why Vanilla $\mu$P Fails at `24L` Hyena & CompleteP ($\alpha=1$) + Bucket-1 Fix
> **Status:** Experiments actively running on `vivace` (target completion: ~4–5 days, well ahead of the 2-week paper deadline).

* **Part A — Diagnosing the Vanilla $\mu$P Failure at `24L` (Already Verified):**
  * Paper-only figure comparing matched `5M → 100M @ 2B` slopes (`24L` vanilla $\mu$P scales 40% slower in $N$ than `12L`, trailing `24L SP` by `25.6` milli-loss at `97.4M`).
  * Root cause: (1) Microsoft `MuAdam` classifies `274` channelwise Hyena conv/modal filter tensors as `ninf = 1` (Bucket 2, unscaled `base_lr = 5e-3`), creating a **`4.4 : 1` Filter-to-Matrix LR ratio** at `24L w704` (confirmed by `24L SP`'s `lr = 3e-3` cliff of `+29.2` milli-loss and `24L` $\mu$P's `Gen 2048` JSD blowup); (2) Savanna's native `1/L` `wang_init` shrinks `24L` residual projections without depth-aware residual/LR scaling; (3) unscaled `adam_eps` fails to track `1/(m_d m_L)` hidden gradients.
* **Part B — CompleteP ($\alpha = 1$) + Bucket-1 Hyena-Filter Adaptation (Zero Extra Hyperparameters):**
  * Anchor single base model `12L w224` ($L_0 = 12, d_0 = 224$, $m_L = L/12, m_d = d/224, \alpha = 1.0$).
  * Explicit $1/m_L$ residual branch scaling hooks + `12L`-anchored init stds scaled only by $1/\sqrt{m_d}$ + per-group `adam_eps` (`1/(m_d m_L)` hidden, `1/m_d` emb/unemb) + **move all Hyena filters into Bucket 1b (`lr = base_lr / m_d`, `wd = 0.0`)** so Filter LR : Matrix LR stays `1 : 1` across every width and depth.
* **Part C — Experimental Validation Plan (New Figures to Add for Final Paper):**
  1. **Coordinate Check (`COMPLETE` — [summary.json](../reports/gtdb-completep-coordcheck/summary.json)):** `0.00e+00` forward & backward residual-hook error across 6 models (`12L w224–1024`, `24L w224–704`); `step10 logits` invariant (`3.11–3.70`) across 20× params and 2× depth.
  2. **Phase 1 Base LR Sweep (`gtdb-completep-p1-lr-v1`, `12L w224 @ 250M`, 4/5 complete):** Clean interior U-curve optimum at **`base_lr = 5.0e-3`** (`1.24432` vs. `1.24469` at `3e-3`, `1.24521` at `8e-3`, `1.24560` at `2e-3`).
  3. **Phase 2a Width + Depth Transfer Gate (`gtdb-completep-p2-xfer-v1`, running now):** Aligned `{2e-3, 3e-3, 5e-3, 8e-3}` U-curves on `12L w512` (`26.1M`) and `24L w352` (`24.9M`) at `250M` tokens → *New Paper Figure: 3-curve aligned LR transfer across width AND depth*.
  4. **Phase 2b `~100M / 2B` Acid Test (`gtdb-completep-p2-acid-v1`):** Zero-shot transfer to `12L w1024 @ 2B` and `24L w704 @ 2B` — tests whether `24L CompleteP w704` closes the `1.2153 → ≤ 1.190` loss gap AND restores `Gen 2048` long-range realism.
  5. **Phase 3 Matched `12L` & `24L` CompleteP `2B` Ladders (if Phase 2b passes):** Clean apples-to-apples `5M → 100M` depth comparison under one unified parameterization + full 5-suite biological re-evaluation (verifying whether the `Kosuri` width-beats-depth advantage and `24L` long-range advantage hold cleanly once parameterization is controlled!).

---

### Section 8. Discussion, Practical Playbook & Limitations
* **Two-Stage Scaling Playbook** (`Compute → Loss → Capability` decision table across all 4 biological regimes + long-range synthesis).
* **Why Hybrid Hyena + Attention Behaves This Way:** Short/medium convs + wide MLP channels drive local regulatory motif combinations (`Kosuri`), whereas deeper stacks of long implicit-modal Hyena + attention layers preserve global `2 kb` compositional state.
* **Limitations & Future Work:** Single seed per cell (uncertainty quantified via locus bootstrap CIs), unmodified `T = 1.0` sampling (measures intrinsic distribution), sub-billion parameter regime (`5M–103M`), and exposure-bias decoding/post-training mitigations (e.g., scheduled sampling, contrastive/CFG decoding, RLHF/DPO for biological realism).
