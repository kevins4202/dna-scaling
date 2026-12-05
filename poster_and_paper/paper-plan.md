# Paper Plan: Scaling Laws for Biological Realism in DNA Language Models

> **Status:** **100% EXPERIMENTS COMPLETE — READY TO WRITE!** Every single experiment across all 5 core results (including the `42`-run `12L` vanilla $\mu$P grid, the `32`-run `12L` CompleteP + Bucket-1 grid, the `5`-width `24L` CompleteP ladder, `12L`/`24L` SP references, all `5` white-box biological suites on every CompleteP checkpoint, and the full **CIS 6200 Topic 5** inference-time `Best-of-N` + `DPO` + `GRPO` exposure-bias study) is **verified complete (`0.0` reload diff)** with finalized 250-DPI figures in [figures/](figures/).

---

## Working Title & Abstract Outline

**Title:** *Scaling Laws for Biological Realism in Prokaryotic DNA Language Models: Four Capability Regimes, Depth-Aware Parameterization, and Exposure-Bias Interventions*

**Abstract (5-Beat Arc):**
1. **Question:** Does minimizing next-token DNA cross-entropy uniformly buy biological realism across variant scoring, gene regulation, and multi-kilobase DNA synthesis — and what actually fixes multi-kilobase degradation?
2. **Controlled Empirical Suite:** `42` pure-cosine `12L` vanilla $\mu$P runs (`5.2M–102.5M × 50M–2B`), `32` `12L` **CompleteP ($\alpha=1$) + Bucket-1 Hyena-filter** runs (`5.2M–102.5M`), matched `24L` ladders (`5.4M–97.4M @ 2B`), and `12L/24L SP` references — evaluated zero-shot across five white-box biological suites.
3. **Scaling Laws & Four Biological Regimes:** Additive Chinchilla fails out-of-sample near DNA's 4-letter local-statistics ceiling (`~1.28`), whereas a 5-parameter **Broken Power Law (Caballero et al., 2023)** cuts held-out extrapolation RMSE **`3.2×`** on vanilla $\mu$P (`6.48 → 2.03` m-loss) and **`7.4×`** on CompleteP (`18.43 → 2.48` m-loss). Downstream biology splits into **four distinct regimes** (early saturation, smooth linear scaling, sharp sigmoid emergence past `Test NLL ≈ 1.23`, and apparent inverse scaling driven by `Pos 2` amino-acid learning).
4. **Depth-Aware Parameterization (CompleteP + Bucket-1):** Naive width-only $\mu$P breaks at `24L` in StripedHyena-2 by overheating channelwise Hyena filters (`4.4:1` Filter:Matrix LR ratio). Moving all Hyena filters into Bucket-1b (`1:1` ratio) under CompleteP ($\alpha=1$) improves `12L 102.5M` by **`-9.2` m-loss** (`1.1992 → 1.1900`, matching tuned `24L SP` `1.1897` with half the layers), improves `24L 97.4M` by **`-18.4` m-loss** (`1.2153 → 1.1969`), and reveals a clean depth trade-off: `12L` wins raw NLL while `24L` wins multi-kilobase generation (`Gen 2048` JSD `1.79` vs. `2.46` mbits; `L24-w544` holds GC flat `0.0365 → 0.0370` out to `3.0 kb`).
5. **Closing the Loop on Exposure Bias (CIS 6200 Topic 5):** Our 5-prefix intervention isolates **exposure bias** (`2.5–3.2×` `Gen 2048` JSD spike) over context forgetting. Testing inference-time and RL interventions head-to-head on `12L` CompleteP `102.5M` proves: naive sharpening (`T = 0.90`) **backfires** (`2×` repeat collapse, JSD `2.46 → 4.27`); offline **`DPO`** overfits 3-mer distributions (`Gen 2048` `6.09` mbits); online **`GRPO`** (`kl = 1.4e-4`) cuts `W6` GC drift (`0.054 → 0.047`) and achieves our best `Gen 2048` Structure Gap (`0.089`) with zero alignment tax (`Test NLL 1.1855`); and **chunk-level `Best-of-4`** directly breaks the exposure-bias feedback loop, slashing `W6` GC drift **`4×`** (`0.062 → 0.015`) and `Gen 2048` JSD **`>2×`** (`3.22 → 1.54`) with exact natural entropy (`7.235`) and zero repeat collapse.

---

## Section-by-Section Paper Blueprint

### Section 1. Introduction
* Gap in genomic LM scaling (perplexity / black-box fine-tuning vs. intrinsic white-box biological fidelity).
* Evolution of our realism metric: why our initial frozen CNN detector ([evo7b-baseline/SUMMARY.md](../reports/archive/evo7b-baseline/SUMMARY.md)) lacked sensitivity across `5M → 100M` (`0.684` vs. `0.685`), motivating our validated white-box multi-feature + causal prefix-intervention suite.
* Summary of 5 contributions mirroring the Abstract.

---

### Section 2. Background & Plain-English Biological Primer
* StripedHyena-2 architecture ([00_stripedhyena2_arch.png](figures/col1_loss_scaling/00_stripedhyena2_arch.png)): 11 Hyena gated-convolution layers (`SE` 7-bp, `MR` 128-bp, `LI` 4,096-bp modal) + 1 FlashAttention-2 RoPE layer per 12-layer block, Short-Hyena MLPs, Pre-RMSNorm, tied readout.
* Compact bio-to-ML glossary: prokaryotic gene density (`~85–90%` coding), codons (`Pos 1 / 2 / 3` wobble), synonymous vs. missense vs. stop mutations, `3-bp` vs. `1-bp` frameshift deletions, promoter + RBS switches (`Kosuri`), species GC%, 3-mer JSD, and exposure bias.

---

### Section 3. Experimental Methodology & Five White-Box Evaluation Suites
1. **Frozen GTDB v220 Corpus:** Genome-disjoint split (`25,359` train / `1,409` val / `1,409` test assemblies); deterministic `(kingdom, phylum)`-stratified frozen `512`-genome validation (`484` Bacteria, `28` Archaea) and untouched `512`-genome test panels (`4,096` windows = `16.8M` tokens each). Byte-level `CharLevelTokenizer`, `4,096 bp` context, `32,768` tokens/step, `seed = 6200`, byte-identical step-0 checkpoints, strict `< 1e-6` native reload replay (`0.0` achieved across all CompleteP runs).
2. **Training Series:**
   * `12L` Vanilla $\mu$P Grid (`42` pure-cosine runs, `5.2M–102.5M × 50M–2B`, `base_lr = 3e-3`).
   * `12L` CompleteP ($\alpha=1$) + Bucket-1 Grid (`32` runs: `30`-cell `5.2M–26.1M × 50M–2B` fit grid + held-out `57.8M & 102.5M @ 2B`, `base_lr = 5e-3`).
   * `24L` Depth Ladders (`7` vanilla $\mu$P `5.4M–97.4M @ 2B`, `5` CompleteP `5.4M–97.4M @ 2B`, and tuned `24L SP 97.4M @ 2B` at `lr = 1e-3`) + direct `12L SP w512 @ 250M` 4-LR benchmark.
   * External floor anchor: `Evo2-7B` (`6.48B` params, `d = 4096`, `32L`, `val NLL = 0.8434`).
3. **Five White-Box Suites:** (1) Untouched GTDB Test NLL; (2) `256`-gene Coding Mutations (`Syn/Stop`, `Syn/Mis12`, `Syn/Mis3`, `3bp/FS1`) + `Pos 1/2/3` ORF loss; (3) Regulatory Expression (`Kosuri` $n=11,696$, plus `LaFleur`, `Urtecho`, `Hossain`, `Yu` negative controls); (4) `0 → 3.0 kb` Free Generation (`64` genomes, individual structural features + repeat-perturbation control); (5) 5-Prefix Causal Exposure-Bias Intervention (`Real 2048/512/128/32` vs. `Gen 2048`).

---

### Section 4. Result 1 — Loss Scaling Frontier & Broken Power Law
* **Figures:**
  * [01_val_loss_vs_tokens.png](figures/col1_loss_scaling/01_val_loss_vs_tokens.png) & [02_compute_optimal_frontier.png](figures/col1_loss_scaling/02_compute_optimal_frontier.png) — 42-run curves (`8.6×` width-gap fan-out from `50M → 2B`) and Pareto frontier.
  * [03_chinchilla_vs_broken_law.png](figures/col1_loss_scaling/03_chinchilla_vs_broken_law.png) — Vanilla $\mu$P strict `30 → 12` extrapolation (`Chinchilla RMSE 6.48` vs. `Broken Power Law 2.03` m-loss, **`3.2×` better**, $N_{\text{opt}} \propto C^{0.50}, D_{\text{opt}} \propto C^{0.50}$).
  * [03_completep_broken_law_extrap.png](figures/paper_additions/03_completep_broken_law_extrap.png) — **CompleteP strict `30 → 2` extrapolation** ([summary.json](../reports/completep-scaling-audit-v1/summary.json)):
    * **Additive Chinchilla (5p):** `E → 0`, $\beta \to 0.011$, `train30 RMSE = 2.78` m-loss, misses held-out `57.8M @ 2B` by **`+15.65`** and `102.5M @ 2B` by **`+20.85` m-loss (`RMSE = 18.43` m-loss)**.
    * **Broken Power Law (5p, `E = 0.8434`):** $L_{\text{hi}} = 1.278$, `train30 RMSE = 1.37` m-loss (`R² = 0.9934`), hits held-out `57.8M @ 2B` (`+2.47`) and `102.5M @ 2B` (`+2.48`) — **`RMSE = 2.48` m-loss (`7.4×` more accurate!)**, with $\alpha = 0.335, \beta = 0.597 \Rightarrow N_{\text{opt}} \propto C^{0.64}, D_{\text{opt}} \propto C^{0.36}$.

---

### Section 5. Result 2 — Four Biological Scaling Regimes & Mechanism Proof
* **Figures:**
  * [00_four_regimes_grid_2x2.png](figures/col2_four_regimes/00_four_regimes_grid_2x2.png) — 2×2 centerpiece across 18 `12L` models (`Syn/Stop` flat `0.97`; `Syn/Mis12` linear `R² = 0.972`; `Kosuri` sigmoid `R² = 0.919`, $L_c = 1.232$; `3bp/FS1` pooled AUROC drops `0.995 → 0.937` while paired same-gene win rate stays `99.6%`).
  * [05_codon_pos_nll_decomposition.png](figures/col2_four_regimes/05_codon_pos_nll_decomposition.png) — `Pos 2` drops `2.5×` faster than `Pos 3` (`slope 1.99` vs. `0.80`), proving amino-acid learning drives Regime 4.
* **Replication under CompleteP (`12L` 7/7 & `24L` 5/5):** All four regimes replicate cleanly under CompleteP (`Pos 2` drops to `1.1505` on `12L w1024`, `3bp/FS1` drops to `0.9265`, `Syn/Stop` stays flat `0.968–0.976`, `Kosuri` saturates at `+0.59–0.67`). Include the 4 synthetic promoter-only negative controls (`LaFleur, Urtecho, Hossain, Yu`, negative $\rho$) showing why evolutionary naturalness $\neq$ artificial maximal transcription.

---

### Section 6. Result 3 — Depth-Aware Parameterization: CompleteP ($\alpha=1$) + Bucket-1 Hyena Filters
* **Root Cause of Vanilla $\mu$P's `24L` Failure:** Microsoft `MuAdam` classifies `274` channelwise Hyena conv/modal filter tensors as `ninf = 1` (unscaled `base_lr`), overheating filters at a **`4.4 : 1` Filter:Matrix LR ratio** at `24L w704` alongside unscaled `adam_eps` and Savanna's `1/L` residual init double-shrinking.
* **CompleteP ($\alpha=1$) + Bucket-1b Fix (Zero Extra Hyperparameters):** Anchor single base `12L w224` ($m_L = L/12, m_d = d/224$), apply explicit $1/m_L$ residual hooks + `12L`-anchored $1/\sqrt{m_d}$ init + per-group `eps` scaling, and move all Hyena filters into Bucket-1b (`lr = base_lr / m_d`, `wd = 0.0` → **`1 : 1` Filter:Matrix LR**).
* **Figures:**
  * [01_completep_lr_transfer_p1_p2.png](figures/paper_additions/01_completep_lr_transfer_p1_p2.png) — Aligned width + depth LR transfer at `250M` (`base_lr = 5e-3` transfers within `0.23` m-loss on `12L w512` and `0.17` m-loss on `24L w352`, beating tuned `12L SP` `1.24504` by **`-2.71` m-loss**!).
  * [02_completep_vs_mup_sp_2b.png](figures/paper_additions/02_completep_vs_mup_sp_2b.png) — Matched `5M → 100M @ 2B` Val NLL curves: CompleteP improves `12L` by **`-1.3` → `-9.2` m-loss** (`1.1992 → 1.1900`, tying tuned `24L SP` `1.1897`!) and improves `24L` by **`-6.9` → `-18.4` m-loss** (`1.2153 → 1.1969`), restoring parallel `12L`/`24L` scaling slopes (`~3.6` m-loss parallel offset).
  * [04_depth_tradeoff_12l_vs_24l_completep.png](figures/paper_additions/04_depth_tradeoff_12l_vs_24l_completep.png) — **Clean Depth vs. Width Trade-Off under Unified CompleteP:**

| Model (`@ 2B`, CompleteP) | Params | Val NLL ↓ | Test NLL ↓ | `Syn/Mis12` ↑ | `Pos 2` ↓ | `Kosuri ρ` ↑ | `W6` GC Drift ↓ | `Real → Gen 2048` JSD (mbits) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `12L w224` | `5.2M` | `1.2255` | `1.2214` | `0.4705` | `1.2280` | `+0.5942` | `0.0569` | `1.01 → 1.36` |
| `12L w512` | `26.1M` | `1.2059` | `1.2014` | `0.5007` | `1.1847` | `+0.6176` | `0.0508` | `0.88 → 1.97` |
| `12L w768` | `57.8M` | `1.1957` | `1.1911` | `0.5174` | `1.1623` | `+0.6121` | `0.0473` | `0.75 → 1.45` |
| **`12L w1024`** | `102.5M` | **`1.1900`** | **`1.1854`** | `0.5138` | **`1.1505`** | `+0.6048` | `0.0541` | `0.89 → 2.46` |
| `24L w160` | `5.4M` | `1.2265` | `1.2223` | `0.4767` | `1.2305` | `+0.5882` | `0.0479` | `1.13 → 1.63` |
| `24L w352` | `24.9M` | `1.2094` | `1.2052` | `0.4885` | `1.1912` | **`+0.6656`** | `0.0434` | `0.86 → 1.50` |
| `24L w544` | `58.5M` | `1.2020` | `1.1977` | `0.5157` | `1.1764` | `+0.6362` | **`0.0370`** | `1.06 → 1.89` |
| **`24L w704`** | `97.4M` | `1.1969` | `1.1923` | **`0.5202`** | `1.1646` | `+0.6093` | `0.0457` | **`0.88 → 1.79`** |

* **Key insight:** Under one bug-free parameterization, **`12L` wins raw NLL & `Pos 2` coding loss** (wider channels), while **`24L` wins multi-kilobase synthesis** (`W6` GC drift drops to natural DNA's `0.0370` on `L24-w544`, and `L24-w704` cuts `Gen 2048` JSD from old `24L` $\mu$P's `3.87` → **`1.79` mbits**, beating `12L w1024`'s `2.46`!).

---

### Section 7. Result 4 — Long-Range Exposure Bias & Closed-Loop Interventions (CIS 6200 Topic 5)
* **Part A — Causal Diagnosis (`0 → 3.0 kb` + 5-Prefix Intervention):**
  * Figures: [01_gc_drift_vs_distance.png](figures/col3_long_range_diagnosis/01_gc_drift_vs_distance.png), [04_diagnosis_gc_drift.png](figures/col3_long_range_diagnosis/04_diagnosis_gc_drift.png), [05_diagnosis_kmer3_jsd.png](figures/col3_long_range_diagnosis/05_diagnosis_kmer3_jsd.png).
  * Repeat-perturbation control (`|ΔGC| = 0.000`, `Structure Gap 0.000 → 1.416`). Exposure bias persists even on our `-9.2` m-loss better `12L` CompleteP `102.5M` (`Real 2048` `0.89` → `Gen 2048` `2.46` mbits, `2.8×` spike).
* **Part B — Verifiable Prompt-Local Reward & Zero-Leakage Setup:**
  * `256` GC-stratified `512 bp` prompts + natural p95 repeat ceilings (`repeat_k8 = 0.0812`, `homo6 = 0.0469`) extracted strictly from GTDB training genomes (`0` val/test overlap).
  * Deterministic verifiable reward `R_full` (`GC + Prompt 3-mer JSD + train-p95 repeat/homopolymer guardrail`) vs. `R_gc_only` Goodhart proxy control; independent biological metrics (`GTDB Test NLL`, `Syn/Mis12`, `Kosuri`, `ORF`, `4-mer entropy`, held-out target `3-mer JSD`) held out to audit reward hacking and alignment tax.
* **Part C — Head-to-Head Verification of Inference-Time Search, Offline DPO (Topic 5C), and Online GRPO (Topic 5B):**
  * Figures: [05_posttrain_bon_scaling.png](figures/paper_additions/05_posttrain_bon_scaling.png) & [06_posttrain_method_comparison.png](figures/paper_additions/06_posttrain_method_comparison.png).

| Method (`12L` CompleteP `102.5M`) | Test NLL ↓ | `Syn/Mis12` ↑ | `Kosuri ρ` ↑ | `W6` GC ↓ | `Real 2048` JSD ↓ | `Gen 2048` JSD ↓ | `ORF` (nat `0.87`) | `8-mer Rep` (nat `0.030`) | `4-mer Ent` (nat `7.24`) | `Gen 2048` Gap ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base (`T = 1.0`)** *(64p / 32p)* | `1.1854` | `0.5138` | `+0.6048` | `0.0541` / `0.0619` | `0.89` | `2.46` / `3.22` | `0.885` | `0.0283` | `7.183` | `0.112` |
| **`T = 0.90`** *(backfires!)* | `1.1854` | `0.5138` | `+0.6048` | **`0.0705`** | `0.89` | **`4.27`** | `0.948` | **`0.0582`** | **`6.935`** | `0.601` |
| **`top_p = 0.95`** | `1.1854` | `0.5138` | `+0.6048` | `0.0477` | `0.89` | `1.89` | `0.951` | `0.0414` | `7.109` | `0.290` |
| **Seq `Best-of-8` (`R_gc_only`)** *(32p)* | `1.1854` | `0.5138` | `+0.6048` | `0.0259` | `0.89` | `1.92` | `0.912` | `0.0261` | `7.247` | `0.154` |
| **Seq `Best-of-8` (`R_full`)** *(32p)* | `1.1854` | `0.5138` | `+0.6048` | `0.0293` | `0.89` | `1.81` | `0.930` | **`0.0217`** | `7.265` | `0.220` |
| **Chunk `Best-of-4` (`R_full`)** *(32p)* | `1.1854` | `0.5138` | `+0.6048` | **`0.0150`** | `0.89` | **`1.54`** | **`0.932`** | `0.0277` | **`7.235`** | `0.184` |
| **Offline `DPO-GC-only`** *(Topic 5C)* | `1.1864` | `0.5157` | `+0.6113` | `0.0504` | `1.79` | `3.00` | `0.913` | `0.0306` | `7.201` | `0.140` |
| **Offline `DPO-Full`** *(Topic 5C)* | `1.1865` | `0.5168` | `+0.6089` | `0.0652` | **`2.25`** | **`6.09`** | `0.899` | `0.0242` | `7.234` | `0.285` |
| **Online `GRPO-Full`** *(Topic 5B)* | **`1.1855`** | **`0.5184`** | `+0.6022` | **`0.0469`** | **`0.93`** | `2.76` | `0.874` | `0.0320` | `7.170` | **`0.089`** |

* **Synthesis (4 Verified Takeaways):**
  1. Naive temperature sharpening (`T = 0.90`) causes severe repeat collapse (`2×` 8-mer repeats), drops entropy (`7.18 → 6.94`), and worsens both GC drift and 3-mer JSD (`4.27` mbits).
  2. **Chunk-level `Best-of-4`** directly intercepts drifted `512 bp` chunks *before* they enter the self-generated prefix, slashing `W6` GC drift **`4×`** (`0.062 → 0.015`) and `Gen 2048` 3-mer JSD **`>2×`** (`3.22 → 1.54`) with exact natural entropy (`7.235`), natural repeats (`0.0277`), and zero alignment tax.
  3. **Offline `DPO`** (3 epochs, `100%` train preference accuracy, margin `1.71`) preserves `Test NLL` (`1.1865`) and `Kosuri` (`+0.61`) yet overfits noisy single-window prompt 3-mer pairs, distorting natural 3-mer generation (`Real 2048` `0.89 → 2.25`, `Gen 2048` `2.46 → 6.09`).
  4. **Online `GRPO`** (clipped surrogate + non-negative Schulman KL, `kl_per_tok = 1.4e-4`, `48` steps) avoids distribution distortion (`Test NLL = 1.1855`, `Real 2048 = 0.93`, `Syn/Mis12` improves `0.5138 → 0.5184`), lowers `W6` GC drift (`0.054 → 0.047`), and achieves the best `Gen 2048` Structure Gap (`0.112 → 0.089`).

---

### Section 8. Discussion, Practical Playbook & Limitations
* **Unified `Compute → Loss → Capability → Synthesis` Playbook** combining pretraining scale, CompleteP + Bucket-1 parameterization, depth choice (`12L` for NLL/coding vs. `24L` for long-range GC), and inference-time `Chunk Best-of-4` + KL-regularized online RL for multi-kb synthesis.
* **Limitations & Future Work:** Single pretraining seed per grid cell (uncertainty characterized across `512` held-out genomes), sub-billion parameter scale (`5M–103M`), higher-budget online GRPO (`> 48` steps) and hybrid `GRPO + Chunk Best-of-4` composition, and eukaryotic non-coding genomes.
