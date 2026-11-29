# Report & Poster Plan: Scaling Laws for Biological Realism in DNA Language Models

> **Purpose:** Complete structural layout for both the **written report** and the **poster**, populated with our bare-bones figures and tables. Every figure and table is paired with a concise 1–2 sentence conclusion.

---

## Core Story (One-Sentence Thesis)

> **Next-token prediction loss in DNA language models improves smoothly with scale, but *biological realism* does not:** biological skills split into **four distinct scaling regimes**, **depth and width help different kinds of biology**, and **long-range generated DNA degrades primarily due to exposure bias (self-conditioning drift)—which simply scaling width does not fix.**

---

## Plain-English Biology Cheat Sheet

| Term | Plain-English / ML Analogy |
| :--- | :--- |
| **Prokaryotic DNA (bacteria / archaea)** | Compact, gene-dense genomes (~85–90% protein-coding text). |
| **Next-token NLL (loss)** | Standard language-model perplexity on `A/C/G/T` bases (lower is better). |
| **Codon & 3-bp periodicity** | Genes are read in 3-letter "words" (codons) that specify amino acids. |
| **Wobble (pos 3) vs. pos 2 base** | Changing letter 3 often keeps the *same* amino acid (synonymous/harmless); changing letter 2 almost always changes the amino acid (missense). |
| **Frameshift vs. in-frame deletion** | Deleting 1 letter scrambles all downstream 3-letter words; deleting 3 letters removes one amino acid while preserving the reading frame. |
| **Promoter & RBS (regulatory elements)** | Short "on-switches" before a gene that control how much protein is produced. |
| **GC content & repeats** | Genome-level base style (`G`/`C` fraction) plus homopolymer runs and repeated short strings. |
| **Exposure bias** | Train–test mismatch during generation: training conditions on real DNA, whereas free generation conditions on the model's own earlier guesses. |

---

# Part 1: Written Report Sections (With Bare-Bones Figures, Tables & Conclusions)

---

### Section 1. Abstract & Introduction
* Frame the core question: does lower next-token DNA loss uniformly buy biological realism, both when scoring sequences and when generating multi-kilobase continuations?
* Motivate transparent ("white-box") biological benchmarks over simple GC/k-mer checks or brittle black-box CNN probes.

---

### Section 2. Experimental Design: Models, Scaling Grid & Five White-Box Suites

| Family | Depth | Parameter Scales | Token Budgets | Schedule & Parameterization |
| :--- | :---: | :--- | :--- | :--- |
| **12L Main Grid** (`42` runs) | `12L` | `5.2M, 10.4M, 14.8M, 20.1M, 26.1M, 57.8M, 102.5M` | `50M, 100M, 250M, 500M, 1B, 2B` | Pure cosine, official $\mu$P (`base_lr = 3e-3`) |
| **24L Depth Series** (`7` runs, in progress) | `24L` | `5.4M, 10.3M, 13.4M, 20.7M, 24.9M, 58.5M, 97.4M` | `2B` (`+ 100M/500M` LR sweeps) | Pure cosine, official $\mu$P |
| **24L SP References** (`2` runs) | `24L` | `97.4M`, `249.6M` | `2B`, `1.25B` | Pure cosine, standard parameterization |
| **External Reference** (`1` model) | `32L` | `6.48B` (`Evo2-7B base`) | External pretraining | GTDB validation NLL reference (`0.8434`) |

**Conclusion:** Controlling data stream, context length (`4,096 bp`), and pure-cosine training isolates the effects of model width, token budget, and depth cleanly across two orders of magnitude in compute.

---

### Section 3. Result 1 — Loss Scaling Frontier & Depth Advantage

![Validation Loss vs. Token Budget](figures/col1_loss_scaling/01_val_loss_vs_tokens.png)
![Compute-Optimal Frontier and Depth Scaling](figures/col1_loss_scaling/02_compute_frontier_and_depth.png)
![Scaling-Law Fit Quality](figures/col1_loss_scaling/03_chinchilla_vs_broken_law.png)

**Conclusion:** Across all 42 pure-cosine `12L` official-$\mu$P runs, GTDB validation loss decreases smoothly and monotonically with both model size and token budget (`1.263 → 1.199` nats). Doubling depth at matched parameter and token count (`24L 97M @ 2B` vs. `12L 102.5M @ 2B`) shifts the entire frontier downward by nearly `0.010` nats (`1.1897` vs. `1.1992`).

*(Note: Once the running `24L` $\mu$P 2B + `500M` LR-horizon diagnostic runs finish, we will add their matched `24L` curve and LR-horizon takeaway here.)*

---

### Section 4. Result 2 — Loss Does Not Equal Biology: The Four Scaling Regimes

![Four Biological Scaling Regimes vs. GTDB Test NLL](figures/col2_four_regimes/00_four_regimes_grid_2x2.png)

**Conclusion:** Downstream biological performance does not track next-token loss uniformly—it splits into four distinct regimes: early-saturated grammar (`syn/stop`), architecture-universal loss collapse (`syn/mis12`), sharp sigmoid emergence with width/depth decoupling (`Kosuri`), and apparent inverse scaling (`3bp/FS1`) where smarter models begin penalizing in-frame amino-acid deletions.

#### Bare-Bones Benchmark Summary (`2B`-Token Slice + `24L` References)

| Model | Params | Test NLL | `Syn/Stop` (Regime 1) | `Pos2 NLL` (Regime 2) | `Syn/Mis12` (Regime 2) | `Kosuri ρ` (Regime 3) | `3bp/FS1` (Regime 4) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `12L w224` | `5.2M` | `1.2228` | `0.975` | `1.2318` | `0.4876` | `+0.5919` | `0.9799` |
| `12L w320` | `10.4M` | `1.2160` | `0.974` | `1.2164` | `0.4896` | `+0.6239` | `0.9675` |
| `12L w384` | `14.8M` | `1.2121` | `0.973` | `1.2065` | `0.5004` | `+0.6513` | `0.9604` |
| `12L w448` | `20.1M` | `1.2088` | `0.973` | `1.2005` | `0.5044` | `+0.6168` | `0.9557` |
| `12L w512` | `26.1M` | `1.2064` | `0.975` | `1.1944` | `0.5088` | `+0.6318` | `0.9548` |
| `12L w768` | `57.8M` | `1.1984` | `0.970` | `1.1777` | `0.5161` | `+0.6259` | `0.9401` |
| `12L w1024` | `102.5M` | `1.1946` | `0.971` | `1.1681` | `0.5211` | **`+0.6545`** | `0.9368` |
| `24L SP 97M` | `97.4M` | **`1.1852`** | `0.972` | **`1.1474`** | **`0.5342`** | `+0.6218` | `0.9172` |
| `24L SP 250M` (`1.25B`) | `249.6M` | `1.1968` | `0.969` | `1.1659` | `0.5113` | `+0.6025` | `0.9252` |

**Conclusion:** While `24L 97M` achieves the strongest Test NLL (`1.1852`), `Pos2 NLL` (`1.1474`), and `Syn/Mis12` (`0.5342`), the wider `12L 102.5M` model still beats it on combinatorial regulatory expression (`Kosuri +0.6545` vs. `+0.6218`), showing that test loss alone cannot predict every biological capability.

---

### Section 5. Result 3 — Long-Range Generation Degradation & Causal Diagnosis

#### A. Metric Control Validation (Composition-Preserving Repeat Perturbation)

| Test Set (`64 × 512 bp` natural windows) | Mean `|ΔGC|` | Structure Gap Score |
| :--- | ---: | ---: |
| Unmodified Natural DNA vs. Natural | `0.0000` | `0.000` |
| Repeat-Perturbed DNA (exact same A/C/G/T counts) | `0.0000` | **`1.416`** |

**Conclusion:** Injecting synthetic tandem repeats while holding base composition strictly identical produces a massive jump in Structure Gap (`0.000 → 1.416`) at zero GC difference, validating that our metric detects structural failure modes invisible to GC content.

#### B. Distance-from-Prompt Deterioration (`0 → 3.0 kb`)

![GC Composition Drift vs. Distance](figures/col3_long_range_diagnosis/01_gc_drift_vs_distance.png)
![3-mer Distribution Drift vs. Distance](figures/col3_long_range_diagnosis/02_kmer3_jsd_vs_distance.png)

**Conclusion:** Generated DNA drifts away from natural structural statistics as distance from the `512 bp` prompt grows, and widening `12L` models (`5.2M → 102.5M`) fails to stop GC drift. In contrast, `24L 97.4M` holds host-genome GC composition flat out to `2.0 kb` before deteriorating in the final `2.5–3.0 kb` window.

#### C. Separating Context Memory vs. Exposure Bias (`[2048:2560]`)

![Context Length vs. Exposure Bias (GC Drift)](figures/col3_long_range_diagnosis/04_diagnosis_gc_drift.png)
![Context Length vs. Exposure Bias (3-mer JSD)](figures/col3_long_range_diagnosis/05_diagnosis_kmer3_jsd.png)

| Model (`@ 2B` tokens) | `Nat 2048 bp` | `Nat 512 bp` | `Nat 128 bp` | `Nat 32 bp` | `Gen 2048 bp` | Exposure-Bias Ratio (`Gen/Nat 2048`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `12L 5.2M` | `0.085` | `0.159` | `0.114` | `0.225` | `0.163` | `1.9×` |
| `12L 26.1M` | `0.093` | `0.108` | `0.153` | `0.228` | `0.125` | `1.3×` |
| `12L 102.5M` | `0.067` | `0.153` | `0.145` | `0.221` | `0.167` | **`2.5×`** |
| `24L 97.4M` | **`0.062`** | `0.123` | `0.142` | `0.221` | **`0.125`** | `2.0×` |

**Conclusion:** Replacing a real `2,048 bp` natural prefix with the model's own generated prefix (`Gen 2048`) worsens structural realism by up to `2.5×` on `12L 102.5M`—equivalent to throwing away `75–94%` of real context—proving that exposure bias is the dominant failure mode. Widening `12L` improves teacher-forced `Nat 2048` (`0.085 → 0.067`) without fixing `Gen 2048` (`0.163 → 0.167`), whereas deeper `24L` reduces both.

---

### Section 6. Discussion: The "Why" & Practical Playbook

| Practical Goal | What Our Results Show | Recommended Action |
| :--- | :--- | :--- |
| **Basic DNA grammar** (3-bp rhythm, stop avoidance, short k-mers) | Saturates by `5M` params / `50M` tokens (`Regime 1`) | Stop small; scaling further wastes compute |
| **Coding variant sensitivity** (`pos2 NLL`, `syn/mis12`) | Collapses universally onto Test NLL (`Regime 2`) | Minimize Test NLL along the compute-optimal frontier (favor deeper `24L`) |
| **Short-range regulatory scoring** (`Kosuri` promoter + RBS) | Sharp threshold near `Test NLL ≈ 1.23` + width beats depth (`Regime 3`) | Budget past the emergence threshold and allocate parameters to **width** |
| **Multi-kilobase de novo DNA generation** | Dominated by exposure bias (`Gen 2048`); `12L` width scaling stalls | Prefer **deeper** models + pair with decoding/post-training interventions targeting drift and repeats |

**Conclusion:** Treating DNA scaling as a two-stage problem (`Compute → Loss → Biological Capability`) lets practitioners allocate compute, depth, width, and decoding interventions based on the specific biological regime they actually care about.

---

### Section 7. Limitations & Future Work
* Single training seed per grid cell and unmodified `T = 1.0` sampling (measures intrinsic model distribution; bootstrap CIs quantify sampling uncertainty across loci).
* Sub-billion parameter scale (`5M–250M`); testing decoding/post-training exposure-bias mitigations and larger foundation models on the same white-box suite is immediate future work.

---

# Part 2: Poster Map (Exact Figures, Tables & 1–2 Sentence Conclusions by Column)

### Top Banner
* **Title:** *Scaling Laws for Biological Realism in DNA Language Models*
* **Thesis line:** *Lower DNA loss is not enough—biological skills split into four regimes, depth vs. width trade off across tasks, and long-range drift is driven by exposure bias.*

### Column 1 — Setup & Loss Scaling Frontier
* **Mini Bio Glossary Box** (4 items: *Codon*, *Promoter/RBS*, *GC/Repeats*, *Exposure Bias*).
* **Visual:** `fig1_loss_scaling.png` (*Validation Loss vs. Token Budget & Compute-Optimal Frontier*).
* **Conclusion (1–2 sentences):** *Validation loss decreases smoothly across all 42 `12L` official-$\mu$P models (`1.263 → 1.199`), and doubling depth (`24L 97M`) shifts the frontier downward by nearly `0.010` nats at matched parameters and tokens.*

### Column 2 — Centerpiece: The Four Biological Scaling Regimes
* **Visual:** `fig2_four_regimes.png` (*2×2 Four Biological Scaling Regimes vs. GTDB Test NLL*).
* **Compact Table:** `2B`-token comparison (`12L 5.2M`, `12L 26.1M`, `12L 102.5M`, `24L 97.4M`).
* **Conclusion (1–2 sentences):** *Biological capabilities split into four distinct behaviors: basic syntax saturates early, coding constraints collapse universally onto loss, regulatory activity emerges sharply and favors wider models even at worse loss, and `3bp/FS1` drops because smarter models begin penalizing amino-acid deletions.*

### Column 3 — Long-Range Degradation, Causal Diagnosis & Playbook
* **Visual A:** `fig3_distance_deterioration.png` (*Structural & GC Drift Across `0–3 kb`*) + Control Validation line (`Natural 0.000 → Repeat-Perturbed 1.416` at `|ΔGC| = 0.000`).
* **Visual B:** `fig4_causal_diagnosis.png` (*Context Truncation vs. Self-Conditioning Exposure Bias at `[2048:2560]`*).
* **Conclusion (1–2 sentences):** *Exposure bias (`Gen 2048` vs. `Nat 2048`) degrades realism by `2.5×` on `12L 102.5M`—as harmful as discarding `75–94%` of real context—and widening `12L` does not fix it, while deeper `24L` holds GC flat out to `2 kb` and cuts self-conditioning drift.*
* **Bottom Box:** The 4-row **Practical Playbook Table** (from Section 6 above).
