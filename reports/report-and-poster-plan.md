# Report & Poster Skeleton: Scaling Laws for Biological Realism in DNA Language Models

> **Purpose of this document:** A plain-language, data-free structural blueprint for both the **final written report** and the **presentation poster**. Everything is ordered to tell one clear, cohesive story that anyone in machine learning—even with zero biology background—can follow from start to finish.

---

## Core Story (One-Sentence Thesis)

> **Next-token prediction loss in DNA language models improves smoothly with scale, but *biological realism* does not:** different biological skills follow **four completely different scaling behaviors**, **depth and width help different kinds of biology**, and **long-range generated DNA degrades mainly due to self-conditioning drift (exposure bias)—which simply making a model wider does not fix.**

---

## Plain-English Biology Cheat Sheet (To Include Early in Both Report & Poster)

Because many readers will come from ML rather than biology, every biological concept should be introduced once in everyday/CS terms:

| Term | Plain-English / ML Analogy |
| :--- | :--- |
| **Prokaryotic DNA (bacteria / archaea)** | Compact, gene-dense genomes (~85–90% coding text), making them a clean testbed for DNA language models. |
| **Next-token NLL (loss)** | Standard language-model perplexity—how surprised the model is by the next DNA letter (`A/C/G/T`). |
| **Codon & 3-bp periodicity** | Genes are read in 3-letter "words" (codons) that each specify one amino acid (protein building block). |
| **Wobble base (3rd position) vs. 2nd position** | Changing the 3rd letter of a codon often keeps the *same* amino acid ("synonymous"/harmless); changing the 2nd letter almost always changes the amino acid ("missense"). |
| **Frameshift vs. in-frame deletion** | Deleting 1 letter scrambles every 3-letter word after it (frameshift); deleting 3 letters removes one whole word while keeping the reading frame intact. |
| **Promoter & RBS (regulatory elements)** | Short "on-switches" and "volume knobs" before a gene that control how much protein gets made. |
| **GC content & repeats** | Basic statistical "style" of a genome (percentage of `G`/`C` letters, plus how often short strings or single-letter runs repeat). |
| **Exposure bias** | Train–test mismatch during generation: in training, the model always reads real DNA; during free generation, it reads its *own* earlier guesses, so tiny mistakes snowball. |

---

# Part 1: Written Report Skeleton

The report follows a **linear 8-section narrative**: *Question → Experimental Setup → Loss Scaling → Biological Regimes → Long-Range Generation & Diagnosis → Mechanistic "Why" → Practical Playbook → Limitations*.

---

### Section 1. Title, Abstract & Executive Summary
* **Goal:** Let a busy reader grasp the entire paper in 30 seconds.
* **What to include:**
  * Clear problem statement: why tracking only next-token loss leaves a blind spot for DNA models.
  * Summary of experimental scope (controlled model-size, token-budget, and depth sweeps + white-box biological evaluation suite).
  * Bullet summary of the 4 headline takeaways (the 4 capability regimes, depth vs. width trade-offs, exposure bias as the driver of long-range drift, and actionable scaling guidelines).

### Section 2. Introduction & Motivation
* **Goal:** Frame the central question and explain why prokaryotic DNA is an ideal laboratory for studying scaling laws.
* **Order of ideas:**
  1. **The standard assumption:** In text and genomics, scaling laws focus on next-token loss as a proxy for overall quality.
  2. **The open question:** Does lower DNA loss uniformly buy biological realism—both when *scoring* known DNA sequences and when *generating* long new sequences?
  3. **Why previous evaluations fall short:** Short-window composition checks (GC content, k-mers) are too easy to fool, while black-box classifier probes (like trained CNNs) can overfit to quirks instead of measuring real biology.
  4. **Our approach:** Pair a clean, controlled scaling grid with **transparent ("white-box") biological tests** and a **causal long-range generation diagnosis**.

### Section 3. Experimental Design: Models, Scaling Grid & Benchmarks
* **Goal:** Explain *what* we trained and *how* we evaluated it cleanly, without jargon overload.
* **Subsection 3.1 — Architecture & Controlled Scaling Grid:**
  * Hybrid sequence architecture (StripedHyena: alternating short/medium/long convolutions + sparse attention layers) trained on held-out prokaryotic genomes.
  * **Width × Data Grid (fixed shallower depth):** Pure-cosine schedule across a full grid of model sizes and training token budgets.
  * **Depth Comparison (deeper vs. shallower at matched parameter counts):** Comparing deeper-and-narrower vs. shallower-and-wider models at the same total parameter and token budgets.
  * **Hyperparameter Transfer ($\mu$P):** Plain-English explanation of why we used $\mu$P (tune learning rate once on a small model so larger widths remain fairly comparable) plus strict reproducibility checks (deterministic data, SHA-256 verification, zero-drift checkpoint reload).
  * `[Table 1: Overview of Model Families, Scales, Token Budgets, and Verification Protocol]`
* **Subsection 3.2 — Five White-Box Biological Benchmark Suites:**
  * Brief justification for replacing black-box classifier probes with interpretable biological tests.
  * One plain-English paragraph for each suite:
    1. **Suite 1 — Regulatory Activity (Gene "On-Switches"):** Zero-shot ranking of experimental promoter/RBS expression assays (both full-context constructs and bare synthetic promoters).
    2. **Suite 2 — Coding Mutation Sensitivity:** Checking whether the model assigns higher probability to harmless mutations than to protein-altering, premature-stop, or frameshift mutations.
    3. **Suite 3 — Genetic Code Structure:** Measuring 3-letter codon rhythm across unannotated genomes and comparing model surprise at codon positions 1, 2, and 3.
    4. **Suite 4 — Held-Out Test Loss & Short Free Generation:** Untouched multi-genome test loss plus structural realism of short generated continuations.
    5. **Suite 5 — Long-Range Distance Deterioration & Causal Diagnosis:** Generating multi-kilobase continuations binned by distance from the prompt, validated by a **control test** (injecting artificial repeats without changing base composition to prove the metric catches realism failures that GC content misses), followed by a **5-condition prefix experiment** that isolates *context memory* vs. *exposure bias*.
  * `[Figure 1: Schematic of the Experimental Pipeline — Training Grid → Frozen Evaluation → 5-Condition Long-Range Diagnosis]`

### Section 4. Result 1 — Loss Scaling Frontier, Depth & Optimization Lessons
* **Goal:** Establish the clean baseline scaling law for next-token loss before comparing it to biology.
* **Order of ideas:**
  1. **Smooth Chinchilla-style loss scaling:** Loss improves predictably with both model size and training tokens across the full pure-cosine grid.
  2. **Depth vs. width on loss:** How deeper models compare to wider models at matched parameter counts.
  3. **Optimization / $\mu$P lesson across depth and horizon:** Honest empirical takeaway on where $\mu$P transfers seamlessly (across width at fixed depth and horizon) vs. where practitioners must be careful (transferring a learning rate tuned at a short token horizon to a much longer horizon on deeper hybrid convolution models).
* **Planned visuals:**
  * `[Figure 2: Compute / Parameter / Token Loss Scaling Curves & Iso-Compute Frontier]`
  * `[Figure 3: Depth Comparison (Shallower vs. Deeper at Matched Size) & LR-Horizon Sensitivity]`

### Section 5. Result 2 — Loss Does Not Equal Biology: The Four Scaling Regimes
* **Goal:** The centerpiece empirical finding—showing that downstream biological skills do *not* all follow loss the same way.
* **Order of ideas (walk through all 4 regimes in plain English):**
  1. **Regime 1 — Early-Saturated Syntax ("Solved at Tiny Scale"):** Basic DNA grammar (3-letter rhythm, avoiding premature stops, short-range base composition) is already near its ceiling at the smallest model and data sizes; scaling further barely moves it.
  2. **Regime 2 — Universal Loss Collapse ("Only Loss Matters"):** True protein-coding constraints (predicting constrained 2nd-codon bases; distinguishing harmless vs. protein-changing mutations) fall onto **one single curve** as a function of test loss—regardless of model width, data budget, or depth.
  3. **Regime 3 — Sharp Threshold Emergence + Architecture Decoupling ("Sudden Turn-On & Width Matters"):** Full-context gene regulation stays flat at weak loss, then turns on sharply along an S-curve once loss crosses a threshold—and **models with identical test loss do not score the same** (wider models outperform narrower or deeper ones even at equal or worse loss).
  4. **Regime 4 — Inverse Scaling ("Score Drops as Models Improve"):** Split clearly into two distinct causes:
     * *Apparent inverse scaling (3-bp vs. 1-bp deletions):* Tiny models don't know protein constraints, so deleting 3 bases looks "free" while a 1-base frameshift breaks 3-bp rhythm; smarter models learn that deleting an amino acid hurts the protein, narrowing the gap. The score drops *because the model got smarter*.
     * *Objective mismatch (bare synthetic promoters):* Artificial high-expression promoters removed from natural genomic context look statistically unusual, so better generative models assign them *lower* likelihood.
* **Planned visuals:**
  * `[Figure 4: 2×2 Small-Multiples Plot of the Four Biological Scaling Regimes vs. Test Loss (with 2-Stage Sigmoid/Curve Fits & Depth Overlay)]`
  * `[Table 2: Summary of All Biological Metrics Grouped by Scaling Regime and Fit Quality]`

### Section 6. Result 3 — Long-Range Generation Degradation & Causal Diagnosis
* **Goal:** Directly answer *whether* generated DNA gets worse further from the prompt and *why*.
* **Order of ideas:**
  1. **Metric validation (Control Test):** Show that injecting repeats while keeping exact base counts identical causes a large jump in our structural gap score while GC error stays zero—proving the metric captures real structural failure rather than simple composition.
  2. **Distance-from-prompt deterioration:** Track structural realism, GC drift, repeat buildup, and reading-frame consistency across sequential windows moving away from the prompt.
  3. **Separating Context Memory vs. Exposure Bias (5-Condition Experiment):**
     * *Shortening real natural context* (long → medium → short → tiny natural prefixes) shows how much models rely on long-range genomic memory.
     * *Replacing a long natural prefix with the model's own generated prefix of the same length* isolates **exposure bias** cleanly.
     * Show which specific failure modes drive the gap (GC drift, homopolymer runs, short exact repeats).
  4. **Effect of Scale & Depth:** Compare how increasing *width* vs. increasing *depth* changes teacher-forced accuracy (`Nat-Prefix`) vs. self-conditioned drift (`Gen-Prefix`).
* **Planned visuals:**
  * `[Figure 5: Long-Range Realism Curves Across Distance Windows (with Bootstrap 95% CIs & Control Validation Callout)]`
  * `[Figure 6: 5-Condition Causal Diagnosis — Context Truncation vs. Self-Conditioning Exposure Bias, Plus Feature-Level Breakdown]`

### Section 7. Discussion: The "Why" & Practical Playbook
* **Goal:** Synthesize the mechanisms behind our results and spell out *how practitioners can use our scaling laws and models*.
* **Subsection 7.1 — Mechanistic "Why" (Explicitly separating proven causal results from architectural hypotheses):**
  * **Why exposure bias dominates long-range drift:** Teacher-forced training never teaches recovery from self-generated errors; long convolutions + attention amplify early small drifts into GC shift and repetitive attractors.
  * **Why depth vs. width trade off differently across tasks:** Hierarchical multi-scale genomic tracking (reading frames, operons, host GC stability over kilobases) benefits from *sequential depth* (more filtering and attention stages), whereas storing a rich dictionary of short combinatorial regulatory motifs benefits from *parallel width* (`d_model`).
  * **Why loss collapses some tasks but not others:** Coding-sequence constraints dominate bacterial DNA (~85–90% of tokens), so minimizing average NLL directly buys coding semantics, while rare non-coding regulatory syntax only emerges after coding capacity is met—and remains sensitive to architectural capacity.
* **Subsection 7.2 — Practical Playbook: How to Use Our Scaling Laws & Models:**
  1. **Two-stage compute-to-biology planning (`Compute → Loss → Biological Capability`):** How to predict required model size and data *before training* depending on which biological regime your target task falls in (when to stop small, when to minimize loss directly, when to budget past a threshold).
  2. **Architecture & LR recipe for scaling further:** Choosing depth vs. width based on downstream goal (long-range genomic modeling vs. short-range regulatory scoring), plus practical caveats for $\mu$P transfer across depth and long token horizons.
  3. **What scaling alone won't fix (de novo DNA generation):** Why naive MLE scaling hits an exposure-bias wall, pointing toward deeper architectures + generation-time or post-training interventions (e.g., repetition/structure-aware decoding, scheduled sampling, RL/preference optimization against white-box biological scores) + better evaluation standards (distance-binned curves + repeat controls).
  4. **Reusable open testbed:** Our verified model checkpoints, deterministic datasets, and white-box benchmark suite as a drop-in baseline for evaluating new architectures or decoding algorithms.
* **Planned visuals:**
  * `[Table 3: Practical Decision Guide — Matching Biological Goals to Compute, Architecture (Depth vs. Width), and Decoding Strategy]`

### Section 8. Limitations & Future Work
* **Goal:** Concise, honest scope boundaries.
* **What to include:**
  * Single training seed per cell and single sampling seed per prompt (mitigated via bootstrap CIs across genomes/prompts).
  * Unmodified `T = 1.0` sampling (measures intrinsic model distribution; decoding interventions left to future work).
  * Parameter/context ceiling relative to multi-billion-parameter foundation models (showing what already emerges—and what already breaks—well below 1B scale).
  * Concrete next steps: testing exposure-bias mitigation methods on our checkpoints, extending depth/width comparisons to pure Transformer and SSM baselines, and probing larger models on the same white-box suite.

---

# Part 2: Poster Skeleton

A poster is **not** a shrunken paper—someone walking by should get the **headline in 15 seconds**, understand the **4 key plots in 60 seconds**, and follow a **3-minute guided walkthrough** cleanly.

### Visual Layout (3-Column Landscape Grid, Left-to-Right Reading Flow)

```text
+======================================================================================+
|  TITLE BANNER: Scaling Laws for Biological Realism in DNA Language Models            |
|  One-line hook: Why lower DNA loss isn't enough—4 regimes, depth vs. width, & drift  |
+==========================+============================+==============================+
| COLUMN 1:                | COLUMN 2:                  | COLUMN 3:                    |
| Setup & Loss Frontier    | The 4 Biology Regimes      | Long-Range Drift & Playbook  |
|                          |                            |                              |
| [1. Motivation & Goal]   | [3. Loss != Biology]       | [4. Why Generation Degrades] |
|  - 3 short bullets       |  - 2x2 Regime Plot         |  - Distance Curve (W1 -> W6) |
|  - Mini Bio Cheat Sheet  |    1) Early Saturation     |  - 5-Condition Diagnosis     |
|                          |    2) Universal Collapse   |    (Memory vs Exposure Bias) |
| [2. Models & Scaling]    |    3) Sigmoid + Width      |  - Repeat-Control Badge      |
|  - Grid diagram (W x D   |    4) Inverse Scaling      |                              |
|    + Depth + 5 Suites)   |  - 1-line plain-English    | [5. The "Why" & Playbook]    |
|  - Loss Scaling Plot     |    takeaway per panel      |  - Depth vs. Width box       |
|    (12L grid + 24L +     |                            |  - 2-Stage Compute-to-Bio    |
|    LR-horizon note)      |                            |    Decision Table            |
|                          |                            |  - 3 Actionable Takeaways    |
+==========================+============================+==============================+
```

### Section-by-Section Poster Contents & Word Budget

* **Top Banner (~20 words):**
  * Title, author/course info, and one bold thesis sentence right under the title.
* **Column 1 — The Question, Setup & Clean Loss Baseline (~120 words + 1 main plot):**
  * **Box 1 (Motivation + Mini Glossary):** 3 crisp bullets stating the problem + a 4-item plain-English bio key (*Codon, Regulatory Switch, GC/Repeats, Exposure Bias*).
  * **Box 2 (Experimental Setup & Loss Scaling):** Compact visual schematic of the training grid (widths × budgets + depth comparison) and the 5 white-box benchmarks, paired with **Plot 1 (Loss Scaling Frontier + Depth/LR Comparison)**.
* **Column 2 — Centerpiece: Loss $\neq$ Biological Realism (~100 words + 1 centerpiece 2×2 plot):**
  * **Box 3 (The Four Regimes):** Large, clean **Plot 2 (2×2 small multiples)**—one panel per regime, each with a bold colored header and a single plain-English caption:
    1. *Already Solved Small* (basic grammar/rhythm)
    2. *Follows Loss Universally* (protein-coding constraints)
    3. *Sudden Turn-On & Width Beats Depth* (gene-expression switches)
    4. *Goes Down as Models Get Smarter* (in-frame vs. frameshift deletions)
  * **Callout strip underneath:** Highlight the key decoupling insight (two models with identical loss can have very different biological scores).
* **Column 3 — Long-Range Degradation, The "Why", & Practical Playbook (~140 words + 2 compact plots + 1 mini table):**
  * **Box 4 (Long-Range Drift & Causal Diagnosis):**
    * **Plot 3a:** Realism gap across distance windows moving away from the prompt (with 95% CIs + tiny badge noting the repeat-perturbation control passed).
    * **Plot 3b:** 5-condition prefix comparison showing **exposure bias (self-conditioning)** hurts far more than expected—and scaling width alone doesn't fix it.
  * **Box 5 (The "Why" & How to Use Our Scaling Laws):**
    * **2-row Mechanism Card:** *Depth* (multi-scale long-range tracking & drift resistance) vs. *Width* (parallel local regulatory motif capacity).
    * **Compact 4-row Decision Table:** *"If your goal is X → allocate compute/architecture/decoding like Y."*

---

### 60-Second Verbal Walkthrough Script (For Poster Presenting)

1. **Hook (10s):** *"In DNA language models, everyone tracks next-token loss—just like perplexity in LLMs. We trained a clean scaling grid of bacterial DNA models across size, data, and depth to ask: does lower loss actually mean more biologically realistic DNA?"*
2. **Column 2 — The 4 Regimes (20s):** *"Short answer: no. Biological skills split into four completely different behaviors. Basic DNA grammar saturates immediately; coding semantics collapse tightly onto loss; gene-expression switches turn on suddenly past a threshold and favor wider models even at the same loss; and one standard mutation metric actually goes down because smarter models learn real protein constraints."*
3. **Column 3 — Long-Range Drift (15s):** *"When we ask models to generate long DNA sequences, realism degrades with distance. Our controlled prefix test proves why: even with a long context window, conditioning on the model's own generated DNA—exposure bias—causes sharp drift and repeat buildup, and simply making the model wider doesn't fix it."*
4. **Takeaway / Playbook (15s):** *"Practically, our two-stage scaling curves tell you how much compute and which architecture you actually need—depth for lower loss and long-range stability, width for local regulatory motifs, and decoding or post-training fixes rather than raw width scaling to solve multi-kilobase generation."*
