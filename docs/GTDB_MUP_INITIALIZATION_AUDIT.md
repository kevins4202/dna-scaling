# μP initialization audit, 2026-11-19

Current verdict: **the initialization defect is fixed, but the original constant3e-3 coordinate failure remains unresolved. μP is not certified for the proposed grid.** Do not use the previous warmup-only preflight to release training or transfer.

## Confirmed defect and fix

Native `ParallelHyenaOperator` allocates eight `conv_bias` tensors with `torch.empty` and does not initialize them. A constructor test that fills floating empty allocations with NaNs leaves exactly these eight parameters nonfinite. A fixed seed does not initialize allocator contents.

`initialization.py` explicitly zeros these channelwise direct-skip coefficients before optimizer/FP32-master construction. This consumes no RNG and preserves every other parameter. Zero is an explicit conservative project choice, not a claim of published Hyena initialization equivalence. The original Hyena reference uses N(0,1); that alternative was tested separately and was not adopted as a cure for the coordinate failure.

On the actual fixed production constructor, normal and NaN-poisoned allocation produced finite parameters/FP32 masters and matching displayed digest prefixes at width224/seed6200 and width384/seed6201. Independent full-digest comparison and final raw-receipt sync remain pending because SSH subsequently timed out. Do not describe that final comparison as completed.

## Controlled findings

All primary failure controls retain the original constant peak3e-3, no warmup, same data,12-layer geometry and4.0 cross-width criterion. The following fixed-input observation is the final residual stream at width384/seed6201 after two updates; it is a localization statistic, not a cross-width gate by itself.

| Control | Mean absolute residual activation |
|---|---:|
| Original allocation |10.2803|
| Explicit zero skip initialization |10.2706|
| Zero skips, clipping disabled |11.1978|
| Zero skips, BF16 SDPA math attention |10.2749|
| Zero skips, matched native FP32 engine and SDPA math attention |10.2366|

The spike first becomes large in the first long-convolution operator and its output projection, before attention. These controls rule out a simple explanation based on the undefined skip values alone, gradient clipping alone, or BF16/FlashAttention alone. They do not establish that all scaling rules are correct.

Additional registered negative controls were retained: an independent zero-initialized μP readout did not robustly pass33 cold updates (maximum pooled original-module ratio32.9498), and the Hyena-reference N(0,1) skip initializer still failed at3e-3 (maximum pooled original-module ratio10.5282). No architecture change was adopted. The exploratory manual FP32 control is excluded because its effective parameter updates did not match the native path; the fresh native FP32 control is the valid precision comparison.

A separately registered constant1e-3 control with explicit zero skips passed all six33-update cases at widths224/384/512 and seeds6200/6201: maximum pooled ratio1.76224356, against the unchanged4.0 limit. This supports a stable lower-LR regime. It does **not** turn the3e-3 failure into a pass or prove optimal LR transfer. No production LR or candidate count was changed.

## Launch protection and current state

- The provisional5M1e-3 science run is paused at update2708 with a fresh native checkpoint. Its old initialization/protocol is retained; do not silently resume it under corrected source or replace its zero-state receipt.
- The25M dependent queue is stopped. Both grid proposal files still prohibit full-grid launch.
- `HOLD.json` disables pilot, transfer and full-grid launches while this audit is unresolved.
- The production coordinate harness again uses constant peak LR from update1, with no warmup. Its assessor verifies every recorded LR and all33 update counters. The4.0 activation and1e-6 reload limits are unchanged.
- Transfer policy explicitly rejects a warmup-only preflight, even if its old receipt says passed. Regression tests cover that rejection and the audit hold.
- The old science protocols and warmup evidence remain unchanged as historical evidence. They are not re-registered as passing μP evidence. Changed source deliberately requires a fresh explicit registration before any future science run.

The final verification using the actual corrected production coordinate code, without added diagnostic hooks, was launched under `production-cold33`. Its final six-case result and local sync are pending. No additional exploratory variants are being added. A13-test CPU suite passed across optimizer/shape/scheduler checks, initialization isolation and transfer gates.

## Reproducibility and limits

Raw controls, failures, original registrations and source-version snapshots are under `reports/gtdb-mup-initialization-audit-v1`. Scripts are under `scripts/gtdb_mup_audit`. Some early diagnostic attempts failed before updates because of wrapper/API/port issues; they are preserved and excluded from scientific conclusions. Fixed post-update probes were separated from training-forward hooks in the later v2 runs; earlier mixed-observer coordinate aggregates are not used as a production gate.

This is an engineering investigation on reused diagnostic batches, not a held-out performance study. Two initialization seeds and a2.29× width range cannot establish asymptotic μP behavior or reliable hyperparameter transfer. A lower-LR pass alone cannot distinguish every possible scaling error from high-LR instability. The remaining3e-3 failure must stay visible.

References: [official μP coordinate-check guidance](https://github.com/microsoft/mup#coord-check), [original Hyena skip initialization](https://github.com/HazyResearch/safari/blob/main/src/models/sequence/hyena.py#L139).
