# 2B Anchors and Official $\mu$P `w768` (58M) WSD Extension (`gtdb-official-mup-ext-v1`)

Authorized November 22, 2026. Isolated from `gtdb-official-mup-grid-v1`; all prior protocols, checkpoints, and reports remain unchanged.

## Registered Runs

- **Protocol SHA-256:** `370cb51282dba81fb779835ba36d23f554509050f01847ad84c89489f30ca464`
- **Data:** Existing verified 2B screened GTDB v220 stream (`data/gtdb-100m-v1/train-100m.bin`, `488,280` samples = `61,035` updates = `1,999,994,880` target bases), identical frozen 512-genome validation panel, no test evaluation.
- **W&B group:** `gtdb-official-mup-ext-v1` in `ksong_/dna-scaling`.

| Cell | Width | Exact Params | Schedule | Steps (Start → End) | Targets | Host |
|---|---:|---:|---|---:|---:|---|
| `w768-wsd-trunk` | 768 | 58,016,688 | WSD trunk (31-step warmup, const `3e-3`) | `0 → 48,828` | 1.600B | `vivace` |
| `w512-d2000m` | 512 | 26,094,880 | Cosine (1% warmup = 610) | `0 → 61,035` | 2.000B | `vivace` |
| `w224-d2000m` | 224 | 5,223,358 | Cosine (1% warmup = 610) | `0 → 61,035` | 2.000B | `vivace` |
| `w768-wsd-d50m` | 768 | 58,016,688 | WSD 20% cosine decay (`3e-3 → 3e-4`) | `1,220 → 1,525` | 50.0M | `vivace` |
| `w768-wsd-d100m` | 768 | 58,016,688 | WSD 20% cosine decay (`3e-3 → 3e-4`) | `2,441 → 3,051` | 100.0M | `vivace` |
| `w768-wsd-d250m` | 768 | 58,016,688 | WSD 20% cosine decay (`3e-3 → 3e-4`) | `6,103 → 7,629` | 250.0M | `vivace` |
| `w768-wsd-d500m` | 768 | 58,016,688 | WSD 20% cosine decay (`3e-3 → 3e-4`) | `12,206 → 15,258` | 500.0M | `vivace` |
| `w768-wsd-d1000m` | 768 | 58,016,688 | WSD 20% cosine decay (`3e-3 → 3e-4`) | `24,414 → 30,517` | 1.000B | `vivace` |
| `w768-wsd-d2000m` | 768 | 58,016,688 | WSD 20% cosine decay (`3e-3 → 3e-4`) | `48,828 → 61,035` | 2.000B | `vivace` |

## `w768` Official $\mu$P Initialization & Verification Gates

- Uses the identical pinned Microsoft $\mu$P adapter (`scripts/gtdb_mup_ext/adapter.py`) and captured `family-shapes.json` (`base_width = 224`, `delta_width = 384`; `width_mult = 768 / 224 = 24 / 7`).
- Architecture: 12 layers (same motif), `hidden_size = 768`, `num_attention_heads = 24` (head dim 32), `num_groups_hyena = 768`, short/medium/MLP groups `= 48`.
- Before any training step, `capture` + `smoke` + `smoke-verify` strictly assert and record (`w768/init-audit.json`, `forward-contract.json`, `verification.json`):
  1. Exact trainable parameter count `== 58,016,688`.
  2. All 49 Gaussian modules reinitialized with `mup.init.normal_` using base-width stds, with empirical std of every `ninf == 2` matrix matching `base_std / sqrt(768/224)` within `[0.85, 1.15]`.
  3. All 8 `ParallelHyenaOperator.conv_bias` skip coefficients strictly `0.0`.
  4. Tied `MuSharedReadout` matches `F.linear(norm / (768/224), emb)` within `< 1e-6`; FA2 softmax scale `= 1/32`.
  5. Hidden-matrix `MuAdam` group LR multiplier `== 224/768` (`0.291667`) and weight decay `== 0.1 * (768/224)` (`0.342857`); non-matrix groups `1.0`.
  6. Separate-process strict reload + `< 1e-6` per-window validation replay on both smoke and every final endpoint.

## Execution & Scheduling

- Dynamic idle-GPU dispatcher (`scripts/gtdb_mup_ext/dispatch.py`) runs on `vivace`, polling GPUs `0, 1, 2, 4` every 5s under `logs/research/gpu-{g}.lock` so jobs claim each GPU immediately as `flow_hiql` completes without disturbing unrelated jobs.
- `w768-wsd-trunk` preserves permanent native checkpoints (BF16 weights, FP32 masters, Adam moments/step counters, RNG) at steps `{1220, 2441, 6103, 12206, 24414, 48828}`. Each cooldown branch becomes automatically runnable as soon as its trunk checkpoint receipt is written, consuming the exact contiguous next data slice with zero overlap or gap.
