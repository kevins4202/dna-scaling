"""Stage 2 (CIS 6200 Topic 5C): On-Policy Direct Preference Optimization (DPO) on GTDB train prompts.

Pipeline:
  1. Generate K=8 on-policy 1,536-bp rollouts from frozen base CompleteP policy across 64 GC-stratified
     GTDB training-split prompts (512 rollouts total; cached to disk and reused across DPO-Full & DPO-GC-only).
  2. Construct pairwise preference pairs (top-2 vs bottom-2 per prompt -> 256 pairs) under POSTTRAIN_REWARD_MODE
     ('full' or 'gc_only').
  3. Precompute exact reference continuation log-probs from frozen base policy.
  4. Optimize KL-regularized DPO objective (beta=0.05, cosine CompleteP LR) and save native Savanna checkpoint.
"""
from __future__ import annotations
import contextlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/gtdb_completep"))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import torch.nn.functional as F
from savanna.arguments import GlobalConfig
from savanna.checkpointing import save_ds_checkpoint
from savanna.initialize import initialize_megatron

import rewards
import stage1_decoding as s1

spec_ref = importlib.util.spec_from_file_location("reference", ROOT / "scripts/gtdb_250m/run.py")
ref = importlib.util.module_from_spec(spec_ref)
spec_ref.loader.exec_module(ref)

PT_DATA = ROOT / "data/posttrain-completep-v1"
STUDY = os.environ.get("POSTTRAIN_STUDY", "posttrain-completep-12l-w1024-v1")
OUT = ROOT / "reports" / STUDY / "stage2_dpo"
CKPT_ROOT = ROOT / "checkpoints" / STUDY / "stage2_dpo"


def set_completep_lr(engine, base_lr: float) -> None:
    for g in engine.optimizer.param_groups:
        g["lr"] = base_lr * float(g.get("mup_lr_multiplier", 1.0))


def continuation_logps(engine, prompts: list[str], continuations: list[str], grad: bool = True) -> torch.Tensor:
    """Return per-token log-probs of shape (B, gen_len) for each continuation given its prompt."""
    bs = len(prompts)
    plen = len(prompts[0])
    glen = len(continuations[0])
    assert plen + glen <= 4096
    buf = torch.ones((bs, 4096), device="cuda", dtype=torch.long)
    for j, (p, c) in enumerate(zip(prompts, continuations)):
        full = (p + c).encode("ascii")
        buf[j, : plen + glen] = torch.tensor(list(full), device="cuda")
    pos_ids = torch.arange(4096, device="cuda")[None, :].expand(bs, 4096).contiguous()
    ctx = contextlib.nullcontext() if grad else torch.no_grad()
    with ctx:
        out = engine((buf, pos_ids, None))
        logits = out if isinstance(out, torch.Tensor) else out[0]
        pred = logits[:, plen - 1 : plen + glen - 1, :].float()
        logp = F.log_softmax(pred, dim=-1)
        targets = buf[:, plen : plen + glen].unsqueeze(-1)
        tok_logp = logp.gather(-1, targets).squeeze(-1)
    return tok_logp


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rmode = os.environ.get("POSTTRAIN_REWARD_MODE", "full")
    assert rmode in ("full", "gc_only"), rmode
    n_prompts = int(os.environ.get("DPO_N_PROMPTS", "64"))
    k_rollouts = int(os.environ.get("DPO_K_ROLLOUTS", "8"))
    gen_len = int(os.environ.get("DPO_GEN_LEN", "1536"))
    beta = float(os.environ.get("DPO_BETA", "0.05"))
    base_lr = float(os.environ.get("DPO_BASE_LR", "3e-5"))
    epochs = int(os.environ.get("DPO_EPOCHS", "3"))
    micro_pairs = int(os.environ.get("DPO_MICRO_PAIRS", "2"))

    c = GlobalConfig.consume_global_config()
    c.configure_distributed_args()
    c.build_tokenizer()
    c.iteration = 0
    c.load = None
    c.save = None
    initialize_megatron(global_config=c)
    torch.set_num_threads(4)

    engine = s1.load_base_engine(c)
    engine.lr_scheduler = None
    manifest = json.loads((PT_DATA / "manifest.json").read_text())
    thresholds = manifest["thresholds"]
    train_prompts = ref.rows(PT_DATA / "train-prompts.jsonl")[:n_prompts]

    # Step 1: Generate or reuse on-policy rollout bank strictly from base policy on train prompts
    bank_path = OUT / f"onpolicy_bank_p{n_prompts}_k{k_rollouts}_len{gen_len}.jsonl"
    if bank_path.exists():
        recs = ref.rows(bank_path)
        assert len(recs) == n_prompts * k_rollouts
        all_gens = [r["generated"] for r in recs]
        print(f"REUSE_DPO_BANK {bank_path} ({len(recs)} rollouts)", flush=True)
    else:
        prefixes = [p["prompt_512"] for p in train_prompts for _ in range(k_rollouts)]
        all_gens = s1.generate_continuations(
            engine, prefixes, gen_len=gen_len, seed_offset=60000, tag="dpo_bank", temperature=1.0, top_p=1.0
        )
        recs = [
            {
                "prompt_idx": train_prompts[i // k_rollouts]["prompt_idx"],
                "assembly": train_prompts[i // k_rollouts]["assembly"],
                "rollout_idx": i % k_rollouts,
                "generated": g,
            }
            for i, g in enumerate(all_gens)
        ]
        bank_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
        print(f"SAVED_DPO_BANK {bank_path} ({len(recs)} rollouts)", flush=True)

    # Step 2: Score rollouts under chosen reward mode and form top-2 vs bottom-2 preference pairs (4 pairs/prompt)
    pairs = []
    reward_gaps = []
    for pi, p in enumerate(train_prompts):
        cands = all_gens[pi * k_rollouts : (pi + 1) * k_rollouts]
        scored = sorted(
            [(rewards.score_rollout(p["prompt_512"], g, thresholds, mode=rmode)["reward"], g) for g in cands],
            key=lambda kv: kv[0],
        )
        losers = scored[:2]
        winners = scored[-2:]
        for rw, yw in winners:
            for rl, yl in losers:
                if rw > rl + 1e-6:
                    pairs.append(
                        {
                            "prompt_idx": p["prompt_idx"],
                            "prompt": p["prompt_512"],
                            "yw": yw,
                            "yl": yl,
                            "rw": rw,
                            "rl": rl,
                        }
                    )
                    reward_gaps.append(rw - rl)
    print(f"BUILT_DPO_PAIRS mode={rmode} n_pairs={len(pairs)} mean_reward_gap={np.mean(reward_gaps):.4f}", flush=True)

    # Step 3: Precompute exact reference continuation sum log-probs (frozen base policy)
    hooks = s1.register_contiguous_hooks(engine.module)
    engine.eval()
    t0 = time.time()
    for start in range(0, len(pairs), 8):
        chunk = pairs[start : start + 8]
        lp_w = continuation_logps(engine, [x["prompt"] for x in chunk], [x["yw"] for x in chunk], grad=False).sum(dim=-1)
        lp_l = continuation_logps(engine, [x["prompt"] for x in chunk], [x["yl"] for x in chunk], grad=False).sum(dim=-1)
        for item, rw_lp, rl_lp in zip(chunk, lp_w.cpu().tolist(), lp_l.cpu().tolist()):
            item["ref_logp_w"] = float(rw_lp)
            item["ref_logp_l"] = float(rl_lp)
    print(f"PRECOMPUTED_REF_LOGPS elapsed={time.time() - t0:.1f}s", flush=True)

    # Step 4: DPO training loop using DeepSpeed engine with CompleteP per-group LR scaling
    rng = random.Random(6200)
    total_micro = epochs * ((len(pairs) + micro_pairs - 1) // micro_pairs)
    gas = int(engine.gradient_accumulation_steps())
    total_opt_steps = max(1, total_micro // gas)
    engine.train()
    opt_step = 0
    history = []

    for ep in range(epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        ep_losses, ep_accs, ep_margins, ep_kls = [], [], [], []
        for idx0 in range(0, len(order), micro_pairs):
            batch = [pairs[i] for i in order[idx0 : idx0 + micro_pairs]]
            # Cosine decay with 10% warmup
            frac = min(1.0, opt_step / max(1, total_opt_steps))
            if frac < 0.1:
                lr_cur = base_lr * max(0.1, frac / 0.1)
            else:
                lr_cur = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (frac - 0.1) / 0.9)))
            set_completep_lr(engine, lr_cur)

            prompts_b = [x["prompt"] for x in batch]
            yws_b = [x["yw"] for x in batch]
            yls_b = [x["yl"] for x in batch]
            bs_cur = len(batch)
            # Single concatenated forward pass avoids DeepSpeed ZeRO Stage-1 double-reduction assertion
            lp_all = continuation_logps(engine, prompts_b + prompts_b, yws_b + yls_b, grad=True).sum(dim=-1)
            lp_w = lp_all[:bs_cur]
            lp_l = lp_all[bs_cur:]
            ref_w = torch.tensor([x["ref_logp_w"] for x in batch], device="cuda", dtype=torch.float32)
            ref_l = torch.tensor([x["ref_logp_l"] for x in batch], device="cuda", dtype=torch.float32)

            logratio_w = lp_w - ref_w
            logratio_l = lp_l - ref_l
            logits_dpo = beta * (logratio_w - logratio_l)
            loss = -F.logsigmoid(logits_dpo).mean()

            engine.backward(loss)
            engine.step()
            actual_max_lr = max(g["lr"] for g in engine.optimizer.param_groups)
            assert actual_max_lr <= base_lr * 1.05, f"LR scheduler hijack detected: {actual_max_lr}"
            if engine.is_gradient_accumulation_boundary():
                opt_step += 1

            with torch.no_grad():
                ep_losses.append(float(loss.item()))
                ep_accs.append(float((logits_dpo > 0).float().mean().item()))
                ep_margins.append(float(logits_dpo.mean().item()))
                ep_kls.append(float(0.5 * (logratio_w.abs().mean().item() + logratio_l.abs().mean().item()) / gen_len))

        rec = {
            "epoch": ep + 1,
            "opt_step": opt_step,
            "loss": float(np.mean(ep_losses)),
            "pref_acc": float(np.mean(ep_accs)),
            "margin": float(np.mean(ep_margins)),
            "mean_abs_logratio_per_tok": float(np.mean(ep_kls)),
        }
        history.append(rec)
        print("DPO_EPOCH", json.dumps(rec), flush=True)

    for h in hooks:
        h.remove()

    # Save native DeepSpeed/Savanna checkpoint for downstream frozen 5-suite evaluation
    run_tag = f"dpo_{rmode}_b{str(beta).replace('.', 'p')}"
    save_dir = CKPT_ROOT / run_tag
    save_dir.mkdir(parents=True, exist_ok=True)
    c.save = str(save_dir)
    engine.eval()
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        save_ds_checkpoint(opt_step, engine, c)

    summary = {
        "method": "DPO",
        "reward_mode": rmode,
        "run_tag": run_tag,
        "beta": beta,
        "base_lr": base_lr,
        "epochs": epochs,
        "n_prompts": n_prompts,
        "k_rollouts": k_rollouts,
        "n_pairs": len(pairs),
        "gen_len": gen_len,
        "opt_steps": opt_step,
        "checkpoint_dir": str(save_dir.relative_to(ROOT)),
        "checkpoint_step": opt_step,
        "history": history,
        "elapsed_seconds": time.time() - t0,
    }
    ref.write(OUT / f"{run_tag}_train_summary.json", summary)
    print(f"SAVED_DPO_CKPT {save_dir} step={opt_step}", flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
