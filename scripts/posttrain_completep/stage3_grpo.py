"""Stage 3 (CIS 6200 Topic 5B): On-Policy GRPO / Group-Baseline REINFORCE with Verifiable Bio Reward.

Online loop:
  - For iter = 1..N_ITERS (default 12), take 8 GC-balanced GTDB train prompts -> sample G=4 rollouts of
    1,024 bp (2 x 512-bp chunks) from the CURRENT policy (32 rollouts/iter).
  - Score each rollout with R_full (verifiable prompt-local reward) -> group-normalized advantage A_{p,g}.
  - Compute exact reference per-token log-probs by briefly swapping in frozen CPU base weights (0 extra VRAM,
    100% hook-safe on both 12L and 24L).
  - Optimize clipped GRPO surrogate + non-negative Schulman per-token KL penalty using native CompleteP engine.
  - Save native Savanna checkpoint for frozen 5-suite held-out evaluation.
"""
from __future__ import annotations
import contextlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/gtdb_completep"))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
from savanna.arguments import GlobalConfig
from savanna.checkpointing import save_ds_checkpoint
from savanna.initialize import initialize_megatron

import rewards
import stage1_decoding as s1
import stage2_dpo as s2

spec_ref = importlib.util.spec_from_file_location("reference", ROOT / "scripts/gtdb_250m/run.py")
ref = importlib.util.module_from_spec(spec_ref)
spec_ref.loader.exec_module(ref)

PT_DATA = ROOT / "data/posttrain-completep-v1"
STUDY = os.environ.get("POSTTRAIN_STUDY", "posttrain-completep-12l-w1024-v1")
OUT = ROOT / "reports" / STUDY / "stage3_grpo"
CKPT_ROOT = ROOT / "checkpoints" / STUDY / "stage3_grpo"


def clone_state_cpu(module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def load_state_inplace(module, state_cpu: dict) -> None:
    device_state = {k: v.to(next(module.parameters()).device) for k, v in state_cpu.items()}
    module.load_state_dict(device_state, strict=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rmode = os.environ.get("POSTTRAIN_REWARD_MODE", "full")
    assert rmode in ("full", "gc_only"), rmode
    n_iters = int(os.environ.get("GRPO_ITERS", "12"))
    prompts_per_iter = int(os.environ.get("GRPO_PROMPTS_PER_ITER", "8"))
    group_size = int(os.environ.get("GRPO_GROUP_SIZE", "4"))
    gen_len = int(os.environ.get("GRPO_GEN_LEN", "1024"))
    ppo_epochs = int(os.environ.get("GRPO_PPO_EPOCHS", "2"))
    clip_eps = float(os.environ.get("GRPO_CLIP_EPS", "0.2"))
    beta_kl = float(os.environ.get("GRPO_BETA_KL", "0.1"))
    base_lr = float(os.environ.get("GRPO_BASE_LR", "2e-5"))
    micro_bs = int(os.environ.get("GRPO_MICRO_BS", "4"))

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
    ref_state_cpu = clone_state_cpu(engine.module)

    manifest = json.loads((PT_DATA / "manifest.json").read_text())
    thresholds = manifest["thresholds"]
    # Use prompts [64:256] (disjoint from DPO's [0:64], still 100% GTDB train split & GC-balanced)
    train_prompts = ref.rows(PT_DATA / "train-prompts.jsonl")[64:]

    hooks = s1.register_contiguous_hooks(engine.module)
    t0 = time.time()
    opt_step = 0
    history = []

    for it in range(n_iters):
        t_it = time.time()
        start_p = (it * prompts_per_iter) % len(train_prompts)
        batch_p = [train_prompts[(start_p + j) % len(train_prompts)] for j in range(prompts_per_iter)]
        exp_prompts = [p["prompt_512"] for p in batch_p for _ in range(group_size)]

        # 1. Sample online rollouts from CURRENT policy
        engine.eval()
        gens = s1.generate_continuations(
            engine,
            exp_prompts,
            gen_len=gen_len,
            seed_offset=90000 + it * 1000,
            tag=f"grpo_it{it + 1}",
            temperature=1.0,
            top_p=1.0,
            init_batch_size=len(exp_prompts),
        )

        # 2. Score rollouts and compute group-normalized advantages
        raw_rewards = []
        raw_gcs = []
        raw_jsds = []
        for pseq, gseq in zip(exp_prompts, gens):
            sc = rewards.score_rollout(pseq, gseq, thresholds, mode=rmode)
            raw_rewards.append(sc["reward"])
            raw_gcs.append(sc["mean_gc_err"])
            raw_jsds.append(sc["mean_jsd3_prompt_bits"])

        advs = []
        for pi in range(prompts_per_iter):
            grp = np.array(raw_rewards[pi * group_size : (pi + 1) * group_size], dtype=np.float64)
            std = float(grp.std())
            if std < 1e-6:
                advs.extend([0.0] * group_size)
            else:
                advs.extend(((grp - grp.mean()) / (std + 1e-6)).tolist())

        # 3. Record old_tok_logp under current policy, then ref_tok_logp via quick CPU weight swap
        old_logps = []
        for s0 in range(0, len(exp_prompts), 8):
            lp = s2.continuation_logps(engine, exp_prompts[s0 : s0 + 8], gens[s0 : s0 + 8], grad=False)
            old_logps.append(lp.cpu())
        old_logps = torch.cat(old_logps, dim=0)

        cur_state_cpu = clone_state_cpu(engine.module)
        load_state_inplace(engine.module, ref_state_cpu)
        ref_logps = []
        for s0 in range(0, len(exp_prompts), 8):
            lp = s2.continuation_logps(engine, exp_prompts[s0 : s0 + 8], gens[s0 : s0 + 8], grad=False)
            ref_logps.append(lp.cpu())
        ref_logps = torch.cat(ref_logps, dim=0)
        load_state_inplace(engine.module, cur_state_cpu)

        # 4. Clipped GRPO policy gradient + Schulman per-token KL penalty
        engine.train()
        s2.set_completep_lr(engine, base_lr)
        it_losses, it_kls, it_clips = [], [], []
        for _ in range(ppo_epochs):
            for s0 in range(0, len(exp_prompts), micro_bs):
                sl = slice(s0, s0 + micro_bs)
                cur_lp = s2.continuation_logps(engine, exp_prompts[sl], gens[sl], grad=True)
                old_lp = old_logps[sl].to("cuda")
                ref_lp = ref_logps[sl].to("cuda")
                adv = torch.tensor(advs[sl], device="cuda", dtype=torch.float32).unsqueeze(-1)

                log_ratio = (cur_lp - old_lp).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                pg_loss = -torch.minimum(surr1, surr2)

                ref_diff = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                kl_est = torch.exp(ref_diff) - ref_diff - 1.0
                loss = (pg_loss + beta_kl * kl_est).mean()

                engine.backward(loss)
                engine.step()
                actual_max_lr = max(g["lr"] for g in engine.optimizer.param_groups)
                assert actual_max_lr <= base_lr * 1.05, f"LR scheduler hijack detected: {actual_max_lr}"
                if engine.is_gradient_accumulation_boundary():
                    opt_step += 1

                with torch.no_grad():
                    it_losses.append(float(loss.item()))
                    it_kls.append(float(kl_est.mean().item()))
                    it_clips.append(float(((ratio - 1.0).abs() > clip_eps).float().mean().item()))

        rec = {
            "iter": it + 1,
            "opt_step": opt_step,
            "mean_reward": float(np.mean(raw_rewards)),
            "mean_gc_err": float(np.mean(raw_gcs)),
            "mean_jsd3_prompt_bits": float(np.mean(raw_jsds)),
            "loss": float(np.mean(it_losses)),
            "kl_per_tok": float(np.mean(it_kls)),
            "clip_frac": float(np.mean(it_clips)),
            "iter_seconds": time.time() - t_it,
        }
        history.append(rec)
        print("GRPO_ITER", json.dumps(rec), flush=True)

    for h in hooks:
        h.remove()

    run_tag = f"grpo_{rmode}_kl{str(beta_kl).replace('.', 'p')}"
    save_dir = CKPT_ROOT / run_tag
    save_dir.mkdir(parents=True, exist_ok=True)
    c.save = str(save_dir)
    engine.eval()
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        save_ds_checkpoint(opt_step, engine, c)

    summary = {
        "method": "GRPO",
        "reward_mode": rmode,
        "run_tag": run_tag,
        "n_iters": n_iters,
        "prompts_per_iter": prompts_per_iter,
        "group_size": group_size,
        "gen_len": gen_len,
        "beta_kl": beta_kl,
        "clip_eps": clip_eps,
        "base_lr": base_lr,
        "opt_steps": opt_step,
        "checkpoint_dir": str(save_dir.relative_to(ROOT)),
        "checkpoint_step": opt_step,
        "history": history,
        "elapsed_seconds": time.time() - t0,
    }
    ref.write(OUT / f"{run_tag}_train_summary.json", summary)
    print(f"SAVED_GRPO_CKPT {save_dir} step={opt_step}", flush=True)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
