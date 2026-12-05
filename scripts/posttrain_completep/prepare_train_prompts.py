"""Prepare zero-leakage GTDB training-split prompts and natural p95 repeat thresholds for post-training.

Reads ONLY from data/gtdb-100m-v1/train-100m.bin + train-100m-coordinates.jsonl
and explicitly asserts zero assembly overlap with validation.jsonl and test.jsonl.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import rewards

TRAIN_BIN = ROOT / "data/gtdb-100m-v1/train-100m.bin"
TRAIN_META = ROOT / "data/gtdb-100m-v1/train-100m-coordinates.jsonl"
VAL_JSONL = ROOT / "data/gtdb-100m-v1/validation.jsonl"
TEST_JSONL = ROOT / "data/gtdb-100m-v1/test.jsonl"
OUT_DIR = ROOT / "data/posttrain-completep-v1"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    heldout_assemblies = set()
    for p in (VAL_JSONL, TEST_JSONL):
        with p.open() as f:
            for line in f:
                r = json.loads(line)
                heldout_assemblies.add(r.get("assembly") or r.get("genome"))

    raw = np.memmap(TRAIN_BIN, dtype=np.uint8, mode="r")
    n_samples = len(raw) // 4097
    assert len(raw) == n_samples * 4097

    # Collect up to 1,024 distinct train genomes (1 window each) for GC stratification + p95 repeat ceilings
    candidates = []
    seen_asm = set()
    with TRAIN_META.open() as f:
        for idx, line in enumerate(f):
            if idx >= n_samples:
                break
            m = json.loads(line)
            assert m["split"] == "train"
            asm = m["assembly"]
            assert asm not in heldout_assemblies, f"LEAKAGE DETECTED: {asm}"
            if asm in seen_asm:
                continue
            seq = bytes(raw[idx * 4097 : (idx + 1) * 4097]).decode("ascii")
            assert hashlib.sha256(seq.encode("ascii")).hexdigest() == m["text_sha256"]
            if len(seq) < 4096 or set(seq[:4096]) - rewards.ACGT_SET:
                continue
            seen_asm.add(asm)
            p512 = seq[:512]
            pgc = rewards.gc_fraction(p512)
            candidates.append(
                {
                    "sample_idx": idx,
                    "assembly": asm,
                    "species": m.get("species", ""),
                    "prompt_512": p512,
                    "prompt_gc": pgc,
                    "natural_continuation_1536": seq[512:2048],
                    "full_4096": seq[:4096],
                }
            )
            if len(candidates) >= 1024:
                break

    assert len(candidates) == 1024, len(candidates)

    # Compute natural 95th-percentile repeat/homopolymer ceilings strictly on GTDB training windows
    rep_vals = []
    homo_vals = []
    for c in candidates:
        s = c["full_4096"]
        for b in range(8):
            _, rep_k8, homo6 = rewards.chunk_repeat_and_homo(s[b * 512 : (b + 1) * 512])
            rep_vals.append(rep_k8)
            homo_vals.append(homo6)
    thresholds = {
        "repeat_k8_density_p95": float(np.percentile(rep_vals, 95)),
        "homo6_rate_p95": float(np.percentile(homo_vals, 95)),
        "repeat_k8_density_mean": float(np.mean(rep_vals)),
        "homo6_rate_mean": float(np.mean(homo_vals)),
        "n_train_windows": len(rep_vals),
    }

    # Stratify 256 train prompts evenly across 4 GC quartiles (64 per quartile)
    candidates.sort(key=lambda c: c["prompt_gc"])
    selected = []
    for q in range(4):
        q_slice = candidates[q * 256 : (q + 1) * 256]
        # Deterministic evenly spaced draw of 64 per quartile
        for j in range(64):
            item = dict(q_slice[j * 4])
            item.pop("full_4096")
            item["prompt_idx"] = len(selected)
            item["gc_quartile"] = q
            selected.append(item)

    # Interleave quartiles so any prefix slice (e.g., first 64 prompts for DPO, next 96 for GRPO) is GC-balanced
    interleaved = []
    for j in range(64):
        for q in range(4):
            rec = dict(selected[q * 64 + j])
            rec["prompt_idx"] = len(interleaved)
            interleaved.append(rec)

    prompts_path = OUT_DIR / "train-prompts.jsonl"
    prompts_path.write_text("\n".join(json.dumps(r) for r in interleaved) + "\n")
    manifest = {
        "description": "Zero-leakage GC-stratified GTDB training-split prompts and train-only natural p95 repeat thresholds.",
        "n_prompts": len(interleaved),
        "heldout_overlap": 0,
        "thresholds": thresholds,
        "train_prompts_sha256": sha256_file(prompts_path),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PREPARED {len(interleaved)} train prompts -> {prompts_path}")
    print("TRAIN_THRESHOLDS:", json.dumps(thresholds, indent=2))


if __name__ == "__main__":
    main()
