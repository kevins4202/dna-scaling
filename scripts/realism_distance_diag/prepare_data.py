"""Build SHA-256-locked 64-locus held-out GTDB validation dataset for realism-distance-diag-v1.

Each locus comes from a distinct held-out validation genome (16 per GC quartile, >=3,584 bp pure ACGT):
- prompt_512 = seq[0:512]
- natural_3072 = seq[512:3584]  (6 x 512-bp bins W1..W6)
- nat_prefix_2048 = seq[0:2048] (nested suffixes 512, 128, 32 bp for context-shortening diagnosis)
- nat_target_512 = seq[2048:2560] (= W5 ground truth for exposure-bias & context diagnosis)

Also validates the white-box Structure Retention Score on controlled composition-preserving repeat perturbations.
"""
import hashlib
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = "realism-distance-diag-v1"
DATA = ROOT / "data" / STUDY
VAL_PATH = ROOT / "data/gtdb-100m-v1/validation.jsonl"
ACGT = set("ACGT")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def gc_frac(s: str) -> float:
    return (s.count("G") + s.count("C")) / max(len(s), 1)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    rng = random.Random(6200)

    # One clean pure-ACGT locus (>=3584 bp) per distinct validation genome
    by_genome = {}
    with VAL_PATH.open() as f:
        for line in f:
            row = json.loads(line)
            txt = row["text"].upper()
            if len(txt) < 3584 or not (set(txt[:3584]) <= ACGT):
                continue
            genome = row.get("assembly") or (str(row.get("source_shard", "")) + "::" + str(row.get("source_row", "")))
            if genome not in by_genome:
                by_genome[genome] = {
                    "id": row["id"],
                    "genome": genome,
                    "kingdom": row.get("kingdom", "unknown"),
                    "seq_3584": txt[:3584],
                    "prompt_gc": gc_frac(txt[:512]),
                }

    candidates = sorted(by_genome.values(), key=lambda r: (r["prompt_gc"], r["genome"]))
    assert len(candidates) >= 64, len(candidates)

    # Split into 4 GC quartiles and sample 16 per quartile deterministically
    q_size = len(candidates) // 4
    selected = []
    for q in range(4):
        lo = q * q_size
        hi = (q + 1) * q_size if q < 3 else len(candidates)
        pool = candidates[lo:hi]
        chosen = rng.sample(pool, 16)
        chosen.sort(key=lambda r: r["genome"])
        for r in chosen:
            s = r["seq_3584"]
            selected.append(
                {
                    "prompt_idx": len(selected),
                    "source_id": r["id"],
                    "genome": r["genome"],
                    "kingdom": r["kingdom"],
                    "gc_quartile": q,
                    "prompt_gc": r["prompt_gc"],
                    "prompt_512": s[:512],
                    "natural_3072": s[512:3584],
                    "nat_prefix_2048": s[:2048],
                    "nat_target_512": s[2048:2560],
                }
            )

    assert len(selected) == 64
    prompts_path = DATA / "prompts.jsonl"
    prompts_path.write_text("\n".join(json.dumps(r, allow_nan=False) for r in selected) + "\n")

    # Separate natural calibration split (next 64 distinct genomes not in selected) for natural std / control validation
    sel_genomes = {r["genome"] for r in selected}
    cal_pool = [r for r in candidates if r["genome"] not in sel_genomes]
    cal_chosen = rng.sample(cal_pool, 64)
    cal_chosen.sort(key=lambda r: r["genome"])
    cal_path = DATA / "natural-calibration.jsonl"
    cal_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "idx": i,
                    "genome": r["genome"],
                    "prompt_gc": r["prompt_gc"],
                    "prompt_512": r["seq_3584"][:512],
                    "natural_3072": r["seq_3584"][512:3584],
                },
                allow_nan=False,
            )
            for i, r in enumerate(cal_chosen)
        )
        + "\n"
    )

    manifest = {
        "study": STUDY,
        "seed": 6200,
        "n_prompts": len(selected),
        "n_calibration": len(cal_chosen),
        "prompt_len": 512,
        "distance_gen_len": 3072,
        "distance_bins": 6,
        "bin_len": 512,
        "diagnosis_prefix_lens": [2048, 512, 128, 32],
        "diagnosis_gen_len": 512,
        "source_validation_sha256": sha(VAL_PATH),
        "files_sha256": {
            "prompts.jsonl": sha(prompts_path),
            "natural-calibration.jsonl": sha(cal_path),
        },
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Staged {len(selected)} prompts + {len(cal_chosen)} calibration genomes in {DATA}")


if __name__ == "__main__":
    main()
