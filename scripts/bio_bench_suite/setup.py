"""Generate configs and models.json for bio-bench-suite-v1 (Col A union Last Row = 12 models)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "bio-bench-suite-v1"
REG_MODELS = ROOT / "reports/regulatory-bench-full-v1/models.json"
REG_CFG_DIR = ROOT / "configs/regulatory-bench-full-v1"
OUT = ROOT / "reports" / STUDY
CFG_DIR = ROOT / "configs" / STUDY

# Exact 12 models: Col A (all 7 sizes at 1B) union Last Row (w1024 across all 6 budgets 50M..2B)
SELECTED = [
    ("w512-d1000m", 1, ["col_a_1b"]),
    ("w768-d1000m", 2, ["col_a_1b"]),
    ("w224-d1000m", 3, ["col_a_1b"]),
    ("w320-d1000m", 4, ["col_a_1b"]),
    ("w384-d1000m", 5, ["col_a_1b"]),
    ("w448-d1000m", 6, ["col_a_1b"]),
    ("w1024-d50m", 7, ["row_w1024"]),
    ("w1024-d100m", 8, ["row_w1024"]),
    ("w1024-d250m", 9, ["row_w1024"]),
    ("w1024-d500m", 10, ["row_w1024"]),
    ("w1024-d1000m", 11, ["col_a_1b", "row_w1024"]),
    ("w1024-d2000m", 12, ["row_w1024"]),
]


def main() -> None:
    reg = json.loads(REG_MODELS.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)

    models = {}
    for idx, (mid, priority, slices) in enumerate(SELECTED):
        src = dict(reg["models"][mid])
        cfg_text = (REG_CFG_DIR / f"{mid}.yml").read_text()
        port = 32501 + idx
        cfg_text, n1 = re.subn(r"^master_port:\s*\d+$", f"master_port: {port}", cfg_text, flags=re.M)
        cfg_text, n2 = re.subn(r"^log-dir:\s*.*$", f"log-dir: ../../logs/{STUDY}/{mid}", cfg_text, flags=re.M)
        assert n1 == 1 and n2 == 1, (mid, n1, n2)
        (CFG_DIR / f"{mid}.yml").write_text(cfg_text)

        src["priority"] = priority
        src["slices"] = slices
        src["config_path"] = f"configs/{STUDY}/{mid}.yml"
        models[mid] = src

    manifest = {
        "study": STUDY,
        "selection": "Col A (all 7 widths at 1B) union Last Row (w1024 across 50M..2B) = 12 unique checkpoints",
        "benchmarks": {
            "b2_coding_mutations": {
                "description": "Zero-shot prokaryotic genetic-code & reading-frame mutational sensitivity on 256 held-out GTDB validation ORFs (>=750 bp, NCBI Table 11)",
                "contrasts": [
                    "syn_pos3",
                    "mis_pos3",
                    "mis_pos12",
                    "nonsense",
                    "inframe_3bp_del",
                    "frameshift_1bp",
                ],
                "scoring": "batch 1, 4096-bp native context, BF16 weights, reference_fft, FP32 CE, FP64 accumulation",
            },
            "b3_codon_periodicity": {
                "description": "3-bp codon periodicity in per-base NLL across 512 genome-balanced GTDB validation windows + exact codon pos 1/2/3 NLL inside 256 curated ORFs",
                "scoring": "batch 1, 4096-bp context, BF16 weights, reference_fft, FP32 CE, FP64 accumulation",
            },
            "b4a_gtdb_test_nll": {
                "description": "One-shot untouched GTDB 512-genome Test split NLL (4,096 windows)",
                "scoring": "exact ref.evaluate, batch 1, BF16 weights, reference_fft, FP32 CE, FP64 accumulation",
            },
            "b4b_generation_structure": {
                "description": "Free-generation prokaryotic biological structure (no CNN): 64 GC-stratified held-out 512-bp prompts -> 1,024-bp continuations (T=1.0, full-vocab sampling) vs matched natural continuations",
                "metrics": [
                    "valid_acgt_fraction",
                    "gc_abs_error_vs_prompt",
                    "gc_corr_with_prompt",
                    "longest_orf_bp_mean",
                    "longest_orf_bp_median",
                    "orf_ge300_coverage",
                    "frame_stop_asymmetry",
                    "kmer3_jsd",
                    "kmer6_jsd",
                    "kmer4_entropy_bits",
                    "homopolymer_ge10_rate",
                    "zlib_compression_ratio",
                ],
            },
        },
        "models": models,
    }
    (OUT / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(models)} models to {OUT / 'models.json'} and configs to {CFG_DIR}")


if __name__ == "__main__":
    main()
