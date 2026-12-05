"""Verifiable prompt-local biological rewards for inference-time alignment (Best-of-N) and RL/DPO.

Zero data leakage: every term depends ONLY on (prompt x, generated continuation y)
and natural repeat/homopolymer 95th-percentile ceilings measured strictly on the
GTDB training split. Unrewarded biological metrics (held-out target 3-mer JSD,
ORF fraction, frame-stop asymmetry, 4-mer entropy, zlib ratio, GTDB Test NLL,
coding mutations, Kosuri expression) remain completely held out to detect
reward hacking and Goodhart's Law.
"""
from __future__ import annotations
import collections
import numpy as np

ACGT_SET = set("ACGT")
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}

# Conservative defaults (overridden by exact train-split p95 thresholds in manifest)
DEFAULT_TRAIN_THRESHOLDS = {
    "repeat_k8_density_p95": 0.085,
    "homo6_rate_p95": 0.045,
}


def kmer3_dist(seq: str) -> np.ndarray:
    counts = np.zeros(64, dtype=np.float64)
    code = 0
    valid = 0
    for ch in seq.upper():
        b = BASE_TO_IDX.get(ch)
        if b is None:
            code = 0
            valid = 0
            continue
        code = ((code << 2) | b) & 63
        valid += 1
        if valid >= 3:
            counts[code] += 1.0
    tot = counts.sum()
    if tot <= 0:
        return np.full(64, 1.0 / 64.0, dtype=np.float64)
    return counts / tot


def jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    mk_p = p > 0
    mk_q = q > 0
    kl_pm = float(np.sum(p[mk_p] * np.log2(p[mk_p] / np.maximum(m[mk_p], 1e-30))))
    kl_qm = float(np.sum(q[mk_q] * np.log2(q[mk_q] / np.maximum(m[mk_q], 1e-30))))
    return 0.5 * (kl_pm + kl_qm)


def gc_fraction(seq: str) -> float:
    su = seq.upper()
    clean = [c for c in su if c in ACGT_SET]
    if not clean:
        return 0.5
    return (clean.count("G") + clean.count("C")) / len(clean)


def chunk_repeat_and_homo(seq: str) -> tuple[float, float, float]:
    """Return (valid_acgt_frac, repeat_k8_density, homo6_rate) matching realism_distance_diag."""
    su = seq.upper()
    n = max(len(su), 1)
    clean = "".join(c for c in su if c in ACGT_SET)
    nc = len(clean)
    valid_acgt = nc / n
    if nc < 8:
        return valid_acgt, 1.0, 1.0

    # Homopolymer >= 6 bp rate
    homo6_bases = 0
    i = 0
    while i < nc:
        j = i + 1
        while j < nc and clean[j] == clean[i]:
            j += 1
        if j - i >= 6:
            homo6_bases += j - i
        i = j
    homo6_rate = homo6_bases / nc

    # Exact k=8 repeat density
    counts = collections.Counter(clean[idx : idx + 8] for idx in range(nc - 7))
    repeated_occ = sum(cnt for cnt in counts.values() if cnt >= 2)
    repeat_k8_density = repeated_occ / (nc - 7)
    return valid_acgt, repeat_k8_density, homo6_rate


def score_chunk(
    prompt_seq: str,
    chunk_seq: str,
    thresholds: dict | None = None,
    mode: str = "full",
    prompt_gc: float | None = None,
    prompt_p3: np.ndarray | None = None,
) -> dict:
    """Score a single 512-bp (or arbitrary-length) generated chunk against its 512-bp prompt."""
    assert mode in ("full", "gc_only"), mode
    th = thresholds or DEFAULT_TRAIN_THRESHOLDS
    pgc = gc_fraction(prompt_seq) if prompt_gc is None else float(prompt_gc)
    pp3 = kmer3_dist(prompt_seq) if prompt_p3 is None else prompt_p3

    valid_acgt, rep_k8, homo6 = chunk_repeat_and_homo(chunk_seq)
    c_gc = gc_fraction(chunk_seq)
    gc_err = abs(c_gc - pgc)
    jsd3 = jsd_bits(kmer3_dist(chunk_seq), pp3)
    rep_excess = max(0.0, rep_k8 - float(th["repeat_k8_density_p95"]))
    homo_excess = max(0.0, homo6 - float(th["homo6_rate_p95"]))
    non_acgt_pen = 5.0 * (1.0 - valid_acgt)

    if mode == "gc_only":
        reward = -10.0 * gc_err - non_acgt_pen
    else:
        reward = -(10.0 * gc_err + 10.0 * jsd3 + 20.0 * (rep_excess + homo_excess) + non_acgt_pen)

    return {
        "reward": float(reward),
        "gc_err": float(gc_err),
        "jsd3_prompt_bits": float(jsd3),
        "repeat_k8_density": float(rep_k8),
        "homo6_rate": float(homo6),
        "rep_excess": float(rep_excess),
        "homo_excess": float(homo_excess),
        "valid_acgt": float(valid_acgt),
    }


def score_rollout(
    prompt_seq: str,
    continuation: str,
    thresholds: dict | None = None,
    mode: str = "full",
    chunk_size: int = 512,
) -> dict:
    """Chunk-averaged verifiable biological reward across all 512-bp windows of a rollout."""
    assert len(continuation) >= chunk_size, (len(continuation), chunk_size)
    pgc = gc_fraction(prompt_seq)
    pp3 = kmer3_dist(prompt_seq)
    n_chunks = len(continuation) // chunk_size
    chunks = [
        score_chunk(
            prompt_seq,
            continuation[i * chunk_size : (i + 1) * chunk_size],
            thresholds=thresholds,
            mode=mode,
            prompt_gc=pgc,
            prompt_p3=pp3,
        )
        for i in range(n_chunks)
    ]
    return {
        "mode": mode,
        "n_chunks": n_chunks,
        "reward": float(np.mean([c["reward"] for c in chunks])),
        "mean_gc_err": float(np.mean([c["gc_err"] for c in chunks])),
        "final_gc_err": float(chunks[-1]["gc_err"]),
        "mean_jsd3_prompt_bits": float(np.mean([c["jsd3_prompt_bits"] for c in chunks])),
        "final_jsd3_prompt_bits": float(chunks[-1]["jsd3_prompt_bits"]),
        "mean_rep_excess": float(np.mean([c["rep_excess"] for c in chunks])),
        "mean_homo_excess": float(np.mean([c["homo_excess"] for c in chunks])),
        "min_valid_acgt": float(min(c["valid_acgt"] for c in chunks)),
    }
