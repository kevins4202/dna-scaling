"""Build deterministic, SHA-256-locked datasets for bio-bench-suite-v1 from held-out GTDB validation/test splits.

Runs once on vivace (where data/gtdb-100m-v1/*.jsonl live). Seed=6200, 100% deterministic.
"""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY = "bio-bench-suite-v1"
GTDB_VAL = ROOT / "data/gtdb-100m-v1/validation.jsonl"
GTDB_TEST = ROOT / "data/gtdb-100m-v1/test.jsonl"
DATA = ROOT / "data" / STUDY

# NCBI Translation Table 11 (Bacterial, Archaeal and Plant Plastid Code)
CODON_TABLE_11 = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
STOPS = {"TAA", "TAG", "TGA"}
BASES = ("A", "C", "G", "T")
ACGT_SET = set(BASES)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def gc_content(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / max(len(seq), 1)


def find_best_orf(seq: str, min_len: int = 750, min_flank: int = 256):
    """Find longest complete forward-strand ATG..STOP ORF with clean flanks."""
    best = None
    n = len(seq)
    for frame in range(3):
        i = frame
        while i + 3 <= n:
            if seq[i : i + 3] == "ATG":
                j = i + 3
                while j + 3 <= n and seq[j : j + 3] not in STOPS:
                    j += 3
                if j + 3 <= n:
                    orf_end = j + 3
                    orf_len = orf_end - i
                    if orf_len >= min_len and i >= min_flank and (n - orf_end) >= min_flank:
                        if best is None or orf_len > best[2]:
                            best = (i, orf_end, orf_len)
                    i = orf_end
                    continue
            i += 3
    return best


def sample_orf_mutations(seq: str, orf_start: int, orf_end: int, rng: random.Random):
    """Sample matched coding mutations strictly inside [orf_start+90, orf_end-90]."""
    inner_start = orf_start + 90
    inner_end = orf_end - 90
    if inner_end - inner_start < 180:
        return None

    syn_pos3_cands = []
    mis_pos3_cands = []
    mis_pos12_cands = []
    nonsense_cands = []

    for pos in range(inner_start, inner_end, 3):
        codon = seq[pos : pos + 3]
        aa = CODON_TABLE_11[codon]
        assert aa != "*"
        for offset in range(3):
            orig = codon[offset]
            for alt in BASES:
                if alt == orig:
                    continue
                mut_codon = codon[:offset] + alt + codon[offset + 1 :]
                mut_aa = CODON_TABLE_11[mut_codon]
                rec = (pos + offset, offset + 1, codon, mut_codon, aa, mut_aa, orig, alt)
                if mut_aa == "*":
                    nonsense_cands.append(rec)
                elif mut_aa == aa:
                    if offset == 2:
                        syn_pos3_cands.append(rec)
                else:
                    if offset == 2:
                        mis_pos3_cands.append(rec)
                    else:
                        mis_pos12_cands.append(rec)

    if (
        len(syn_pos3_cands) < 2
        or len(mis_pos3_cands) < 2
        or len(mis_pos12_cands) < 2
        or len(nonsense_cands) < 2
    ):
        return None

    def pick_distinct_codons(cands, k=2):
        shuffled = list(cands)
        rng.shuffle(shuffled)
        picked = []
        used_codons = set()
        for c in shuffled:
            codon_idx = (c[0] - orf_start) // 3
            if codon_idx in used_codons:
                continue
            used_codons.add(codon_idx)
            picked.append(c)
            if len(picked) == k:
                return picked
        return None

    p_syn3 = pick_distinct_codons(syn_pos3_cands, 2)
    p_mis3 = pick_distinct_codons(mis_pos3_cands, 2)
    p_mis12 = pick_distinct_codons(mis_pos12_cands, 2)
    p_non = pick_distinct_codons(nonsense_cands, 2)
    if not (p_syn3 and p_mis3 and p_mis12 and p_non):
        return None

    # Central codon for matched in-frame 3-bp deletion vs 1-bp frameshift deletion
    n_codons = (orf_end - orf_start) // 3
    mid_codon_pos = orf_start + (n_codons // 2) * 3

    variants = [
        {
            "variant_class": "wt",
            "mut_pos": None,
            "codon_pos": None,
            "ref_codon": None,
            "alt_codon": None,
            "ref_aa": None,
            "alt_aa": None,
            "sequence": seq,
        }
    ]

    for cls_name, picks in [
        ("syn_pos3", p_syn3),
        ("mis_pos3", p_mis3),
        ("mis_pos12", p_mis12),
        ("nonsense", p_non),
    ]:
        for idx, (mpos, cpos, rc, ac, raa, aaa, orig, alt) in enumerate(picks):
            mseq = seq[:mpos] + alt + seq[mpos + 1 :]
            assert len(mseq) == len(seq) and mseq[mpos] == alt and seq[mpos] == orig
            variants.append(
                {
                    "variant_class": cls_name,
                    "replicate": idx,
                    "mut_pos": mpos,
                    "codon_pos": cpos,
                    "ref_codon": rc,
                    "alt_codon": ac,
                    "ref_aa": raa,
                    "alt_aa": aaa,
                    "sequence": mseq,
                }
            )

    # In-frame 3-bp deletion (removes 1 complete codon at mid_codon_pos)
    del3_seq = seq[:mid_codon_pos] + seq[mid_codon_pos + 3 :]
    assert len(del3_seq) == len(seq) - 3
    variants.append(
        {
            "variant_class": "inframe_3bp_del",
            "replicate": 0,
            "mut_pos": mid_codon_pos,
            "codon_pos": 1,
            "ref_codon": seq[mid_codon_pos : mid_codon_pos + 3],
            "alt_codon": "---",
            "ref_aa": CODON_TABLE_11[seq[mid_codon_pos : mid_codon_pos + 3]],
            "alt_aa": "-",
            "sequence": del3_seq,
        }
    )

    # 1-bp frameshift deletion at the exact same codon start
    del1_seq = seq[:mid_codon_pos] + seq[mid_codon_pos + 1 :]
    assert len(del1_seq) == len(seq) - 1
    variants.append(
        {
            "variant_class": "frameshift_1bp",
            "replicate": 0,
            "mut_pos": mid_codon_pos,
            "codon_pos": 1,
            "ref_codon": seq[mid_codon_pos : mid_codon_pos + 3],
            "alt_codon": "-" + seq[mid_codon_pos + 1 : mid_codon_pos + 3],
            "ref_aa": CODON_TABLE_11[seq[mid_codon_pos : mid_codon_pos + 3]],
            "alt_aa": "FS",
            "sequence": del1_seq,
        }
    )
    return variants


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    rng = random.Random(6200)

    val_rows = [json.loads(line) for line in GTDB_VAL.read_text().splitlines() if line.strip()]
    assert len(val_rows) == 4096

    # 1. Periodicity panel: 1 clean 4096-bp window per unique held-out assembly (all 512 genomes)
    by_asm = {}
    for r in val_rows:
        asm = r["assembly"]
        s = r["text"].upper()
        if len(s) != 4096 or (set(s) - ACGT_SET):
            continue
        by_asm.setdefault(asm, []).append((r, s))

    periodicity_rows = []
    for asm in sorted(by_asm):
        r, s = by_asm[asm][0]
        periodicity_rows.append(
            {
                "id": r["id"],
                "assembly": asm,
                "kingdom": r.get("kingdom", "Bacteria"),
                "phylum": r.get("phylum", ""),
                "gc": gc_content(s),
                "text": s,
            }
        )
    assert len(periodicity_rows) == 512, len(periodicity_rows)

    # 2. Coding mutations panel: 256 distinct assemblies with an intact >=750 bp ORF
    orf_candidates = []
    for asm in sorted(by_asm):
        best_for_asm = None
        for r, s in by_asm[asm]:
            hit = find_best_orf(s, min_len=750, min_flank=256)
            if hit is not None:
                if best_for_asm is None or hit[2] > best_for_asm[2][2]:
                    best_for_asm = (r, s, hit)
        if best_for_asm is not None:
            orf_candidates.append(best_for_asm)

    assert len(orf_candidates) >= 256, f"Only {len(orf_candidates)} assemblies with >=750bp ORF"
    rng_orf = random.Random(6200)
    rng_orf.shuffle(orf_candidates)

    coding_records = []
    selected_orfs = 0
    for r, s, (orf_start, orf_end, orf_len) in orf_candidates:
        variants = sample_orf_mutations(s, orf_start, orf_end, rng_orf)
        if variants is None:
            continue
        orf_id = f"orf-{selected_orfs:03d}"
        for v in variants:
            coding_records.append(
                {
                    "orf_id": orf_id,
                    "source_id": r["id"],
                    "assembly": r["assembly"],
                    "kingdom": r.get("kingdom", "Bacteria"),
                    "phylum": r.get("phylum", ""),
                    "orf_start": orf_start,
                    "orf_end": orf_end,
                    "orf_len": orf_len,
                    "gc_orf": gc_content(s[orf_start:orf_end]),
                    **v,
                }
            )
        selected_orfs += 1
        if selected_orfs == 256:
            break

    assert selected_orfs == 256, selected_orfs
    assert len(coding_records) == 256 * 11, len(coding_records)

    # 3. Generation prompts: 64 distinct held-out genomes stratified evenly across GC% quartiles (16 each)
    sorted_by_gc = sorted(periodicity_rows, key=lambda x: (x["gc"], x["assembly"]))
    gen_rows = []
    q_size = len(sorted_by_gc) // 4
    rng_gen = random.Random(6201)
    for q in range(4):
        bucket = list(sorted_by_gc[q * q_size : (q + 1) * q_size])
        rng_gen.shuffle(bucket)
        for idx, item in enumerate(bucket[:16]):
            prompt = item["text"][:512]
            nat_cont = item["text"][512:1536]
            gen_rows.append(
                {
                    "prompt_idx": q * 16 + idx,
                    "gc_quartile": q,
                    "id": item["id"],
                    "assembly": item["assembly"],
                    "kingdom": item["kingdom"],
                    "phylum": item["phylum"],
                    "prompt_512": prompt,
                    "natural_continuation_1024": nat_cont,
                    "prompt_gc": gc_content(prompt),
                    "natural_gc": gc_content(nat_cont),
                }
            )
    gen_rows.sort(key=lambda x: x["prompt_idx"])
    assert len(gen_rows) == 64

    p_cod = DATA / "coding-mutations.jsonl"
    p_per = DATA / "periodicity-panel.jsonl"
    p_gen = DATA / "generation-prompts.jsonl"

    p_cod.write_text("\n".join(json.dumps(x) for x in coding_records) + "\n")
    p_per.write_text("\n".join(json.dumps(x) for x in periodicity_rows) + "\n")
    p_gen.write_text("\n".join(json.dumps(x) for x in gen_rows) + "\n")

    manifest = {
        "study": STUDY,
        "seed": 6200,
        "source_validation_sha256": sha(GTDB_VAL),
        "source_test_sha256": sha(GTDB_TEST),
        "counts": {
            "coding_orfs": 256,
            "coding_mutation_records": len(coding_records),
            "periodicity_windows": len(periodicity_rows),
            "generation_prompts": len(gen_rows),
            "generation_prompt_len": 512,
            "generation_continuation_len": 1024,
        },
        "files_sha256": {
            "coding-mutations.jsonl": sha(p_cod),
            "periodicity-panel.jsonl": sha(p_per),
            "generation-prompts.jsonl": sha(p_gen),
        },
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
