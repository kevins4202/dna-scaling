"""Screen full 2B GTDB training stream (488,280 windows) on presto CPU, both strands."""
import collections
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/regulatory-bench-full-v1"
SRC_DATA = ROOT / "data/regulatory-bench-v1"
OUT = ROOT / "reports/regulatory-bench-full-v1"
OUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "toolchains/regulatory-bench-deps"))
import ahocorasick


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def write(p: Path, d: dict) -> None:
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    t.replace(p)


def rc(s: str) -> str:
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def main() -> None:
    lock = (OUT / "overlap-2b.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (OUT / "overlap-summary.json").exists():
        assert json.loads((OUT / "overlap-summary.json").read_text())["complete"]
        print("OVERLAP_2B_ALREADY_COMPLETE")
        return

    start = time.time()
    rec_path = SRC_DATA / "records.jsonl"
    manifest = json.loads((SRC_DATA / "manifest.json").read_text())
    assert sha(rec_path) == manifest["records_sha256"]
    records = [json.loads(l) for l in rec_path.read_text().splitlines()]
    queries = {
        hashlib.sha256(s.encode()).hexdigest(): s
        for r in records
        for s in [r["sequence"], r["promoter"], r.get("rbs")]
        if s
    }

    train = ROOT / "data/gtdb-100m-v1/train-100m.bin"
    source_sha = sha(train)
    dataset = json.loads((ROOT / "reports/gtdb-100m-v1/dataset.json").read_text())
    assert source_sha == dataset["files_sha256"][str(train.relative_to(ROOT))]
    count = 61035 * 8  # 488,280 windows = full 1,999,994,880-target 2B stream
    assert count == dataset["train_samples"]

    arr = np.memmap(train, dtype=np.uint8, mode="r", shape=(count, 4097))
    fasta = DATA / "training-windows-2b.fasta"
    if not fasta.exists():
        with fasta.open("w") as f:
            for i, row in enumerate(arr):
                s = bytes(row).decode("ascii").upper()
                f.write(f">w{i}\n" + s.replace("\x01", "N") + "\n")

    keyed = collections.defaultdict(list)
    for q, s in queries.items():
        keyed[s].append((q, "+"))
        keyed[rc(s)].append((q, "-"))
    A = ahocorasick.Automaton()
    for s, v in keyed.items():
        A.add_word(s, v)
    A.make_automaton()

    exact = {}
    for startrow in range(0, len(arr), 2000):
        text = "\n".join(bytes(r).decode("ascii").upper() for r in arr[startrow : startrow + 2000])
        for end, hits in A.iter(text):
            for q, strand in hits:
                if q not in exact:
                    exact[q] = {"window": startrow + (end // 4098), "strand": strand}
    write(
        OUT / "overlap-exact.json",
        {
            "queries": exact,
            "training_sha256": source_sha,
            "training_windows": len(arr),
            "both_strands": True,
            "window_boundaries_preserved": True,
        },
    )
    print("EXACT_2B_DONE", len(exact), "queries", flush=True)

    nearquery = DATA / "queries-length30.fasta"
    with nearquery.open("w") as f:
        for q, s in sorted(queries.items()):
            if len(s) >= 30:
                f.write(">" + q + "\n" + s + "\n")

    tool = ROOT / "toolchains/blast-2.16.0"
    env = dict(
        os.environ,
        LD_LIBRARY_PATH=str(tool / "lib") + ":/home/ksong37/miniconda3/envs/cis6200/lib:" + os.environ.get("LD_LIBRARY_PATH", ""),
    )
    db = DATA / "blast-training-2b"
    hits = OUT / "overlap-blast.tsv"
    if not Path(str(db) + ".ndb").exists():
        subprocess.run(
            [str(tool / "bin/makeblastdb"), "-in", str(fasta), "-dbtype", "nucl", "-out", str(db), "-blastdb_version", "5"],
            env=env,
            check=True,
        )
    command = [
        str(tool / "bin/blastn"),
        "-task", "blastn-short",
        "-query", str(nearquery),
        "-db", str(db),
        "-word_size", "7",
        "-dust", "no",
        "-soft_masking", "false",
        "-evalue", "1000",
        "-perc_identity", "90",
        "-qcov_hsp_perc", "90",
        "-max_target_seqs", "1",
        "-num_threads", "8",
        "-outfmt", "6 qseqid sseqid pident length qstart qend qlen sstart send bitscore",
        "-out", str(hits),
    ]
    subprocess.run(command, env=env, check=True)

    near = {}
    for l in hits.read_text().splitlines():
        x = l.split("\t")
        q, subject = x[:2]
        identity = float(x[2])
        coverage = (abs(int(x[5]) - int(x[4])) + 1) / int(x[6])
        if identity >= 90 and coverage >= 0.9:
            near.setdefault(q, {"subject": subject, "identity_pct": identity, "query_coverage": coverage})
    write(
        OUT / "overlap-near.json",
        {
            "queries": near,
            "command": command,
            "blast_version": subprocess.check_output([str(tool / "bin/blastn"), "-version"], env=env, text=True),
            "training_sha256": source_sha,
        },
    )

    counts = collections.defaultdict(collections.Counter)
    for r in records:
        ids = {k: hashlib.sha256(r[k].encode()).hexdigest() for k in ["sequence", "promoter", "rbs"] if r.get(k)}
        r["overlap"] = {k: {"exact": q in exact, "near90": q in near, "length": len(r[k])} for k, q in ids.items()}
        r["clean_primary"] = not any(
            (v["exact"] or v["near90"]) and (k == "sequence" or (k == "promoter" and v["length"] >= 40))
            for k, v in r["overlap"].items()
        )
        c = counts[r["dataset"]]
        c["all"] += 1
        c["clean_primary"] += int(r["clean_primary"])
        c["full_exact"] += int(r["overlap"]["sequence"]["exact"])
        c["full_near90"] += int(r["overlap"]["sequence"]["near90"])
        c["component_RBS_exact"] += int(r["overlap"].get("rbs", {}).get("exact", False))

    p = DATA / "screened-records.jsonl"
    with p.open("w") as f:
        for r in records:
            f.write(json.dumps(r, allow_nan=False) + "\n")

    write(
        OUT / "overlap-summary.json",
        {
            "complete": True,
            "counts": {k: dict(v) for k, v in counts.items()},
            "screened_records_sha256": sha(p),
            "training_sha256": source_sha,
            "training_windows": len(arr),
            "scope": "Full 1,999,994,880-target (2B) GTDB stream; contains exact 50M/100M/250M/500M/1B prefixes, both DNA strands",
            "elapsed_seconds": time.time() - start,
        },
    )
    print("OVERLAP_2B_COMPLETE", json.dumps({k: dict(v) for k, v in counts.items()}), flush=True)


if __name__ == "__main__":
    main()
