"""Register immutable protocol for gtdb-official-mup-cos-v1 on vivace, reusing audited w768/w1024 canonical-zero inits."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-official-mup-cos-v1"
OUT = ROOT / "reports" / STUDY


def read(p: Path):
    return json.loads(p.read_text())


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def write(p: Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=2) + "\n")


def main() -> None:
    cases = read(OUT / "cases.json")
    assert len(cases) == 12
    dataset = read(ROOT / "reports/gtdb-100m-v1/dataset.json")
    binary = ROOT / "data/gtdb-100m-v1/train-100m.bin"
    assert sha(binary) == dataset["files_sha256"][str(binary.relative_to(ROOT))]
    assert dataset["optimizer_updates_at_32768_tokens"] == 61035

    for panel in ["validation", "validation-quick", "training-panel", "test"]:
        new = ROOT / f"data/gtdb-100m-v1/{panel}.jsonl"
        assert sha(new) == dataset["files_sha256"][str(new.relative_to(ROOT))]

    upstream = read(ROOT / "reports/gtdb-official-mup-grid-v1/protocol.json")
    bound = {
        n: h
        for n, h in upstream["files_sha256"].items()
        if n.startswith(("vendor/", "third_party/"))
        or n in [
            "scripts/loss_budget/common.py",
            "scripts/lr_sweep/run.py",
            "scripts/gtdb_250m/run.py",
            "scripts/gpu7_env.sh",
        ]
    }
    for n, h in bound.items():
        assert sha(ROOT / n) == h, n

    for pattern in ["scripts/gtdb_mup_cos/*", f"configs/{STUDY}/*.yml"]:
        for p in sorted(ROOT.glob(pattern)):
            if p.is_file():
                bound[str(p.relative_to(ROOT))] = sha(p)

    for n in [
        f"reports/{STUDY}/cases.json",
        f"reports/{STUDY}/family-shapes.json",
        "reports/gtdb-100m-v1/dataset.json",
        "reports/gtdb-study-v1/train-genomes.jsonl",
        "reports/gtdb-study-v1/validation-genomes.jsonl",
        "reports/gtdb-study-v1/test-genomes.jsonl",
    ]:
        bound[n] = sha(ROOT / n)

    for n, h in dataset["files_sha256"].items():
        if n.endswith(".bin") or n.endswith(("/validation.jsonl", "/validation-quick.jsonl", "/training-panel.jsonl")):
            assert sha(ROOT / n) == h
            bound[n] = h

    # Reuse the exact INIT_AUDIT_PASSED canonical-zero initializations from w768 and w1024 for paired WSD-vs-Cosine comparison
    zeros = {
        "768": "reports/gtdb-official-mup-ext-v1/w768/canonical-zero.json",
        "1024": "reports/gtdb-official-mup-w1024-v1/w1024/canonical-zero.json",
    }
    for n in zeros.values():
        z = read(ROOT / n)
        for f, h in z["files_sha256"].items():
            assert sha(ROOT / f) == h, f

    proto = {
        "study": STUDY,
        "registered_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "launch_allowed": True,
        "authorization": (
            "User explicitly authorized pure full-cosine training of all 12 w768 (58M) and w1024 (102.5M) "
            "official muP cells across 50M/100M/250M/500M/1B/2B (1% warmup, cosine 0.003 -> 0.0003) "
            "to match w224..w512 exactly and eliminate the 80/20 WSD stall at 1B/2B."
        ),
        "cases": cases,
        "family_sha256": sha(OUT / "family-shapes.json"),
        "zero_sources": zeros,
        "evaluation": "same frozen 512-genome/4096-window validation; genome macro ordinary 512-vocab CE; no test evaluation",
        "files_sha256": bound,
    }
    write(OUT / "protocol.json", proto)
    ph = sha(OUT / "protocol.json")
    for w in [768, 1024]:
        wdir = OUT / f"w{w}"
        wdir.mkdir(exist_ok=True)
        shutil.copyfile(OUT / "family-shapes.json", wdir / "family-shapes.json")
        write(wdir / "protocol.json", proto)
        z = read(ROOT / zeros[str(w)])
        z["protocol_sha256"] = ph
        write(wdir / "canonical-zero.json", z)
    print("REGISTERED_COS", ph)


if __name__ == "__main__":
    main()
