"""Register immutable protocol for gtdb-24l-mup-lr-transfer-v1 on vivace."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-24l-mup-lr-transfer-v1"
OUT = ROOT / "reports" / STUDY
FAMILY_SRC = ROOT / "reports/gtdb-24l-mup-5m-lr-v1/family-shapes.json"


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
    assert len(cases) == 6
    shutil.copyfile(FAMILY_SRC, OUT / "family-shapes.json")
    family = read(OUT / "family-shapes.json")

    zeros = {
        "160": "reports/gtdb-24l-mup-5m-lr-v1/w160/canonical-zero.json",
        "352": f"reports/{STUDY}/w352/canonical-zero.json",
    }
    param_counts = {}
    for w_str, zpath in zeros.items():
        z = read(ROOT / zpath)
        assert z["optimizer_updates"] == 0
        for f, h in z["files_sha256"].items():
            assert sha(ROOT / f) == h, f
        param_counts[int(w_str)] = int(z["parameter_count"])

    for c in cases.values():
        c["parameters"] = param_counts[int(c["width"])]
    write(OUT / "cases.json", cases)

    dataset = read(ROOT / "reports/gtdb-100m-v1/dataset.json")
    binary = ROOT / "data/gtdb-100m-v1/train-100m.bin"
    assert sha(binary) == dataset["files_sha256"][str(binary.relative_to(ROOT))]
    for panel in ["validation", "validation-quick", "training-panel", "test"]:
        new = ROOT / f"data/gtdb-100m-v1/{panel}.jsonl"
        assert sha(new) == dataset["files_sha256"][str(new.relative_to(ROOT))]

    upstream = read(ROOT / "reports/gtdb-official-mup-grid-v1/protocol.json")
    bound = {
        n: h
        for n, h in upstream["files_sha256"].items()
        if n.startswith(("vendor/", "third_party/"))
        or n
        in [
            "scripts/loss_budget/common.py",
            "scripts/lr_sweep/run.py",
            "scripts/gtdb_250m/run.py",
            "scripts/gpu7_env.sh",
        ]
    }
    for n, h in bound.items():
        assert sha(ROOT / n) == h, n

    for pattern in ["scripts/gtdb_24l_mup_transfer/*", f"configs/{STUDY}/*.yml"]:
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

    proto = {
        "study": STUDY,
        "registered_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "launch_allowed": True,
        "authorization": (
            "User explicitly authorized 24-layer official-muP upper LR bracket at base width w160 (7e-3, 1e-2) "
            "plus width-transfer verification at w352 (~24.9M: 1e-3, 3e-3, 5e-3, 7e-3) at 100M tokens."
        ),
        "layers": 24,
        "base_width": 160,
        "delta_width": 320,
        "parameter_counts": {str(k): v for k, v in param_counts.items()},
        "cases": cases,
        "family_sha256": sha(OUT / "family-shapes.json"),
        "zero_sources": zeros,
        "evaluation": "same frozen 512-genome/4096-window validation; genome macro ordinary 512-vocab CE; no test evaluation",
        "files_sha256": bound,
    }
    write(OUT / "protocol.json", proto)
    ph = sha(OUT / "protocol.json")
    for w in [160, 352]:
        wdir = OUT / f"w{w}"
        wdir.mkdir(exist_ok=True)
        shutil.copyfile(OUT / "family-shapes.json", wdir / "family-shapes.json")
        write(wdir / "protocol.json", proto)
        z = read(ROOT / zeros[str(w)])
        z["protocol_sha256"] = ph
        write(wdir / "canonical-zero.json", z)
    print("REGISTERED_24L_TRANSFER", ph, "params=", param_counts)


if __name__ == "__main__":
    main()
