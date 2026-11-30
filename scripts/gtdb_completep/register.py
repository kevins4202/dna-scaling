"""Register immutable per-host protocol for any gtdb-completep-* study."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import shutil
import socket
import sys

ROOT = Path(__file__).resolve().parents[2]
STUDY = os.environ.get("COMPLETEP_STUDY") or (sys.argv[1] if len(sys.argv) > 1 else "")
assert STUDY, "Set COMPLETEP_STUDY or pass study name"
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
    host = socket.gethostname().split(".")[0]
    assert host in ("vivace", "allegro"), host
    cases = read(OUT / "cases.json")
    host_cases = {k: v for k, v in cases.items() if v["host"] == host}
    assert host_cases, host

    host_lw = sorted({(int(c["layers"]), int(c["width"])) for c in host_cases.values()})
    host_layers = sorted({L for L, _ in host_lw})

    family_shas = {}
    for L in host_layers:
        fpath = OUT / f"family-shapes-L{L}.json"
        f = read(fpath)
        assert f["schema"] == "completep-hyena-bucket1-v1" and int(f["layers"]) == L
        family_shas[str(L)] = sha(fpath)

    zeros = {}
    param_counts = {}
    for L, w in host_lw:
        lw = f"L{L}-w{w}"
        zpath = OUT / lw / "canonical-zero.json"
        z = read(zpath)
        assert z["optimizer_updates"] == 0 and int(z["layers"]) == L and int(z["width"]) == w
        for f, h in z["files_sha256"].items():
            assert sha(ROOT / f) == h, f
        zeros[lw] = str(zpath.relative_to(ROOT))
        param_counts[lw] = int(z["parameter_count"])

    for c in host_cases.values():
        c["parameters"] = param_counts[f"L{c['layers']}-w{c['width']}"]

    dataset = read(ROOT / "reports/gtdb-100m-v1/dataset.json")
    binary = ROOT / "data/gtdb-100m-v1/train-100m.bin"
    assert sha(binary) == dataset["files_sha256"][str(binary.relative_to(ROOT))]
    for panel in ["validation", "validation-quick", "training-panel", "test"]:
        p = ROOT / f"data/gtdb-100m-v1/{panel}.jsonl"
        assert sha(p) == dataset["files_sha256"][str(p.relative_to(ROOT))]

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
        ]
    }
    for n, h in bound.items():
        assert sha(ROOT / n) == h, n

    for pattern in ["scripts/gtdb_completep/*.py", "scripts/gtdb_completep/*.sh", f"configs/{STUDY}/*.yml"]:
        for p in sorted(ROOT.glob(pattern)):
            if p.is_file():
                bound[str(p.relative_to(ROOT))] = sha(p)

    bound[f"reports/{STUDY}/cases.json"] = sha(OUT / "cases.json")
    for L in host_layers:
        bound[f"reports/{STUDY}/family-shapes-L{L}.json"] = family_shas[str(L)]
    for n in [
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
        "host": host,
        "registered_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "launch_allowed": True,
        "parameterization": "CompleteP (alpha=1, base 12L w224) + Bucket-1 Hyena filters (lr=base_lr/m_d, wd=0, eps=hidden_eps)",
        "base_layers": 12,
        "base_width": 224,
        "delta_width": 448,
        "depth_alpha": 1.0,
        "parameter_counts": param_counts,
        "cases": cases,
        "family_sha256": family_shas,
        "zero_sources": zeros,
        "evaluation": "same frozen 512-genome/4096-window validation; genome macro ordinary 512-vocab CE; no test evaluation",
        "files_sha256": bound,
    }
    write(OUT / "protocol.json", proto)
    ph = sha(OUT / "protocol.json")
    for L, w in host_lw:
        lw = f"L{L}-w{w}"
        wdir = OUT / lw
        wdir.mkdir(exist_ok=True)
        shutil.copyfile(OUT / f"family-shapes-L{L}.json", wdir / f"family-shapes-L{L}.json")
        write(wdir / "protocol.json", proto)
        z = read(ROOT / zeros[lw])
        z["protocol_sha256"] = ph
        write(wdir / "canonical-zero.json", z)
    print(f"REGISTERED_COMPLETEP_{STUDY}_{host.upper()}", ph, "params=", param_counts)


if __name__ == "__main__":
    main()
