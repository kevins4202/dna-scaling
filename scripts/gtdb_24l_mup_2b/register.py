"""Register immutable per-host protocol for gtdb-24l-mup-2b-v1 on vivace or allegro."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil
import socket

ROOT = Path(__file__).resolve().parents[2]
STUDY = "gtdb-24l-mup-2b-v1"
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
    host = socket.gethostname().split(".")[0]
    assert host in ("vivace", "allegro"), host
    cases = read(OUT / "cases.json")
    host_cases = {k: v for k, v in cases.items() if v["host"] == host}
    assert host_cases, host
    shutil.copyfile(FAMILY_SRC, OUT / "family-shapes.json")

    all_zeros = {
        "160": "reports/gtdb-24l-mup-5m-lr-v1/w160/canonical-zero.json",
        "224": f"reports/{STUDY}/w224/canonical-zero.json",
        "256": f"reports/{STUDY}/w256/canonical-zero.json",
        "320": f"reports/{STUDY}/w320/canonical-zero.json",
        "352": "reports/gtdb-24l-mup-lr-transfer-v1/w352/canonical-zero.json",
        "544": f"reports/{STUDY}/w544/canonical-zero.json",
        "704": f"reports/{STUDY}/w704/canonical-zero.json",
    }
    host_widths = sorted({int(c["width"]) for c in host_cases.values()})
    zeros = {str(w): all_zeros[str(w)] for w in host_widths}
    param_counts = {}
    for w_str, zpath in zeros.items():
        z = read(ROOT / zpath)
        assert z["optimizer_updates"] == 0
        for f, h in z["files_sha256"].items():
            assert sha(ROOT / f) == h, f
        param_counts[int(w_str)] = int(z["parameter_count"])

    for c in host_cases.values():
        c["parameters"] = param_counts[int(c["width"])]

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
        or n
        in [
            "scripts/loss_budget/common.py",
            "scripts/lr_sweep/run.py",
            "scripts/gtdb_250m/run.py",
        ]
    }
    for n, h in bound.items():
        assert sha(ROOT / n) == h, n

    for pattern in ["scripts/gtdb_24l_mup_2b/*", f"configs/{STUDY}/*.yml"]:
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

    base_lr = next(iter(host_cases.values()))["base_peak_lr"]
    proto = {
        "study": STUDY,
        "host": host,
        "registered_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "launch_allowed": True,
        "authorization": (
            f"User authorized 24-layer official-muP 2B-token pure-cosine width scaling series "
            f"(7 matched widths w160..w704 split across vivace H100s + allegro A6000s, base_peak_lr={base_lr})."
        ),
        "layers": 24,
        "base_width": 160,
        "delta_width": 320,
        "base_peak_lr": base_lr,
        "parameter_counts": {str(k): v for k, v in sorted(param_counts.items())},
        "cases": cases,
        "family_sha256": sha(OUT / "family-shapes.json"),
        "zero_sources": zeros,
        "evaluation": "same frozen 512-genome/4096-window validation; genome macro ordinary 512-vocab CE; no test evaluation",
        "files_sha256": bound,
    }
    write(OUT / "protocol.json", proto)
    ph = sha(OUT / "protocol.json")
    for w in host_widths:
        wdir = OUT / f"w{w}"
        wdir.mkdir(exist_ok=True)
        shutil.copyfile(OUT / "family-shapes.json", wdir / "family-shapes.json")
        write(wdir / "protocol.json", proto)
        z = read(ROOT / zeros[str(w)])
        z["protocol_sha256"] = ph
        write(wdir / "canonical-zero.json", z)
    print(f"REGISTERED_24L_2B_{host.upper()}", ph, "params=", param_counts)


if __name__ == "__main__":
    main()
