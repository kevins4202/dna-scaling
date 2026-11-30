"""Check whether a gtdb-completep-* cell phase is ready or already verified complete."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
study, name, mode = sys.argv[1:]
os.environ["COMPLETEP_STUDY"] = study
from register import ROOT, OUT, read, sha

p = read(OUT / "protocol.json")
c = p["cases"][name]
lw = f"L{c['layers']}-w{c['width']}"
base = OUT / lw
trial = base / name
ph = sha(base / "protocol.json")
assert p["launch_allowed"]
for n, h in p["files_sha256"].items():
    assert sha(ROOT / n) == h, n

z = read(base / "canonical-zero.json")
assert z["protocol_sha256"] == ph
for n, h in z["files_sha256"].items():
    assert sha(ROOT / n) == h, n

if mode in ["smoke", "smoke-verify"]:
    trial = base / ("smoke-" + name)
if mode in ["train", "verify"]:
    s = base / ("smoke-" + name)
    v = read(s / "verification.json")
    done = read(s / "complete.json")
    assert done["complete"] and v["strict_reload"] and v["max_window_nll_difference"] < 1e-6
    assert done["verification_sha256"] == sha(s / "verification.json")
if mode == "train" and (trial / f"step{c['steps']}-checkpoint.json").exists():
    sys.exit(3)
if (trial / "complete.json").exists():
    done = read(trial / "complete.json")
    v = read(trial / "verification.json")
    assert done["complete"] and done["protocol_sha256"] == ph
    assert done["verification_sha256"] == sha(trial / "verification.json")
    assert v["strict_reload"] and v["max_window_nll_difference"] < 1e-6
    sys.exit(3)

print("PHASE_ALLOWED", study, name, mode, flush=True)
