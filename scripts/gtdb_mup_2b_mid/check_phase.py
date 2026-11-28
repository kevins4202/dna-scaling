"""Check whether a gtdb-official-mup-2b-mid-v1 cell phase is ready or already verified complete."""
from register import ROOT, OUT, read, sha
import sys

name, mode = sys.argv[1:]
p = read(OUT / "protocol.json")
c = p["cases"][name]
base = OUT / f"w{c['width']}"
trial = base / name
ph = sha(base / "protocol.json")
assert p["launch_allowed"]
for n, h in p["files_sha256"].items():
    assert sha(ROOT / n) == h, n

if mode == "capture":
    if (base / "canonical-zero.json").exists():
        z = read(base / "canonical-zero.json")
        assert z["protocol_sha256"] == ph
        for n, h in z["files_sha256"].items():
            assert sha(ROOT / n) == h, n
        sys.exit(3)
else:
    z = read(base / "canonical-zero.json")
    assert z["protocol_sha256"] == ph
    if mode in ["smoke", "smoke-verify"]:
        trial = base / ("smoke-recipe33-" + name)
    if mode in ["train", "verify"]:
        s = base / ("smoke-recipe33-" + name)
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

print("PHASE_ALLOWED", name, mode, flush=True)
