"""Strict causal loader for released Evo2-7B (evo2_7b_base.pt) matching gtdb-7b-reference-v1."""
from __future__ import annotations

import collections
import contextlib
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_CKPT_REL = "checkpoints/released-evo2-7b-base/source/evo2_7b_base.pt"
EXPECTED_CKPT_SHA256 = "d8a0e775a5d849921b8725837c6a3cbc71fa15e712f4189a2ed52ef955aad29b"
EXPECTED_PARAMS = 6481059584


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


@contextlib.contextmanager
def reference_fft():
    import torch

    saved = {n: getattr(torch.fft, n) for n in ["fft", "ifft", "rfft", "irfft"]}

    def promote(fn):
        def wrapped(x, *args, **kwargs):
            with torch.autocast("cuda", enabled=False):
                return fn(x.to(torch.complex128 if x.is_complex() else torch.float64), *args, **kwargs)

        return wrapped

    for n, fn in saved.items():
        setattr(torch.fft, n, promote(fn))
    try:
        yield
    finally:
        for n, fn in saved.items():
            setattr(torch.fft, n, fn)


def load_evo2_7b(verify_sha: bool = False):
    """Load evo2_7b_base with FlashAttention 2.6.3 adapter and direct FP64 causal medium FIR."""
    sys.modules["transformer_engine"] = None
    for rel in ["vendor/evo2", "vendor/vortex", "scripts/baseline", "scripts/gtdb_7b"]:
        p = str(ROOT / rel)
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    from compat import install as install_fa_compat
    from causal import install as install_causal_reference

    fa_info = install_fa_compat()
    causal_info = install_causal_reference()

    from evo2 import Evo2
    from vortex.model.model import StripedHyena

    ckpt_path = ROOT / EXPECTED_CKPT_REL
    assert ckpt_path.exists(), f"Missing Evo2-7B checkpoint: {ckpt_path}"
    if verify_sha:
        got_sha = sha256_file(ckpt_path)
        assert got_sha == EXPECTED_CKPT_SHA256, (got_sha, EXPECTED_CKPT_SHA256)

    torch.set_num_threads(4)
    torch.manual_seed(6200)

    original = StripedHyena.custom_load_state_dict
    evidence = {}

    def checked(self, state_dict, strict=True):
        expected = self.state_dict()
        missing = set(expected) - set(state_dict)
        extra = set(state_dict) - set(expected)
        assert not missing, missing
        tied = False
        if "unembed.weight" in extra:
            assert self.config.tie_embeddings and torch.equal(
                state_dict["unembed.weight"], state_dict["embedding_layer.weight"]
            )
            extra.remove("unembed.weight")
            tied = True
        assert all(k.endswith("._extra_state") for k in extra), extra
        result = original(self, state_dict, strict=True)
        evidence.update(strict=True, tied_readout_equal=tied, keys=len(expected))
        return result

    StripedHyena.custom_load_state_dict = checked
    try:
        wrapper = Evo2("evo2_7b_base", local_path=str(ckpt_path), use_kernels=False)
    finally:
        StripedHyena.custom_load_state_dict = original

    model = wrapper.model.eval().requires_grad_(False)
    actual_params = sum(p.numel() for p in model.parameters())
    assert actual_params == EXPECTED_PARAMS, (actual_params, EXPECTED_PARAMS)
    assert wrapper.tokenizer.tokenize("ACGTN") == list(b"ACGTN")
    assert not model.config.use_fp8_input_projections

    meta = {
        "model": "evo2_7b_base",
        "parameters": actual_params,
        "checkpoint_sha256": EXPECTED_CKPT_SHA256,
        "fa_adapter": fa_info,
        "causal_reference": causal_info,
        "load_evidence": evidence,
        "dtype_counts": dict(collections.Counter(str(p.dtype) for p in model.parameters())),
        "gpu": torch.cuda.get_device_name(),
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    return wrapper, model, meta


def score_nll_single(model, seq: str, pad_len: int = 4096):
    """Exact single-sequence per-base NLL under BF16 weights + reference FFT64 + FP64 medium FIR + FP32 CE."""
    import torch
    import torch.nn.functional as F

    chars = list(seq.encode("ascii"))
    n = len(chars) - 1
    assert 0 < n < pad_len
    x = torch.ones((1, pad_len), device="cuda", dtype=torch.long)
    x[0, : len(chars)] = torch.tensor(chars, device="cuda")
    x[(x >= 97) & (x <= 122)] -= 32
    target = x[0, 1 : n + 1].clone()
    with torch.no_grad(), reference_fft():
        z = model(x, inference_params_dict=None)[0]
        assert torch.isfinite(z[0, :n]).all()
        nll = F.cross_entropy(z[0, :n].float(), target, reduction="none")
    return nll.double().cpu().numpy()


def score_nll_batch(model, seqs: list[str], pad_len: int):
    """Batched exact per-base NLL for sequences of length <= pad_len."""
    import torch
    import torch.nn.functional as F

    b = len(seqs)
    x = torch.ones((b, pad_len), device="cuda", dtype=torch.long)
    lengths = []
    for j, s in enumerate(seqs):
        chars = list(s.encode("ascii"))
        assert 1 < len(chars) <= pad_len
        x[j, : len(chars)] = torch.tensor(chars, device="cuda")
        lengths.append(len(chars) - 1)
    x[(x >= 97) & (x <= 122)] -= 32
    out = []
    with torch.no_grad(), reference_fft():
        z = model(x, inference_params_dict=None)[0]
        assert torch.isfinite(z[:, : max(lengths)]).all()
        for j, n in enumerate(lengths):
            target = x[j, 1 : n + 1]
            nll = F.cross_entropy(z[j, :n].float(), target, reduction="none")
            out.append(nll.double().cpu().numpy())
    return out
