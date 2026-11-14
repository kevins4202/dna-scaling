"""Restore the preserved fixed buffer before entering the unchanged 100M trainer."""
import hashlib
import importlib.util
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
CORRECTION = ROOT / 'reports/gtdb-initialization-audit-v1/correction.json'
spec = importlib.util.spec_from_file_location('registered_100m_trainer', ROOT / 'scripts/gtdb_100m/run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
original_guard = runner.guard
original_setup = runner.setup_model_and_optimizer


def guard():
    protocol = original_guard()
    correction = json.loads(CORRECTION.read_text())
    assert runner.sha(runner.OUT / 'run-protocol.json') == correction['original_protocol_sha256']
    for name, expected in correction['files_sha256'].items():
        assert runner.sha(ROOT / name) == expected, name
    return protocol


def setup(*args, **kwargs):
    result = original_setup(*args, **kwargs)
    engine = result[0]
    correction = json.loads(CORRECTION.read_text())
    preserved = torch.load(ROOT / correction['reference_buffer_file'], map_location='cpu', weights_only=True)
    buffers = dict(engine.module.named_buffers())
    target = buffers[preserved['name']]
    source = preserved['tensor']
    assert target.dtype == source.dtype and target.shape == source.shape
    # This is a fixed buffer, never an optimizer parameter or an RNG state.
    assert preserved['name'] not in dict(engine.module.named_parameters())
    with torch.no_grad():
        target.copy_(source.to(target.device))
    actual = runner.helpers.parameter_digest(engine.module)
    assert actual == correction['reference_initial_parameter_buffer_sha256'], actual
    print('INITIALIZATION_RESTORED_EXACTLY', actual, flush=True)
    return result


runner.guard = guard
runner.setup_model_and_optimizer = setup
if __name__ == '__main__':
    runner.main()
