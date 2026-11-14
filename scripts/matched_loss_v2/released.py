import collections, os, sys
from pathlib import Path
sys.modules['transformer_engine'] = None
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, guard, run_evaluation, sha
sys.path.insert(0, str(ROOT / 'scripts/baseline'))
from compat import install
install()
from evo2 import Evo2
from vortex.model.model import StripedHyena

assert os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.device_count() == 1
guard(); torch.set_num_threads(4)
original_load = StripedHyena.custom_load_state_dict
evidence = {}
def checked_load(self, state_dict, strict=True):
    expected = self.state_dict(); missing = set(expected) - set(state_dict); extra = set(state_dict) - set(expected)
    assert not missing, missing
    tied = False
    if 'unembed.weight' in extra:
        assert self.config.tie_embeddings and torch.equal(state_dict['unembed.weight'], state_dict['embedding_layer.weight'])
        extra.remove('unembed.weight'); tied = True
    assert all(k.endswith('._extra_state') for k in extra), extra
    for k, v in expected.items():
        if torch.is_tensor(v): assert v.shape == state_dict[k].shape, k
    result = original_load(self, state_dict, strict=True)
    for k, v in self.state_dict().items():
        if torch.is_tensor(v): assert torch.equal(v.cpu(), state_dict[k].cpu().to(v.dtype)), k
    evidence.update(strict=True, keys=len(expected), redundant_tied_output_equal=tied, unused_fp8_metadata=sorted(extra), all_loaded_parameter_values_verified=True)
    return result
StripedHyena.custom_load_state_dict = checked_load
release = __import__('json').loads((ROOT / 'reports/evo7b-baseline/download-manifest.json').read_text())
wrapper = Evo2('evo2_7b_base', local_path=str(ROOT / release['checkpoint']), use_kernels=False)
model = wrapper.model.eval().requires_grad_(False)
assert wrapper.tokenizer.tokenize('ACGTN') == list(b'ACGTN')
assert not model.config.use_fp8_input_projections
def forward(x): return model(x, inference_params_dict=None)[0]
metadata = {'strict_reload': True, 'reload_evidence': evidence, 'checkpoint_sha256': sha(ROOT / release['checkpoint']), 'parameters': sum(p.numel() for p in model.parameters()), 'dtype_counts': dict(collections.Counter(str(p.dtype) for p in model.parameters())), 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name()}
run_evaluation('evo2_7b_base', model, forward, 'released', ROOT / release['checkpoint'], {'strict':True, **metadata})
