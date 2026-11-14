import collections, contextlib, json, os, sys
from pathlib import Path
import torch
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import setup_model_and_optimizer
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, guard, run_evaluation, sha

assert os.environ.get('CUDA_VISIBLE_DEVICES') == '7' and torch.cuda.device_count() == 1
guard()
c = GlobalConfig.consume_global_config(); c.configure_distributed_args(); c.build_tokenizer(); c.iteration = 3051
initialize_megatron(global_config=c); torch.set_num_threads(4)
name = Path(c.save).name
path = ROOT / f'checkpoints/{name}/global_step3051/mp_rank_00_model_states.pt'
state = torch.load(path, map_location='cpu', weights_only=False)
with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
    engine, _, _ = setup_model_and_optimizer(global_config=c, use_cache=False, iteration=3051)
model = engine.module.eval().requires_grad_(False)
actual = model.state_dict()
assert actual.keys() == state['module'].keys()
for k, v in actual.items():
    if torch.is_tensor(v): assert torch.equal(v.cpu(), state['module'][k].to(v.dtype)), k
del state
assert list(c.tokenizer.tokenize('ACGTN')) == list(b'ACGTN')
def forward(x):
    z = model((x, torch.arange(4096, device='cuda')[None, :], None))
    return z if isinstance(z, torch.Tensor) else z[0]
metadata = {'strict_reload': True, 'all_state_keys_present_and_values_equal_in_native_runtime_dtypes': True, 'checkpoint_sha256': sha(path), 'parameters': sum(p.numel() for p in model.parameters()), 'dtype_counts': dict(collections.Counter(str(p.dtype) for p in model.parameters())), 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name()}
with open(os.devnull, 'w') as sink:
    def quiet(x):
        with contextlib.redirect_stdout(sink): return forward(x)
    run_evaluation(name, model, quiet, 'small', path, {'strict':True, **metadata})
torch.distributed.destroy_process_group()
