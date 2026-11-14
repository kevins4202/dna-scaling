import json
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from savanna.arguments import GlobalConfig
from savanna.initialize import initialize_megatron
from savanna.training import get_model
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import ROOT, OUT, sha, write

c = GlobalConfig.consume_global_config()
c.configure_distributed_args()
c.build_tokenizer()
initialize_megatron(global_config=c)
torch.set_num_threads(4)
model = get_model(global_config=c, use_cache=False)
state = torch.load(ROOT / 'checkpoints/5m/global_step3051/mp_rank_00_model_states.pt', map_location='cpu', weights_only=False)
model.load_state_dict(state['module'], strict=True)
model = model.cuda().to(torch.bfloat16).eval()
rows = json.loads((OUT / 'validation-panel.json').read_text())
results = []
with torch.no_grad():
    for row in [x for x in rows if len(x['text']) == 4096][:4]:
        tokens = torch.tensor([list(row['text'].upper().encode())], device='cuda')
        positions = torch.arange(4096, device='cuda')[None, :]
        def forward(x):
            z = model((x, positions, None))
            return z.float() if isinstance(z, torch.Tensor) else z[0].float()
        a = forward(tokens)
        repeat = forward(tokens)
        changed = tokens.clone(); changed[:, 2048:] = tokens[:, 2048:].flip(-1)
        b = forward(changed)
        p, q = a[:, :2048].softmax(-1), b[:, :2048].softmax(-1)
        targets = tokens[:, 1:2048]
        nlla = F.cross_entropy(a[:, :2047].reshape(-1,a.shape[-1]),targets.reshape(-1),reduction='none')
        nllb = F.cross_entropy(b[:, :2047].reshape(-1,b.shape[-1]),targets.reshape(-1),reduction='none')
        results.append({'id':row['id'], 'repeat_logit_max_abs':float((a-repeat).abs().max()),
            'changed_future_prefix_logit_max_abs':float((a[:,:2048]-b[:,:2048]).abs().max()),
            'changed_future_prefix_probability_l1_mean':float((p-q).abs().sum(-1).mean()),
            'changed_future_prefix_probability_l1_max':float((p-q).abs().sum(-1).max()),
            'changed_future_mean_nll_difference':float(nllb.mean()-nlla.mean()),
            'changed_future_position_nll_abs_mean':float((nllb-nlla).abs().mean())})
write(OUT / 'causality-supplement.json', {'model':'5m','checks':results,'checkpoint_sha256':sha(ROOT / 'checkpoints/5m/global_step3051/mp_rank_00_model_states.pt'), 'script_sha256':sha(Path(__file__)), 'purpose':'Quantify BF16 future-suffix perturbation sensitivity observed in main read-only audit; not an equivalence pass criterion or training change.'})
print('CAUSALITY_SUPPLEMENT', results, flush=True)
torch.distributed.destroy_process_group()
