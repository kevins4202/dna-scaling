"""Study-local width-muP adapter; no shared Savanna changes or environment installs."""
import copy,math
from collections import defaultdict
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'third_party/mup'))
import torch
import mup
from initialization import initialize_hyena_skip_coefficients
BASE_WIDTH=224

def shape_maps(template):
    """The template is native24-layer width352 trainable shapes (not buffers)."""
    def at_width(width):
        result={}
        for name,shape in template.items():
            parts=name.split('.');index=int(parts[1])
            if 14<=index<=25:continue
            if index==27:parts[1]='15'
            key='.'.join(parts)
            result[key]=[width if d==352 else 3*width if d==1056 else width//16 if d==22 else d for d in shape]
        return result
    return at_width(BASE_WIDTH),at_width(2*BASE_WIDTH)

def annotate(model,template,width):
    base,delta=shape_maps(template)
    expected={k:tuple(v) for k,v in base.items()}
    actual=dict(model.named_parameters())
    assert set(expected)==set(actual),(set(expected)-set(actual),set(actual)-set(expected))
    mup.set_base_shapes(model,base,delta=delta,rescale_params=False)
    report=[]
    for name,p in actual.items():
        inf=p.infshape; n=inf.ninf()
        assert n in [1,2],(name,n)
        wm=inf.width_mult();assert abs(wm-width/BASE_WIDTH)<1e-12,(name,wm,width)
        report.append({'name':name,'shape':list(p.shape),'base_shape':base[name],'infinite_axes':n,'width_multiplier':wm,'lr_multiplier':1/wm if n==2 else 1.,'wd_multiplier':wm if n==2 else 1.})
    return report

def groups_for_muadamw(groups,base_lr):
    """Match upstream MuAdamW defaults: matrix LR/m, WD*m; vector LR and WD unchanged."""
    out=[]
    for original in groups:
        split=defaultdict(list)
        for p in original['params']:
            assert hasattr(p,'infshape')
            n=p.infshape.ninf();assert n<=2
            width=p.infshape.width_mult() if n==2 else 1.
            split[width].append(p)
        for width,params in sorted(split.items()):
            group={k:v for k,v in original.items() if k!='params'}
            group.update(params=params,lr=base_lr/width,weight_decay=original.get('weight_decay',0.)*width,
                         width_mult=width,mup_lr_multiplier=1/width,mup_wd_multiplier=width)
            out.append(group)
    assert sum(len(g['params']) for g in out)==sum(len(g['params']) for g in groups)
    return out

def scheduled_base_lr(step,peak,total=3051,warmup=31):
    assert 0<=step<=total
    if step<=warmup:return peak*step/warmup
    return peak*(.1+.9*.5*(1+math.cos(math.pi*(step-warmup)/(total-warmup))))

def apply_lr(groups,base_lr):
    for group in groups:
        scale=group['mup_lr_multiplier'];assert scale>0
        group['lr']=base_lr*scale
    assert all(abs(g['lr']-base_lr*g['mup_lr_multiplier'])<1e-15 for g in groups)

def configure_forward(model):
    attention_count=0
    for module in model.modules():
        if getattr(module,'use_flash_attention_v2',False):
            assert module.hidden_size_per_attention_head==32
            module.norm_factor=32.
            assert hasattr(module.attn,'softmax_scale')
            module.attn.softmax_scale=1/32
            attention_count+=1
        if module.__class__.__name__ in ['Embedding','EmbeddingPipe'] and hasattr(module,'use_mup'):
            # Embedding.forward uses an inplace multiply on a custom-autograd view.
            # Its registered input multiplier is exactly1, so omit that no-op safely.
            assert module.mup_embedding_mult==1.
            module.use_mup=False
    assert attention_count==1,attention_count

def install(template,report_callback=None):
    """Patch native construction/optimizer only in this worker process."""
    import savanna.training as training
    native_get_model=training.get_model
    def get_model(global_config,use_cache=False):
        c=global_config;assert c.use_mup and c.num_layers==12 and c.hidden_size%32==0
        # Stock get_model toggles muP during construction and misses custom Hyena parameters.
        c.use_mup=False
        try:model=native_get_model(c,use_cache=use_cache)
        finally:c.use_mup=True
        # Native Hyena skip coefficients use torch.empty and otherwise retain allocator data.
        initialized=initialize_hyena_skip_coefficients(model)
        assert len(initialized)==8,(c.num_layers,initialized)
        manifest=annotate(model,template,c.hidden_size)
        wm=c.hidden_size/BASE_WIDTH
        with torch.no_grad():
            embedding=[p for name,p in model.named_parameters() if name.endswith('word_embeddings.weight')]
            assert len(embedding)==1
            # Tied input/readout: keep the base embedding variance as width changes.
            embedding[0].mul_(math.sqrt(wm))
        configure_forward(model)
        # Native tied-logits closure reads c.use_mup and divides output by infshape.width_mult().
        if report_callback:report_callback(manifest)
        return model
    def get_optimizer(model,global_config):
        c=global_config
        raw=training.get_params_for_weight_decay_optimization(model,c)
        for g in raw:
            g['params']=[p for p in g['params'] if p.requires_grad]
            for p in g['params']:
                if not hasattr(p,'model_parallel'):p.model_parallel=False
        raw=[g for g in raw if g['params']]
        for g in raw:g.setdefault('weight_decay',c.weight_decay)
        groups=groups_for_muadamw(raw,c.lr)
        from deepspeed.ops.adam import FusedAdam
        optimizer=FusedAdam(groups,lr=c.lr,betas=tuple(c.optimizer['params']['betas']),eps=c.optimizer['params']['eps'],weight_decay=c.weight_decay,adam_w_mode=True)
        return optimizer,groups
    training.get_model=get_model;training.get_optimizer=get_optimizer
    return training.setup_model_and_optimizer
