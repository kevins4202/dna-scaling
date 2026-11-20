"""CPU tests for shape roles and LR/decay behavior, including checkpoint restoration."""
import sys,json,unittest,copy,io
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/gtdb_mup'))
import adapter
import torch,mup
class ShapeModel(torch.nn.Module):
 def __init__(self,shapes):
  super().__init__();self.names=list(shapes);self.weights=torch.nn.ParameterList([torch.nn.Parameter(torch.empty(v,device='meta')) for v in shapes.values()])
 def named_parameters(self,*args,**kwargs):return iter(zip(self.names,self.weights))
class Tiny(torch.nn.Module):
 def __init__(self,w):
  super().__init__();self.hidden=torch.nn.Linear(w,w);self.embedding=torch.nn.Embedding(7,w)
class Tests(unittest.TestCase):
 def test_all_native_parameter_roles(self):
  template=json.loads((ROOT/'reports/gtdb-5m-mup-v1/native-template-shapes.json').read_text())
  base,delta=adapter.shape_maps(template)
  for width in [224,384,512]:
   shapes={k:[int(d*width/224) if d in [224,672,14] else d for d in v] for k,v in base.items()}
   model=ShapeModel(shapes);manifest=adapter.annotate(model,template,width)
   assert len(manifest)==len(shapes)
   if width==224:self.assertEqual(sum(p.numel() for p in model.parameters()),5223358)
   byname={r['name']:r for r in manifest}
   self.assertEqual(byname['sequential.0.word_embeddings.weight']['infinite_axes'],1)
   self.assertEqual(byname['sequential.2.mixer.dense_projection.weight']['infinite_axes'],2)
   self.assertEqual(byname['sequential.3.mixer.mixer.filter.h']['infinite_axes'],1)
   self.assertEqual(byname['sequential.4.mixer.mixer.filter.R']['infinite_axes'],1)
   self.assertEqual(byname['sequential.2.mixer.hyena_proj_conv.short_conv_weight']['infinite_axes'],1)
 def test_actual_attention_scale_configuration(self):
  model=torch.nn.Module();hyena=torch.nn.Module();hyena.use_flash_attention_v2=False;hyena.norm_factor=32**.5
  attn=torch.nn.Module();attn.use_flash_attention_v2=True;attn.hidden_size_per_attention_head=32;attn.attn=torch.nn.Module();attn.attn.softmax_scale=None
  model.add_module('hyena',hyena);model.add_module('attention',attn)
  adapter.configure_forward(model)
  self.assertEqual(attn.attn.softmax_scale,1/32)
  self.assertEqual(hyena.norm_factor,32**.5)
 def test_embedding_custom_autograd_view_is_not_modified_inplace(self):
  class IdentityView(torch.autograd.Function):
   @staticmethod
   def forward(ctx,x):return x.view_as(x)
   @staticmethod
   def backward(ctx,g):return g
  class Embedding(torch.nn.Module):
   def __init__(self):super().__init__();self.use_mup=True;self.mup_embedding_mult=1.
   def forward(self,x):
    y=IdentityView.apply(x)
    if self.use_mup:y.mul_(self.mup_embedding_mult)
    return y
  model=torch.nn.Module();emb=Embedding();model.add_module('embed',emb)
  attn=torch.nn.Module();attn.use_flash_attention_v2=True;attn.hidden_size_per_attention_head=32;attn.attn=torch.nn.Module();attn.attn.softmax_scale=None;model.add_module('attn',attn)
  adapter.configure_forward(model)
  x=torch.ones(4,requires_grad=True);emb(x).sum().backward()
  self.assertTrue(torch.equal(x.grad,torch.ones_like(x)))
  self.assertFalse(emb.use_mup)
 def test_matches_official_muadamw(self):
  base=Tiny(8);target=Tiny(16);mup.set_base_shapes(target,base,delta=Tiny(16),rescale_params=False)
  raw=[{'params':[p for n,p in target.named_parameters() if not n.endswith('bias')],'weight_decay':.1},{'params':[target.hidden.bias],'weight_decay':0.}]
  ours=torch.optim.AdamW(adapter.groups_for_muadamw(raw,.003),lr=.003)
  theirs=mup.MuAdamW(raw,lr=.003)
  flatten=lambda o:{id(p):(g['lr'],g['weight_decay']) for g in o.param_groups for p in g['params']}
  self.assertEqual(flatten(ours),flatten(theirs))
 def test_schedule_and_restore_keep_ratios(self):
  base=Tiny(8);target=Tiny(16);mup.set_base_shapes(target,base,delta=Tiny(16),rescale_params=False)
  opt=torch.optim.AdamW(adapter.groups_for_muadamw([{'params':list(target.parameters()),'weight_decay':.1}],.003),lr=.003)
  for step in [0,1,31,1500,3051]:
   lr=adapter.scheduled_base_lr(step,.003);adapter.apply_lr(opt.param_groups,lr)
   by={id(p):g['lr'] for g in opt.param_groups for p in g['params']}
   self.assertAlmostEqual(by[id(target.hidden.weight)],lr/2)
   self.assertAlmostEqual(by[id(target.embedding.weight)],lr)
  self.assertAlmostEqual(adapter.scheduled_base_lr(31,.003),.003)
  self.assertAlmostEqual(adapter.scheduled_base_lr(3051,.003),.0003)
  for p in target.parameters():p.grad=torch.ones_like(p)
  opt.step();buffer=io.BytesIO();torch.save(opt.state_dict(),buffer);buffer.seek(0);opt.load_state_dict(torch.load(buffer,weights_only=False))
  adapter.apply_lr(opt.param_groups,.001)
  self.assertEqual(sorted({g['lr'] for g in opt.param_groups}),[.0005,.001])
 def test_coordinate_harness_does_not_hide_initialization_with_warmup(self):
  import ast
  source=(Path(__file__).resolve().parents[1]/'scripts/gtdb_mup/run.py').read_text()
  tree=ast.parse(source)
  assignments={n.targets[0].id:n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['end','base_lr']}
  self.assertIsInstance(assignments['base_lr'],ast.IfExp)
  self.assertEqual(assignments['base_lr'].body.id,'peak')
  self.assertEqual(assignments['base_lr'].orelse.func.attr,'scheduled_base_lr')
  self.assertEqual(assignments['end'].body.value,33)
  self.assertAlmostEqual(adapter.scheduled_base_lr(1,.003),.003/31)
  self.assertAlmostEqual(max(adapter.scheduled_base_lr(s,.003) for s in range(1,34)),.003)
if __name__=='__main__':unittest.main()
