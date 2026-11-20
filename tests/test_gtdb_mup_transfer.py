"""CPU tests of dependency gating and LR selection; no GPU or live run changes."""
from pathlib import Path
import sys,json,tempfile,unittest,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts/gtdb_mup_transfer'))
from policy import parent_selection,sha
class Tests(unittest.TestCase):
 def write(self,p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d))
 def test_blocks_before_parent_preflight(self):
  with tempfile.TemporaryDirectory() as t:
   result,state=parent_selection(Path(t));self.assertIsNone(result);self.assertEqual(state,'WAITING_FOR_5M_PREFLIGHT')
 def test_requires_both_verified_and_selects_final_loss(self):
  with tempfile.TemporaryDirectory() as t:
   r=Path(t);o=r/'reports/gtdb-5m-mup-v1';self.write(o/'protocol.json',{'registered':True});ph=sha(o/'protocol.json');self.write(o/'preflight.json',{'passed':True,'protocol_sha256':ph,'learning_rate_mode':'constant_peak_no_warmup'})
   self.assertEqual(parent_selection(r)[1],'WAITING_FOR_BOTH_5M_RESULTS')
   for name,loss in [('5m-lr1e-3',1.26),('5m-lr3e-3',1.25)]:
    p=o/name;self.write(p/'verification.json',{'strict_reload':True,'native_optimizer_layout':True,'max_window_nll_difference':0.,'protocol_sha256':ph});self.write(p/'complete.json',{'complete':True,'steps':3051,'processed_tokens':99975168,'protocol_sha256':ph,'verification_sha256':sha(p/'verification.json'),'final_validation_nll':loss});self.write(p/'eval-step3051-validation.json',{'protocol_sha256':ph,'step':3051,'evaluation':{'genome_macro_nll':loss,'genomes':512}})
   selected,state=parent_selection(r);self.assertEqual(state,'READY');self.assertEqual(selected['transferred_base_lr'],.003);self.assertFalse(selected['full_grid_launch_allowed']);self.assertTrue(selected['full_grid_requires_explicit_user_confirmation'])
   self.write(o/'5m-lr3e-3/verification.json',{'tampered':True})
   with self.assertRaises((AssertionError,KeyError)):parent_selection(r)
 def test_warmup_only_preflight_cannot_release_transfer(self):
  with tempfile.TemporaryDirectory() as t:
   r=Path(t);o=r/'reports/gtdb-5m-mup-v1';self.write(o/'protocol.json',{'registered':True});ph=sha(o/'protocol.json')
   self.write(o/'preflight.json',{'passed':True,'protocol_sha256':ph,'learning_rate_mode':'warmup'})
   with self.assertRaisesRegex(AssertionError,'Warmup-only'):parent_selection(r)
 def test_initialization_hold_blocks_transfer(self):
  with tempfile.TemporaryDirectory() as t:
   r=Path(t);self.write(r/'reports/gtdb-mup-initialization-audit-v1/HOLD.json',{'transfer_launch_allowed':False})
   result,state=parent_selection(r)
   self.assertIsNone(result);self.assertEqual(state,'BLOCKED_BY_MUP_INITIALIZATION_AUDIT')
 def test_wrapper_geometry_and_base_width(self):
  import ast
  source=(ROOT/'scripts/gtdb_mup/run.py').read_text().replace('gtdb-5m-mup-v1','gtdb-25m-mup-transfer-v1').replace('c.hidden_size==224','c.hidden_size==512').replace('actual_count==5223358','actual_count==26094880')
  ast.parse(source);self.assertIn("'base_width':224",source);self.assertIn('actual_count==26094880',source)
if __name__=='__main__':unittest.main()
