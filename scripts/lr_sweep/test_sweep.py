import importlib.util,tempfile,unittest
from pathlib import Path
from common import learning_rate,canon,qualifies,group
class SweepTests(unittest.TestCase):
 def test_schedule(self):
  for total in [3051,61035]:
   warm=round(total*.01)
   for peak in [1e-4,3e-4,6e-4]:
    lr=[learning_rate(s,total,peak) for s in range(1,total+1)]
    self.assertAlmostEqual(lr[warm-1],peak);self.assertAlmostEqual(lr[-1],peak*.1)
    self.assertTrue(all(a<=b for a,b in zip(lr[:warm-1],lr[1:warm])))
    self.assertTrue(all(a>=b for a,b in zip(lr[warm-1:-1],lr[warm:])))
 def test_overlap_thresholds(self):
  self.assertTrue(qualifies(4096,116,128));self.assertFalse(qualifies(4096,114,128));self.assertFalse(qualifies(4096,127,127))
  self.assertTrue(qualifies(100,90,100));self.assertFalse(qualifies(100,70,80))
 def test_source_group_ignores_window_offset(self):
  a={'source_shard':'x','source_row':2,'source_offset':0};b=dict(a,source_offset=4096)
  self.assertEqual(group(a),group(b))
 def test_reverse_complement(self):
  self.assertEqual(canon('ARYKMBVDHN'),canon('NDHBVKMRYT'));self.assertEqual(canon('AACCGT'),canon('ACGGTT'));self.assertNotEqual(canon('AACCGT'),canon('AACCAT'))
 def test_nested_streams(self):
  import prepare
  with tempfile.TemporaryDirectory() as d:
   old=prepare.DATA;prepare.DATA=Path(d)
   try:
    selected={c:[{'id':f'{c}{i}','text':('ACGT' if c=='a' else 'TGCA')*50,'category':c,'source_shard':c,'source_row':i,'source_offset':0} for i in range(80)] for c in ['a','b']}
    prepare.emit(selected,{'a':8000,'b':8000})
    small=(Path(d)/'stream-5m.bin').read_bytes();large=(Path(d)/'stream-100m.bin').read_bytes()
    self.assertTrue(large.startswith(small));self.assertEqual(len(small),16080);self.assertEqual(len(large),32160)
   finally:prepare.DATA=old
if __name__=='__main__':unittest.main()
