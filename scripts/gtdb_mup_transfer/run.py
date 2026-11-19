"""Width512 transfer pilot using the frozen native width224 pilot implementation."""
from pathlib import Path
import sys,types
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/gtdb_mup'))
source=(ROOT/'scripts/gtdb_mup/run.py').read_text()
changes={
 "smoke-recipe33-":"smoke-",
 "gtdb-5m-mup-v1":"gtdb-25m-mup-transfer-v1",
 "else:assert c.hidden_size==224 and c.seed==6200":"else:assert c.hidden_size==512 and c.seed==6200",
 "if c.hidden_size==224:assert actual_count==5223358,actual_count":"if c.hidden_size==512:assert actual_count==26094880,actual_count",
 " assert mode in ['capture','coord','smoke','smoke-verify','train','verify']":" assert mode in ['capture','smoke','smoke-verify','train','verify']",
 "'parameterization':'width-muP, study-local hybrid adaptation'":"'transfer_reference':read(OUT/'selection.json'),'parameterization':'width-muP, study-local hybrid adaptation'",
}
for before,after in changes.items():
 assert before in source,before
 source=source.replace(before,after)
runner=types.ModuleType('registered_mup_transfer');runner.__file__=str(Path(__file__).resolve());exec(compile(source,runner.__file__,'exec'),runner.__dict__)
if __name__=='__main__':runner.main()
