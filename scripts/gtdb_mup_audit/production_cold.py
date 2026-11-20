"""Run the fixed production coordinate code at constant peak LR, without diagnostic hooks."""
from pathlib import Path
import os,sys,types
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/gtdb_mup'))
assert os.environ['GTDB_MUP_MODE']=='coord'
source=(ROOT/'scripts/gtdb_mup/run.py').read_text().replace('gtdb-5m-mup-v1','gtdb-mup-initialization-audit-v1/production-cold33')
source=source.replace("ROOT/'configs/gtdb-mup-initialization-audit-v1/production-cold33'","ROOT/'configs/gtdb-5m-mup-v1'")
module=types.ModuleType('production_cold_coordinate');module.__file__=str(Path(__file__).resolve());exec(compile(source,module.__file__,'exec'),module.__dict__)
if __name__=='__main__':module.main()
