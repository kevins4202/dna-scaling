"""A/B coordinate harness diagnosis; never starts or alters scientific pilot runs."""
from pathlib import Path
import os,sys,types
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/gtdb_mup'))
variant=os.environ['MUP_DIAG_VARIANT'];assert variant in ['cold3','recipe33']
source=(ROOT/'scripts/gtdb_mup/run.py').read_text()
old="OUT=ROOT/'reports/gtdb-5m-mup-v1';LOG=ROOT/'logs/gtdb-5m-mup-v1';CKPT=ROOT/'checkpoints/gtdb-5m-mup-v1'"
new=f"OUT=ROOT/'reports/gtdb-mup-coordinate-diagnosis-v1/{variant}';LOG=ROOT/'logs/gtdb-mup-coordinate-diagnosis-v1/{variant}';CKPT=ROOT/'checkpoints/gtdb-mup-coordinate-diagnosis-v1/{variant}'"
assert old in source;source=source.replace(old,new)
source=source.replace(" assert mode in ['capture','coord','smoke','smoke-verify','train','verify']"," assert mode=='coord'")
if variant=='recipe33':
 before="end=3 if mode=='coord' else";assert before in source;source=source.replace(before,"end=33 if mode=='coord' else")
 before="base_lr=peak if mode=='coord' else adapter.scheduled_base_lr(step,peak)";assert before in source;source=source.replace(before,"base_lr=adapter.scheduled_base_lr(step,peak)")
source=source.replace("group='gtdb-5m-mup-v1'","group='gtdb-mup-coordinate-diagnosis-v1'")
source=source.replace("name='gtdb-mup-'+tag",f"name='mup-diagnosis-{variant}-'+tag")
source=source.replace("'training_config':yaml.safe_load",f"'diagnostic_variant':'{variant}','training_config':yaml.safe_load")
needle="actual_count=sum(p.numel() for p in engine.module.parameters())"
assert needle in source
source=source.replace(needle,needle+"\n write(trial/'initial-fingerprint.json',{'parameter_buffer_sha256':ref.helpers.parameter_digest(engine.module),'fp32_masters_sha256':ref.master_digest(engine),'protocol_sha256':ph})")
module=types.ModuleType('coordinate_diagnosis');module.__file__=str(Path(__file__).resolve());exec(compile(source,module.__file__,'exec'),module.__dict__)
if __name__=='__main__':module.main()
