"""Audit proposed small-family geometry from native trainable shapes; no training/GPU use."""
from pathlib import Path
from collections import defaultdict
import json, math
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/gtdb-grid-design-v1'
def count(shapes,width,layers):
    assert width%32==0 and layers%12==0
    groups=defaultdict(int)
    for key,shape in shapes.items():
        scaled=[width if d==352 else 3*width if d==1056 else width//16 if d==22 else d for d in shape]
        groups['.'.join(key.split('.')[:2])]+=math.prod(scaled)
    return groups['sequential.0']+groups['sequential.27']+sum(groups[f'sequential.{i}'] for i in range(2,14))*(layers//12)
def main():
    shapes=json.loads((OUT/'native-25m-param-shapes.json').read_text())
    checks=[]
    for name in ['5m','10m','25m','50m','100m']:
        native=json.loads((ROOT/'reports'/f'{name}-parameters.json').read_text())
        actual=count(shapes,native['hidden_size'],24)
        assert actual==native['total_parameters'],(name,actual,native['total_parameters'])
        checks.append({'model':name,'native_count':actual,'embedding_parameters':512*native['hidden_size'],'embedding_fraction':512*native['hidden_size']/actual,'layers':24,'width':native['hidden_size']})
    candidates=[]
    for label,w in [('5M',224),('10M',320),('15M',384),('20M',448),('25M',512)]:
        candidates.append({'label':label,'layers':12,'width':w,'attention_heads':w//32,'attention_head_dimension':32,'hyena_groups':w,'medium_short_mlp_groups':w//16,'shape_derived_parameters':count(shapes,w,12),'embedding_parameters':512*w,'native_new_model_count_verified':False})
    result={'status':'geometry_audit_only_not_launched','reference':'native25M zero-step checkpoint param_shapes; fixed buffers excluded','method':'scale observed width-dependent dimensions and repeat complete12-layer operator motifs; verified against all5 existing native model counts','existing_family':checks,'proposed_family':candidates,'operator_motif':['hyena_se','hyena_mr','hyena','hyena','hyena_se','hyena_mr','hyena','hyena_se','hyena_mr','hyena','hyena','flash_v2'],'limitations':['New geometries must still pass native model construction/count and unchanged checkpoint/numerical preflight.','Parameter-count prediction does not establish speed, numerical behavior, or optimal architecture.']}
    (OUT/'architecture-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(candidates,indent=2))
if __name__=='__main__':main()
