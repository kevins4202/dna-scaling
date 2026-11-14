"""Summarize completed cells alongside the immutable original control."""
import json,pathlib
ROOT=pathlib.Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/gtdb-5m-lr-wd-v1'
protocol=json.loads((OUT/'run-protocol.json').read_text());control=json.loads((OUT/'control.json').read_text())
results=[dict(trial='control-1e-3-wd0.1',peak_lr=.001,weight_decay=.1,complete=True,final_validation_nll=control['complete']['final_validation_nll'],url=control['url'])]
failed=[]
for t in protocol['trials']:
 folder=OUT/t['trial']
 if (folder/'complete.json').exists():
  r=json.loads((folder/'complete.json').read_text());v=json.loads((folder/'verification.json').read_text())
  assert r['steps']==3051 and v['strict_reload'] and v['max_window_nll_difference']<1e-6
  results.append(dict(t,complete=True,final_validation_nll=r['final_validation_nll'],url=json.loads((folder/'wandb.json').read_text())['url']))
 else:
  assert (folder/'failed.json').exists(),t['trial']
  failed.append(dict(t,failure=json.loads((folder/'failed.json').read_text())))
summary={'complete':not failed,'all_cells_attempted':True,'results':results,'failures':failed,'best_completed_cell':min(results,key=lambda r:r['final_validation_nll'])['trial'],'test_set_scored':False}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if not failed:(OUT/'complete.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary),flush=True)
