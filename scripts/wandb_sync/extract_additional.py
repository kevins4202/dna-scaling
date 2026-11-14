import pathlib,json,hashlib
ROOT=pathlib.Path('/home/ksong37/cis6200');out=ROOT/'reports/wandb-sync/additional-training.jsonl';runs=[]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def add(name,group,config,events,summary,path):
 a={'name':name,'group':group,'job_type':'historical-training','axis':'epoch','config':dict(config,historical_import=True,recorded_metrics_only=True),'events':events,'summary':summary,'evidence_sha256':{str(path.relative_to(ROOT)):sha(path)}}
 a['content_sha256']=hashlib.sha256(json.dumps(a,sort_keys=True,allow_nan=False).encode()).hexdigest();runs.append(a)
p=ROOT/'reports/cnn-v1-training/history.json';history=json.loads(p.read_text());events=[]
for h in history:
 e={'optimizer_step':h['epoch'],'epoch':h['epoch'],'train/binary_cross_entropy':h['loss'],'eval/calibration_macro_auroc':h['calibration']['macro_auc'],'eval/calibration_pooled_pair_auroc':h['calibration']['pooled_pair_auc'],'perf/elapsed_seconds':h['elapsed_seconds']}
 for tag,value in h['calibration']['per_tag_auc'].items():e['category/calibration/'+tag+'/auroc']=value
 events.append(e)
add('earlier-cnn-v1-training','adapted-cnn',{'stage':'earlierCNN-v1','metric_notes':'Earlier separately trained CNN, not a duplicate of the final adaptedCNN.'},events,{'epochs':len(events)},p)
for p in sorted((ROOT/'reports/cnn-pilot').glob('*-seed*.json')):
 a=json.loads(p.read_text());events=[{'optimizer_step':h['epoch'],'epoch':h['epoch'],'train/binary_cross_entropy':h['training_loss'],'eval/calibration_auroc':h['calibration_auc']} for h in a['history']]
 summary={k:a[k] for k in ['best_epoch','calibration_auc','test_auc','test_balanced_accuracy','threshold_logit']}
 add('pilot-'+p.stem,'cnn-pilot-controls',{'seed':a['seed'],'parameters':a['parameters'],'control_mode':p.stem.split('-seed')[0],'metric_notes':'Early pilot or null/shuffled control; do not interpret as the original benchmark reproduction.'},events,summary,p)
with out.open('w') as f:
 for a in runs:f.write(json.dumps(a)+'\n')
print('ADDITIONAL_TRAINING_HISTORIES',len(runs))
