"""Plot verified completed GTDB 5M trials from saved evaluation receipts."""
from pathlib import Path
import csv, hashlib, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/gtdb-completed-results'
TRIALS=[('gtdb-5m-lr-v1','5m-lr1e-4',1e-4,.1),('gtdb-5m-lr-v1','5m-lr3e-4',3e-4,.1),('gtdb-5m-lr-v1','5m-lr1e-3',1e-3,.1),('gtdb-5m-lr-wd-v1','5m-lr1e-3-wd1e-2',1e-3,.01),('gtdb-5m-lr-wd-v1','5m-lr3e-3-wd1e-1',3e-3,.1),('gtdb-5m-lr-wd-v1','5m-lr3e-3-wd1e-2',3e-3,.01)]
read=lambda p:json.loads(p.read_text())
rows=[];curves=[];sources={}
for study,name,lr,wd in TRIALS:
 p=ROOT/'reports'/study/name;c=read(p/'complete.json');v=read(p/'verification.json')
 assert c['complete'] and c['steps']==3051 and c['processed_tokens']==99975168
 assert v['strict_reload'] and v['max_window_nll_difference']<v['limit']
 assert hashlib.sha256((p/'verification.json').read_bytes()).hexdigest()==c['verification_sha256']
 final=read(p/'eval-step3051-validation.json')
 assert abs(final['evaluation']['genome_macro_nll']-c['final_validation_nll'])<1e-12
 rows.append(dict(trial=name,peak_lr=lr,weight_decay=wd,tokens=c['processed_tokens'],final_validation_nll=c['final_validation_nll']))
 for q in p.glob('eval-step*-validation.json'):
  d=read(q)
  if d['step']==0:continue
  curves.append(dict(trial=name,peak_lr=lr,weight_decay=wd,tokens=d['processed_tokens'],validation_nll=d['evaluation']['genome_macro_nll']))
 for q in [p/'complete.json',p/'verification.json',*p.glob('eval-step*-validation.json')]:sources[str(q.relative_to(ROOT))]=hashlib.sha256(q.read_bytes()).hexdigest()
OUT.mkdir(exist_ok=True)
for filename,data in [('endpoints.csv',rows),('learning-curves.csv',curves)]:
 with (OUT/filename).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
fig,axes=plt.subplots(1,2,figsize=(13,5.5),gridspec_kw={'width_ratios':[1,1.15]})
colors={1e-4:'#687787',3e-4:'#279290',1e-3:'#3e6db5',3e-3:'#cc643a'}
labels={1e-4:'1e-4',3e-4:'3e-4',1e-3:'1e-3',3e-3:'3e-3'}
ax=axes[0]
for wd,style,marker in [(.1,'-','o'),(.01,'--','s')]:
 rr=sorted([x for x in rows if x['weight_decay']==wd],key=lambda x:x['peak_lr'])
 ax.plot([x['peak_lr'] for x in rr],[x['final_validation_nll'] for x in rr],style,marker=marker,color='#285c94' if wd==.1 else '#bd6f26',lw=2,ms=7,label=f'Weight decay {wd}')
 for x in rr:
  offset=(0,10) if wd==.1 else (0,-20)
  ax.annotate(f"{x['final_validation_nll']:.6f}",(x['peak_lr'],x['final_validation_nll']),xytext=offset,textcoords='offset points',ha='center',fontsize=9,color='#285c94' if wd==.1 else '#a85c15')
ax.set_xscale('log');ax.set_xticks(list(labels),list(labels.values()));ax.minorticks_off();ax.set_xlim(7e-5,4.8e-3);ax.set_ylim(1.2523,1.269)
ax.set_xlabel('Peak learning rate');ax.set_ylabel('Full-validation loss (nats / target base)');ax.set_title('Final loss at 100M training tokens',pad=14);ax.legend(frameon=False,loc='upper right');ax.grid(axis='y',alpha=.2)
ax=axes[1]
for _,name,lr,wd in TRIALS:
 cc=sorted([x for x in curves if x['trial']==name],key=lambda x:x['tokens'])
 ax.plot([x['tokens']/1e6 for x in cc],[x['validation_nll'] for x in cc],'-' if wd==.1 else '--',marker='o' if wd==.1 else 's',color=colors[lr],lw=1.8,ms=5,label=f'LR {labels[lr]}, WD {wd}')
ax.set_xlabel('Training tokens (millions)');ax.set_ylabel('Full-validation loss (nats / target base)');ax.set_title('Learning curves of completed runs',pad=14);ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=9);ax.ticklabel_format(axis='y',style='plain',useOffset=False)
fig.suptitle('Completed GTDB 5M experiments',fontsize=18,fontweight='bold',y=.99)
fig.text(.5,.012,'Lower is better. Same held-out validation panel, seed 6200 and 99,975,168 training targets.\nSix verified runs; no seed error bars. Unfinished 100M and LR 1e-2 runs excluded. Curves connect saved full-panel evaluations.',ha='center',fontsize=9,color='#555555')
fig.tight_layout(rect=[0,.09,1,.94]);fig.savefig(OUT/'completed-results.png',dpi=190);fig.savefig(OUT/'completed-results.pdf');plt.close(fig)
(OUT/'sources.json').write_text(json.dumps({'scope':'six verified completed 5M GTDB trials; live SSH check found no completed 100M or LR1e-2 receipts','files_sha256':sources},indent=2)+'\n')
print(json.dumps(rows,indent=2));print(OUT/'completed-results.png')
