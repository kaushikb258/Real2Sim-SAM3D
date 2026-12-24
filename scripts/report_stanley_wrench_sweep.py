from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_stanley_wrench_sweep_9600'
s=json.loads((OUT/'complete.json').read_text());assert s['completed']==9600
fig,ax=plt.subplots(figsize=(8,5));axes=[ax]
for ax,h in zip(axes,['wrench_handle']):
 cs=[c for c in s['candidates'].values() if c['handle']==h];x=[round(c['fraction']*100) for c in cs];y=[100*(c['success_rate_clearance_valid'] or 0) for c in cs];ax.bar(x,y,width=12,color='#159447')
 for xx,yy,c in zip(x,y,cs):ax.text(xx,yy+2,f"{c['successes']}/{c['initial_clearance_valid']}",ha='center')
 ax.set(title=h,xlabel='Grasp point (% adjustment nut → free tip)',xticks=x,ylim=(0,115));ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('Full placement success / clearance-valid poses (%)');fig.suptitle('Stanley wrench, provisional 170 g, 40 N; 2,400 paired starts per grasp point');fig.tight_layout();fig.savefig(OUT/'handle_comparison.png',dpi=180);fig.savefig(OUT/'handle_comparison.pdf');plt.close(fig)
s['plot']=str(OUT/'handle_comparison.png');(OUT/'READY.json').write_text(json.dumps(s,indent=2))
