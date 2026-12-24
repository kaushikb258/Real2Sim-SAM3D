"""Show all recorded outcomes against the entire blue tote interior."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/digit_screwdriver_reach_margin_200'
rows=[json.loads(l) for l in (out/'attempts.jsonl').read_text().splitlines()]
# Robot perspective: horizontal=-world Y, vertical=world X, relative to tote center.
cx,cy=.45,.1648
half_forward,half_lateral=.1651,.27305
fig,ax=plt.subplots(figsize=(12,8))
ax.add_patch(Rectangle((-half_lateral,-half_forward),2*half_lateral,2*half_forward,facecolor='#eff8ff',edgecolor='#175cd3',lw=2.5,label='Blue tote inner walls'))
ax.axvline(0,color='#667085',ls='--',lw=1.3,label='Left / right half divider')
ax.add_patch(Rectangle((.03,-half_forward+.03),half_lateral-.06,2*half_forward-.06,fill=False,edgecolor='#168aad',lw=1.5,ls=':',label='3 cm inset of permitted right half'))
for success,color,marker in [(True,'#079455','o'),(False,'#d92d20','x')]:
 p=np.array([r['spawn']['position'][:2] for r in rows if r['success']==success])
 ax.scatter(cy-p[:,1],p[:,0]-cx,c=color,marker=marker,s=45,alpha=.8,linewidths=1.6,zorder=5 if not success else 4,label=f"{'Success' if success else 'Failure'} ({len(p)})")
ax.text(-half_lateral/2,half_forward-.025,'ROBOT-LEFT HALF',ha='center',color='#475467',fontsize=11)
ax.text(half_lateral/2,half_forward-.025,'ROBOT-RIGHT HALF',ha='center',color='#175cd3',fontsize=11)
ax.set(xlim=(-half_lateral-.025,half_lateral+.025),ylim=(-half_forward-.025,half_forward+.025),xlabel='Lateral position relative to tote center (m) — robot-right →',ylabel='Forward position relative to tote center (m) — farther from robot →')
ax.set_aspect('equal');ax.grid(alpha=.15);ax.set_axisbelow(True)
ax.set_title('Entire blue tote interior — robot perspective\n200 screened screwdriver episodes: 196 successes, 4 failures',weight='bold',pad=18)
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,fontsize=10,frameon=False)
fig.text(.5,.035,'Dots show initial object origins. The entire screwdriver must fit inside the dotted inset.\nEmpty areas are untested or filtered out, not demonstrated failures. Later sampling favored feasible neighborhoods.',ha='center',fontsize=10)
fig.subplots_adjust(bottom=.28,top=.87,left=.11,right=.97)
for ext in ['png','pdf']:fig.savefig(out/f'full_blue_tote_xy.{ext}',dpi=180)
print(out/'full_blue_tote_xy.png')
