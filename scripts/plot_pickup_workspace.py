"""Observed success scatter and separate yaw-conditioned planning map."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_pickup_green_zones'
# World-aligned tote inner bounds; robot faces +X and left is +Y.
CX,CY=.45,.1648;HX,HY=.1651,.27305
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
def backdrop(ax):
 ax.add_patch(Rectangle((CX-HX,CY-HY),2*HX,2*HY,fill=False,lw=2,color='#344054',label='Blue tote inner walls'))
 ax.axhline(CY,color='#667085',ls='--',lw=1)
 ax.add_patch(Rectangle((CX-HX+.03,CY-HY+.03),2*HX-.06,HY-.06,fill=False,lw=1.5,ls=':',color='#1675bf',label='New 3 cm inset region'))
 ax.set(xlim=(.27,.63),ylim=(-.125,.19),xlabel='Initial object X (m) — farther from robot →',ylabel='Initial object Y (m) — robot-left →');ax.set_aspect('equal');ax.grid(alpha=.15)
if (OUT/'complete.json').exists():
 rows=[json.loads(l) for l in (OUT/'map.jsonl').read_text().splitlines()];fig,axes=plt.subplots(3,4,figsize=(14,10),sharex=True,sharey=True)
 for ax,angle in zip(axes.flat,range(15,360,30)):
  rr=[r for r in rows if r['yaw_deg']==angle];backdrop(ax)
  for reason,color,marker,label in [('outside','#b6bcc4','x','Outside clearance'),('reject','#e7796f','s','Planning rejection'),('green','#079455','o','Planning pass')]:
   select=[r for r in rr if ('green' if r['green'] else 'outside' if r['reason']=='boundary_clearance' else 'reject')==reason]
   if select:ax.scatter([r['x'] for r in select],[r['y'] for r in select],c=color,marker=marker,s=32,label=label)
  ax.set_title(f'Yaw {angle}°: {sum(r["green"] for r in rr)} candidate green points',fontsize=10);ax.set_xlabel('');ax.set_ylabel('')
 fig.suptitle('Candidate pickup zones by screwdriver yaw\nPlanning screen only — not measured success rates',weight='bold');fig.supxlabel('Object X (m) — farther from robot →');fig.supylabel('Object Y (m) — robot-left →');fig.tight_layout(rect=[.02,.02,1,.93]);fig.savefig(OUT/'candidate_green_zones.png',dpi=180);plt.close(fig)
print(OUT/'candidate_green_zones.png')
