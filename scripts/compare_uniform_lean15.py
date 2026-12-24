"""Paired comparison; no smoothed or inferred green-zone boundary."""
from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/digit_uniform_xy_1000';OUT=ROOT/'outputs/digit_uniform_xy_1000_lean15_right_home'
def read(p):return sorted([json.loads(s) for s in (p/'attempts.jsonl').read_text().splitlines()],key=lambda r:r['attempt'])
a,b=read(BASE),read(OUT);assert len(a)==len(b)==1000
for x,y in zip(a,b):assert x['spawn']==y['spawn']
def metrics(rows):
 good=[r for r in rows if r['pickup_verified']]
 return dict(starts=len(rows),clearance_rejections=sum(r['planning']['reason'] in ['initial_boundary_clearance','settled_boundary_clearance'] for r in rows),physical_episodes=sum(r['motion_started'] for r in rows),verified_pickups=len(good),full_pick_place_successes=sum(r['success'] for r in rows),occupied_5mm_pickup_cells=len({(int((r['spawn']['plot_x']-.02)/.005),int((r['spawn']['plot_y']+.15)/.005)) for r in good}),pickup_coordinate_bounds={key:[min(r['spawn'][key] for r in good),max(r['spawn'][key] for r in good)] for key in ['plot_x','plot_y']} if good else None)
paired=collections.Counter(('both_pickup' if x['pickup_verified'] else 'gained_pickup') if y['pickup_verified'] else ('lost_pickup' if x['pickup_verified'] else 'neither_pickup') for x,y in zip(a,b))
summary={'baseline':metrics(a),'lean15_right_home':metrics(b),'paired_outcomes':dict(paired),'interpretation':'Identical 1000 XY/yaw starts and planner seeds, freshly simulated. Lean and home changed together. Occupied cells and extrema describe observed pickups only, not a continuous guaranteed feasible region.'}
fig,axes=plt.subplots(1,2,figsize=(16,7))
for ax,rows,title in zip(axes,[a,b],['Upright + previous chest home','15° forward lean + right-shifted chest home']):
 ax.add_patch(Rectangle((-.27305,-.1651),.5461,.3302,fill=False,ec='#175cd3',lw=2));ax.axvline(0,color='#667085',ls='--');ax.add_patch(Rectangle((.02,-.15),.23,.25,fill=False,ec='#667085',ls=':'))
 groups=[('Clearance rejection','#b7bec8','.',lambda r:r['planning']['reason'] in ['initial_boundary_clearance','settled_boundary_clearance']),('Planning rejection','#d92d20','x',lambda r:not r['motion_started'] and r['planning']['reason'] not in ['initial_boundary_clearance','settled_boundary_clearance']),('Physical pickup failed','#f59e0b','X',lambda r:r['motion_started'] and not r['pickup_verified']),('Verified pickup','#079455','o',lambda r:r['pickup_verified'])]
 for label,color,marker,test in groups:
  rr=[r for r in rows if test(r)]
  if rr:ax.scatter([r['spawn']['plot_x'] for r in rr],[r['spawn']['plot_y'] for r in rr],s=12 if marker=='.' else 25,c=color,marker=marker,alpha=.75,label=f'{label}: {len(rr)}')
 ax.set(xlim=(-.29,.29),ylim=(-.18,.18),xlabel='Robot-right from blue-tote center (m)',ylabel='Forward from blue-tote center (m)',title=title);ax.set_aspect('equal');ax.grid(alpha=.12);ax.legend(loc='lower left',fontsize=8);ax.text(-.14,.10,'Left half\nnot sampled',ha='center',color='#667085')
fig.suptitle('Matched 1,000-start comparison: observed pickup region',weight='bold',fontsize=16);fig.text(.5,.03,'Same initial XY/yaw and planner seeds. Green requires a physical black-handle grasp and suspended hold.\nEmpty areas are untested; individual points test one orientation. Both lean and home pose changed.',ha='center');fig.tight_layout(rect=[0,.1,1,.95]);fig.savefig(OUT/'upright_vs_lean15_pickup_scatter.png',dpi=180);fig.savefig(OUT/'upright_vs_lean15_pickup_scatter.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(9,8))
for label,color,marker,condition in [('Neither achieves pickup','#c7cbd0','.',lambda x,y:not x['pickup_verified'] and not y['pickup_verified']),('Pickup in both','#176747','o',lambda x,y:x['pickup_verified'] and y['pickup_verified']),('New pickup with lean + home','#12b76a','o',lambda x,y:not x['pickup_verified'] and y['pickup_verified']),('Lost pickup with lean + home','#d92d20','x',lambda x,y:x['pickup_verified'] and not y['pickup_verified'])]:
 rr=[y for x,y in zip(a,b) if condition(x,y)]
 if rr:ax.scatter([r['spawn']['plot_x'] for r in rr],[r['spawn']['plot_y'] for r in rr],c=color,marker=marker,s=15 if marker=='.' else 40,label=f'{label}: {len(rr)}')
ax.set(xlim=(.015,.255),ylim=(-.155,.105),xlabel='Robot-right from blue-tote center (m)',ylabel='Forward from blue-tote center (m)',title='Which identical starts gained or lost a physical pickup?');ax.set_aspect('equal');ax.grid(alpha=.15);ax.legend(fontsize=9);fig.tight_layout();fig.savefig(OUT/'paired_pickup_changes.png',dpi=180);plt.close(fig)
(OUT/'paired_comparison.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
