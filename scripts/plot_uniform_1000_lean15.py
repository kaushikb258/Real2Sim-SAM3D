from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.colors import ListedColormap,BoundaryNorm
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_uniform_xy_1000_lean15_right_home';rows=[json.loads(l) for l in (OUT/'attempts.jsonl').read_text().splitlines()];assert len(rows)==1000
kinds=[('Clearance rejection','#b7bec8','.',lambda r:r['planning']['reason'] in ['initial_boundary_clearance','settled_boundary_clearance']),('Planning rejection','#d92d20','x',lambda r:not r['motion_started'] and r['planning']['reason'] not in ['initial_boundary_clearance','settled_boundary_clearance']),('Executed: pickup failed','#f59e0b','X',lambda r:r['motion_started'] and not r['pickup_verified']),('Verified pickup','#079455','o',lambda r:r['pickup_verified'])]
fig,axes=plt.subplots(1,2,figsize=(15,8))
for ax in axes:
 ax.add_patch(Rectangle((-.27305,-.1651),.5461,.3302,fill=False,edgecolor='#175cd3',lw=2));ax.axvline(0,color='#667085',ls='--',lw=1);ax.add_patch(Rectangle((.02,-.15),.23,.25,fill=False,edgecolor='#344054',ls=':',lw=1.5));ax.set_aspect('equal');ax.set(xlabel='Robot-right from tote center (m) →',ylabel='Forward from tote center (m) →');ax.grid(alpha=.12)
 for label,col,marker,test in kinds:
  rr=[r for r in rows if test(r)]
  if rr:ax.scatter([r['spawn']['plot_x'] for r in rr],[r['spawn']['plot_y'] for r in rr],c=col,marker=marker,s=14 if marker=='.' else 30,alpha=.65 if marker=='.' else .9,label=f'{label} ({len(rr)})',zorder=5 if marker=='o' else 4)
axes[0].set(xlim=(-.29,.29),ylim=(-.18,.18),title='Entire blue tote');axes[0].text(-.14,0,'Left half\nnot sampled',ha='center',color='#667085');axes[1].set(xlim=(.015,.255),ylim=(-.155,.105),title='Requested uniform sampling rectangle')
handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.09),ncol=2,fontsize=10,frameon=False);fig.suptitle('15° lean + right-side home — 1,000 paired uniform starts',fontsize=17,weight='bold');fig.text(.5,.025,'Every sampled start is retained. Green requires a central black-handle grasp and suspended hold in physics.\nOne sampled yaw per XY point; empty space is untested. No inferred or smoothed boundary.',ha='center',fontsize=10);fig.subplots_adjust(bottom=.25,top=.87,wspace=.25)
for ext in ['png','pdf']:fig.savefig(OUT/f'uniform_1000_pickup_scatter.{ext}',dpi=180)
plt.close(fig)
# 5 mm visualization cells; continuous uniform sampling is never quantized.
xe=np.linspace(.02,.25,47);ye=np.linspace(-.15,.1,51);counts=np.zeros((50,46),int);success=np.zeros_like(counts);nonclear=np.zeros_like(counts)
for r in rows:
 i=min(45,np.searchsorted(xe,r['spawn']['plot_x'],side='right')-1);j=min(49,np.searchsorted(ye,r['spawn']['plot_y'],side='right')-1);counts[j,i]+=1;success[j,i]+=int(r['pickup_verified']);nonclear[j,i]+=int(r['planning']['reason'] not in ['initial_boundary_clearance','settled_boundary_clearance'])
z=np.zeros_like(counts);z[counts>0]=1;z[nonclear>0]=2;z[success>0]=3
fig,axes=plt.subplots(1,2,figsize=(13,8));cmap=ListedColormap(['#ffffff','#b7bec8','#ee8888','#079455']);norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
axes[0].pcolormesh(xe,ye,z,cmap=cmap,norm=norm,shading='flat',edgecolors='#eeeeee',linewidth=.15);axes[0].set_title('Observed outcomes in 5 mm cells')
heat=axes[1].pcolormesh(xe,ye,counts,cmap='Blues',shading='flat',vmin=0);axes[1].set_title('Number of sampled starts per cell');fig.colorbar(heat,ax=axes[1],shrink=.6,label='Sample count')
for ax in axes:ax.set_aspect('equal');ax.set(xlabel='Robot-right (m)',ylabel='Forward (m)')
fig.legend(handles=[Patch(facecolor=c,edgecolor='#aaaaaa',label=l) for c,l in zip(cmap.colors,['Untested','Clearance-only rejection(s)','Planning/grasp rejection(s), no pickup','At least one verified pickup'])],loc='lower center',ncol=2,bbox_to_anchor=(.5,.06),frameon=False,fontsize=9);fig.text(.5,.015,'Cells summarize sampled orientations only; they do not establish a continuous feasible region.',ha='center');fig.tight_layout(rect=[0,.16,1,.94]);fig.savefig(OUT/'uniform_1000_5mm_coverage.png',dpi=180);plt.close(fig)
summary=dict(trials=1000,physical_episodes=sum(r['motion_started'] for r in rows),verified_pickups=sum(r['pickup_verified'] for r in rows),full_task_successes=sum(r['success'] for r in rows),clearance_rejections=sum(r['planning']['reason'] in ['initial_boundary_clearance','settled_boundary_clearance'] for r in rows),planning_rejections=sum(not r['motion_started'] and r['planning']['reason'] not in ['initial_boundary_clearance','settled_boundary_clearance'] for r in rows),pickup_failures=sum(r['motion_started'] and not r['pickup_verified'] for r in rows),sampled_5mm_cells=int((counts>0).sum()),total_5mm_cells=int(counts.size),full_task_failure_reasons=dict(collections.Counter(r['reason'] for r in rows if r['motion_started'] and not r['success'])))
green=[r for r in rows if r['pickup_verified']]
if green:summary['observed_pickup_bounds_plot_m']={axis:[min(r['spawn'][axis] for r in green),max(r['spawn'][axis] for r in green)] for axis in ['plot_x','plot_y']}
(OUT/'analysis.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
report=f'''# 15° lean and right-side home: paired 1,000-start study

Sampled 1,000 independent uniform starts with plot X in [0.02,0.25] m, plot Y in [-0.15,0.10] m and yaw in [0,360) degrees. Seed and full schedule were fixed before screening. The full uniformly sampled schedule is paired with the upright baseline, including rejected starts; every simulation is rerun. No resampling or failed-trial replacement. Plot X = 0.1648 - world Y; plot Y = world X - 0.45. These are object-origin coordinates.

Refined planner: 600 IK iterations, 48 initial configurations per equivalent vertical gripper orientation, 5 mm descent/lift waypoints, 0.90 extension limit, 3 cm whole-tool source-half clearance, collision-checked fixed-home route. No extra dexterity rejection. Physical execution retains slow final vertical descent and central black-handle grasp.

Outcomes: {summary['clearance_rejections']} clearance rejections, {summary['planning_rejections']} planning rejections, {summary['physical_episodes']} physically executed episodes, {summary['verified_pickups']} verified pickups and {summary['full_task_successes']} full pick-and-place successes. All 1,000 starts are counted; planning rejects are not claimed as executed episodes.

The plots show observed pickup outcomes, not a guaranteed complete boundary. Uniform sampling is continuous; 5 mm cells are a plotting aggregation only. {summary['sampled_5mm_cells']} of {summary['total_5mm_cells']} plotting cells received samples, and each point has only one tested yaw. Green does not imply all orientations in the cell succeed. Empty cells are untested. Observed coordinate extrema do not define a filled green rectangle.

Files: uniform_1000_pickup_scatter.png/pdf; uniform_1000_5mm_coverage.png; attempts.jsonl; schedule.json; protocol.json; per-trial records and physical trajectories. No policy training started.
'''
(OUT/'report.md').write_text(report)
