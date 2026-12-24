from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.colors import ListedColormap,BoundaryNorm
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_pickup_refined_near_edge_5mm'
p=json.loads((OUT/'protocol.json').read_text());rows=[json.loads(l) for l in (OUT/'map.jsonl').read_text().splitlines()]
assert len(rows)==p['total_poses']
xe=np.array(p['x_edges']);ye=np.array(p['y_edges']);z=np.zeros((len(xe)-1,len(ye)-1));groups={}
for r in rows:groups.setdefault((r['ix'],r['iy']),[]).append(r)
for (i,j),rr in groups.items():
 valid=[r for r in rr if r['reason']!='boundary_clearance'];g=sum(r['green'] for r in rr)
 z[i,j]=0 if not valid else 1 if not g else 2 if g/len(valid)<.25 else 3 if g/len(valid)<.5 else 4
colors=['#d0d5dd','#ee8888','#b9e6b2','#56b870','#16763e'];cmap=ListedColormap(colors);norm=BoundaryNorm(np.arange(-.5,5),5)
fig,axes=plt.subplots(1,2,figsize=(15,7))
for ax in axes:
 ax.set_facecolor('#fafafa');ax.add_patch(Rectangle((-.27305,-.1651),.5461,.3302,fill=False,edgecolor='#175cd3',lw=2,zorder=5));ax.axvline(0,color='#667085',ls='--',lw=1)
 ax.pcolormesh(.1648-ye[::-1],xe-.45,z[:,::-1],cmap=cmap,norm=norm,shading='flat',edgecolors='white',linewidth=.15)
 ax.axhline(-.05,color='#475467',ls='--',lw=1)
 ax.set(xlabel='Robot-right from tote center (m) →',ylabel='Forward from tote center (m) →');ax.set_aspect('equal')
axes[0].set(xlim=(-.29,.29),ylim=(-.18,.18),title='Full blue tote: newly tested strip');axes[0].text(-.14,0,'Left half\nnot tested',ha='center',color='#667085');axes[0].text(.14,.05,'Outside this scan',ha='center',color='#667085')
axes[1].set(xlim=(0,.27305),ylim=(-.1651,-.045),title='Detailed view below −0.05 m')
legend=[Patch(color=colors[i],label=t) for i,t in enumerate(['No tested angle fits clearance','No feasible tested angle','Feasible: <25% of fitting angles','Feasible: 25–<50%','Feasible: ≥50%'])]
fig.legend(handles=legend,loc='lower center',ncol=3,fontsize=9,bbox_to_anchor=(.5,.08));fig.suptitle('Refined 5 mm pickup-feasibility scan below −0.05 m',fontsize=16,weight='bold');fig.text(.5,.025,'Green: at least one tested orientation passes planning. Red: none found by the current planner.\n48 yaw angles per XY location; up to 300 IK iterations and 24 starts per vertical orientation. Planning feasibility only.',ha='center',fontsize=10);fig.subplots_adjust(bottom=.25,top=.87,wspace=.25)
for ext in ['png','pdf']:fig.savefig(OUT/f'refined_near_edge_boundary.{ext}',dpi=180)
green=[r for r in rows if r['green']];cells={ (r['ix'],r['iy']) for r in green};summary=dict(tested_xy_cells=len(groups),tested_xy_yaw_poses=len(rows),feasible_poses=len(green),feasible_xy_cells=len(cells),clearance_valid_poses=sum(r['reason']!='boundary_clearance' for r in rows))
if green:summary.update(feasible_plot_vertical_range=[min(r['x']-.45 for r in green),max(r['x']-.45 for r in green)],feasible_plot_horizontal_range=[min(.1648-r['y'] for r in green),max(.1648-r['y'] for r in green)])
(OUT/'analysis.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

fig,ax=plt.subplots(figsize=(12,7))
for kind,label,col,marker in [(0,'No tested yaw fits clearance','#cbd0d8','.'),(1,'No feasible tested yaw','#d92d20','x'),(2,'At least one feasible yaw','#079455','o')]:
 pts=[]
 for rr in groups.values():
  cls=0 if all(r['reason']=='boundary_clearance' for r in rr) else 2 if any(r['green'] for r in rr) else 1
  if cls==kind:pts.append([.1648-rr[0]['y'],rr[0]['x']-.45])
 if pts:
  pts=np.array(pts);ax.scatter(*pts.T,c=col,marker=marker,s=22 if kind else 9,label=f'{label} ({len(pts)} cells)',alpha=.8)
ax.set(xlim=(0,.27305),ylim=(-.1651,-.045),xlabel='Robot-right from tote center (m) →',ylabel='Forward from tote center (m) →',title='Refined XY scatter below −0.05 m — approximately 5 mm spacing');ax.set_aspect('equal');ax.axhline(-.05,color='#667085',ls='--');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2,frameon=False);fig.text(.5,.04,'Each marker is an XY location tested at 48 yaw angles. Green means a feasible vertical pickup path was found.\nContact grasping was not executed in this scan; red means no solution found, not proven impossible.',ha='center',fontsize=10);fig.subplots_adjust(bottom=.3,top=.87)
for ext in ['png','pdf']:fig.savefig(OUT/f'refined_near_edge_scatter.{ext}',dpi=180)
plt.close(fig)
report=f"# Refined near-edge scan\n\nTested {summary['tested_xy_cells']} XY cells and {summary['tested_xy_yaw_poses']} poses. {summary['clearance_valid_poses']} poses fit the initial whole-tool clearance constraint. Found {summary['feasible_poses']} planning-feasible poses at {summary['feasible_xy_cells']} XY cells.\n\nPlot vertical coordinate = world X - 0.45 m; horizontal = 0.1648 m - world Y. Region: vertical below -0.05 m, robot-right half. Cell spacing is approximately 5 mm; yaw spacing 7.5 degrees. Up to 300 IK iterations and 24 initial configurations per each of two vertical gripper orientations. Reach ratio <=0.90, 3 cm whole-tool clearance, fixed chest home, centered black-handle target, and collision-checked vertical descent/lift remain unchanged. Dexterity rejection is disabled.\n\nThis is planning-feasibility evidence, not a physical grasp success map. Green is the union of accepted tested orientations; cell interiors and other orientations are unverified. Gray is geometry exclusion, red solver/path rejection. Darker green represents the fraction of initially clearance-valid sampled angles that pass. No smoothing or convex hull is used to invent a boundary. No training was started.\n"
(OUT/'report.md').write_text(report)
