from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.colors import ListedColormap,BoundaryNorm
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_pickup_refined'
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
 ax.axhline(-.05,color='#475467',ls=':',lw=.8)
 ax.set(xlabel='Robot-right from tote center (m) →',ylabel='Forward from tote center (m) →');ax.set_aspect('equal')
axes[0].set(xlim=(-.29,.29),ylim=(-.18,.18),title='Full blue tote: refined planning map');axes[0].text(-.14,0,'Left half\nnot tested',ha='center',color='#667085')
axes[1].set(xlim=(0,.27305),ylim=(-.1651,.1651),title='Right half: approximately 1 cm cells')
legend=[Patch(color=colors[i],label=t) for i,t in enumerate(['No tested angle fits clearance','No feasible tested angle','Feasible: <25% of fitting angles','Feasible: 25–<50%','Feasible: ≥50%'])]
fig.legend(handles=legend,loc='lower center',ncol=3,fontsize=9,bbox_to_anchor=(.5,.08));fig.suptitle('Refined pickup-feasibility boundary',fontsize=16,weight='bold');fig.text(.5,.025,'Green: at least one tested orientation passes planning. Red: none found by the current planner.\n24 yaw angles per XY location; up to 300 IK iterations and 24 starts per vertical orientation. Planning only; grasp contact not validated.',ha='center',fontsize=10);fig.subplots_adjust(bottom=.25,top=.87,wspace=.25)
for ext in ['png','pdf']:fig.savefig(OUT/f'refined_boundary.{ext}',dpi=180)
green=[r for r in rows if r['green']];cells={ (r['ix'],r['iy']) for r in green};summary=dict(tested_xy_cells=len(groups),tested_xy_yaw_poses=len(rows),feasible_poses=len(green),feasible_xy_cells=len(cells),clearance_valid_poses=sum(r['reason']!='boundary_clearance' for r in rows))
if green:summary.update(feasible_plot_vertical_range=[min(r['x']-.45 for r in green),max(r['x']-.45 for r in green)],feasible_plot_horizontal_range=[min(.1648-r['y'] for r in green),max(.1648-r['y'] for r in green)])
(OUT/'analysis.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

# Additional orientation-specific maps avoid treating the union of yaw-dependent regions as universal.
fig,axes=plt.subplots(4,6,figsize=(20,14))
for angle,ax in zip(p['yaw_degrees'],axes.flat):
 a=np.zeros_like(z)
 for r in rows:
  if r['yaw_deg']==angle:a[r['ix'],r['iy']]=0 if r['reason']=='boundary_clearance' else 4 if r['green'] else 1
 ax.pcolormesh(.1648-ye[::-1],xe-.45,a[:,::-1],cmap=cmap,norm=norm,shading='flat')
 ax.set_aspect('equal');ax.set_title(f'Yaw {angle}°');ax.set(xlim=(0,.27305),ylim=(-.1651,.1651));ax.tick_params(labelsize=8)
fig.suptitle('Refined right-half planning boundary by screwdriver yaw',fontsize=18,weight='bold');fig.supxlabel('Robot-right from tote center (m)');fig.supylabel('Forward from tote center (m)');fig.tight_layout(rect=[.02,.02,1,.95]);fig.savefig(OUT/'refined_by_yaw.png',dpi=150);plt.close(fig)

# Scatter form: one marker per tested XY cell, aggregated across yaw.
fig,ax=plt.subplots(figsize=(11,8))
ax.add_patch(Rectangle((-.27305,-.1651),.5461,.3302,fill=False,edgecolor='#175cd3',lw=2));ax.axvline(0,color='#667085',ls='--',lw=1)
for kind,label,col,marker in [(0,'No tested angle fits clearance','#cbd0d8','.'),(1,'No feasible angle found','#d92d20','x'),(2,'At least one feasible angle','#079455','o')]:
 pts=[]
 for (i,j),rr in groups.items():
  cls=0 if all(r['reason']=='boundary_clearance' for r in rr) else 2 if any(r['green'] for r in rr) else 1
  if cls==kind:pts.append([.1648-rr[0]['y'],rr[0]['x']-.45])
 if pts:
  pts=np.array(pts);ax.scatter(*pts.T,c=col,marker=marker,s=25 if kind else 10,label=f'{label} ({len(pts)} cells)',alpha=.8)
ax.set(xlim=(-.29,.29),ylim=(-.18,.18),xlabel='Robot-right from tote center (m) →',ylabel='Forward from tote center (m) →',title='Refined XY scatter — planning feasibility, aggregated over 24 angles');ax.set_aspect('equal');ax.text(-.14,0,'Left half\nnot tested',ha='center',color='#667085');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,frameon=False,fontsize=10);fig.text(.5,.025,'Green means at least one tested orientation admits a vertical pickup path; it is not a guarantee for arbitrary yaw.\nApproximately 1 cm spacing. No interpolated curve or filled convex hull.',ha='center',fontsize=10);fig.subplots_adjust(bottom=.25,top=.9)
for ext in ['png','pdf']:fig.savefig(OUT/f'refined_xy_scatter.{ext}',dpi=180)
plt.close(fig)
report=f'''# Refined workspace map

Tested {summary['tested_xy_cells']} XY cell centers and {summary['tested_xy_yaw_poses']} XY/yaw combinations. Found {summary['feasible_poses']} planning-feasible poses at {summary['feasible_xy_cells']} XY cell centers.

Grid spacing is about 1 cm across the entire right half of the blue tote. At each location, yaw samples cover 0–345 degrees in 15-degree increments. Each clearance-valid pose receives up to 24 starting configurations for each of two vertical gripper orientations, with up to 300 iterations per IK solve. Every accepted candidate passes vertical descent/lift collision checks, the 0.90 extension threshold and a collision-checked route from fixed chest home. Additional joint-margin and Jacobian rejection gates remain disabled.

Green shading means at least one angle passes; darker green means a larger fraction of clearance-valid tested angles passes. Gray means no sampled yaw fits the whole-tool 3 cm source-half inset. Red means no candidate was found, not a proof of impossibility. Cell interiors and angles between samples remain unverified. Coordinates describe the object origin, not the handle center.

This is a planning-feasibility map, not physical grasp validation. The matched-pose replay separately demonstrates one physically verified recovery among 23 earlier rejections; see ../digit_refined_matched_replay/report.md. The earlier coarse maps and this scan differ in grid, yaw spacing and planner search, so apparent area changes cannot be attributed solely to a single planner setting.

Plots: refined_boundary.png, refined_xy_scatter.png, refined_by_yaw.png. Raw pose records and accepted candidate configurations are in map.jsonl. No policy training was started.
'''
(OUT/'report.md').write_text(report)
