"""Discrete, unsmoothed workspace boundary and spatial trial outcomes."""
from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Rectangle,Patch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_pickup_boundary';RUN=ROOT/'outputs/digit_pickup_boundary_400'
p=json.loads((OUT/'protocol.json').read_text());rows=[json.loads(l) for l in (OUT/'map.jsonl').read_text().splitlines()]
xe=np.array(p['x_edges']);ye=np.array(p['y_edges']);nx=len(xe)-1;ny=len(ye)-1
# robot-right horizontal, forward vertical
cx,cy=.45,.1648
colors=['#d0d5dd','#ef7775','#f8cc69','#45ad79'];cmap=ListedColormap(colors);norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)
def decorate(ax):
 ax.add_patch(Rectangle((-.27305,-.1651),.5461,.3302,fill=False,edgecolor='#175cd3',lw=2,zorder=8));ax.axvline(0,color='#667085',ls='--',lw=1)
 ax.set(xlim=(-.29,.29),ylim=(-.18,.18),xlabel='Robot-right from tote center (m) →',ylabel='Farther from robot (m) →');ax.set_aspect('equal')
 ax.text(-.14,.13,'Left half\nnot sampled',ha='center',color='#667085')
def categories(sub):
 z=np.zeros((nx,ny));fraction=np.full((nx,ny),np.nan)
 for i in range(nx):
  for j in range(ny):
   rr=[r for r in sub if r['ix']==i and r['iy']==j];valid=[r for r in rr if r['reason']!='boundary_clearance'];g=sum(r['green'] for r in valid)
   z[i,j]=0 if not valid else 1 if g==0 else 3 if g==len(valid) else 2
   if valid:fraction[i,j]=g/len(valid)
 return z,fraction
def paint(ax,sub):
 z,f=categories(sub);ax.pcolormesh(cy-ye[::-1],xe-cx,z[:,::-1],cmap=cmap,norm=norm,shading='flat',edgecolors='white',linewidth=.3)
 # Outline exact tested cells admitting >=1 angle; no smoothing across untested positions.
 for i in range(nx):
  for j in range(ny):
   if z[i,j]<2:continue
   l,r=cy-ye[j+1],cy-ye[j];b,t=xe[i]-cx,xe[i+1]-cx
   for cond,xx,yy in [(j==ny-1 or z[i,j+1]<2,[l,l],[b,t]),(j==0 or z[i,j-1]<2,[r,r],[b,t]),(i==0 or z[i-1,j]<2,[l,r],[b,b]),(i==nx-1 or z[i+1,j]<2,[l,r],[t,t])]:
    if cond:ax.plot(xx,yy,color='#166534',lw=2,zorder=7)
 decorate(ax)
 return z,f
legend=[Patch(color=colors[3],label='All tested clearance-valid angles pass'),Patch(color=colors[2],label='Some angles pass'),Patch(color=colors[1],label='No tested angle passes planning'),Patch(color=colors[0],label='No tested angle fits 3 cm clearance')]
fig,ax=plt.subplots(figsize=(12,8));z,f=paint(ax,rows);ax.set_title('Pickup-feasibility boundary across the blue tote\n14 × 12 XY cells · 12 yaw angles · two planner seeds per valid pose',weight='bold');ax.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,fontsize=9,frameon=False);fig.text(.5,.025,'Dark green outline: cells with at least one feasible tested angle. This is a coarse planning boundary, not guaranteed pickup success.\nCell centers were tested; interiors are unverified. Red means rejected by this planner, not proven physically impossible.',ha='center',fontsize=10);fig.subplots_adjust(bottom=.28,top=.88,left=.1,right=.98)
for ext in ['png','pdf']:fig.savefig(OUT/f'workspace_boundary.{ext}',dpi=180)
plt.close(fig)
fig,axes=plt.subplots(3,4,figsize=(16,11))
for angle,ax in zip(p['yaw_degrees'],axes.flat):
 paint(ax,[r for r in rows if r['yaw_deg']==angle]);ax.set_title(f'Yaw {angle}°');ax.set_xlabel('');ax.set_ylabel('');ax.tick_params(labelsize=8)
fig.suptitle('Boundary changes with screwdriver orientation — planning checks only',weight='bold',fontsize=17);fig.legend(handles=[legend[0],legend[2],legend[3]],loc='lower center',ncol=3,fontsize=10);fig.tight_layout(rect=[0,.06,1,.95]);fig.savefig(OUT/'boundary_by_yaw.png',dpi=180);plt.close(fig)
if (RUN/'complete.json').exists():
 rr=[json.loads(l) for l in (RUN/'attempts.jsonl').read_text().splitlines()];summary=json.loads((RUN/'complete.json').read_text())
 fig,axes=plt.subplots(1,2,figsize=(16,7));paint(axes[0],rows);axes[0].set_title('Uniform-grid planning boundary');decorate(axes[1]);axes[1].set_title(f"400 spatially balanced attempts\n{summary['motion_started']} executed; {summary['successes']} succeeded")
 for label,select,col,marker,size in [('Rejected before motion',lambda r:not r['motion_started'],'#ef7775','x',28),('Executed: failure',lambda r:r['motion_started'] and not r['success'],'#a30000','X',65),('Executed: success',lambda r:r['success'],'#079455','o',40)]:
  pts=np.array([r['spawn']['position'][:2] for r in rr if select(r)])
  if len(pts):axes[1].scatter(cy-pts[:,1],pts[:,0]-cx,c=col,marker=marker,s=size,label=f'{label} ({len(pts)})',alpha=.8,zorder=6)
 axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.2),fontsize=9,frameon=False);axes[0].legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,-.2),fontsize=8,frameon=False,ncol=2)
 fig.text(.5,.025,'Each attempt uses one randomized XY/yaw pose; no physical failure is replaced. Reach and clearance checks remain active.\nDots are object origins. Neither the grid nor these trials proves that every pose within an outlined cell will succeed.',ha='center',fontsize=10);fig.subplots_adjust(bottom=.32,top=.85,wspace=.28)
 for ext in ['png','pdf']:fig.savefig(RUN/f'boundary_and_400_attempts.{ext}',dpi=180)
 plt.close(fig)
 reasons=collections.Counter(c['reason'] for r in rr if not r['motion_started'] for c in r['screen_checks']);failures=collections.Counter(r['reason'] for r in rr if r['motion_started'] and not r['success'])
 report=dict(summary=summary,screen_rejection_reasons_per_seed=dict(reasons),physical_failure_reasons=dict(failures),unique_spatial_cells=len({tuple(r['spawn']['cell']) for r in rr}),tested_x_range=[min(r['spawn']['position'][0] for r in rr),max(r['spawn']['position'][0] for r in rr)],tested_y_range=[min(r['spawn']['position'][1] for r in rr),max(r['spawn']['position'][1] for r in rr)])
 (RUN/'analysis.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
print('Boundary map saved:',OUT/'workspace_boundary.png')
