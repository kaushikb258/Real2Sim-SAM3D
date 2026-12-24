from pathlib import Path
import json,collections,datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import plotly.graph_objects as go
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_stanley_wrench_best2_24000';P=OUT/'interim';P.mkdir(exist_ok=True)
schedule=json.loads((OUT/'schedule.json').read_text());planned=len(schedule);expected=collections.Counter(s['location_id'] for s in schedule)
rows=[]
with (OUT/'attempts.jsonl').open() as f:
 for line in f:
  try:rows.append(json.loads(line))
  except json.JSONDecodeError:break
assert rows
xyz=np.array([[r['spawn']['plot_x'],r['spawn']['plot_y'],r['spawn']['yaw_deg']] for r in rows]);ok=np.array([r['success'] for r in rows]);clear=np.array([r['reason']=='initial_boundary_clearance' for r in rows]);groups=collections.defaultdict(list)
for r in rows:groups[r['location_id']].append(r)
fig,axes=plt.subplots(1,2,figsize=(14,7))
for ax in axes:
 ax.add_patch(Rectangle((-.27305,-.1651),.5461,.3302,fill=False,lw=2,color='royalblue'));ax.axvline(0,color='royalblue',ls='--');ax.add_patch(Rectangle((.02,-.15),.23,.25,fill=False,color='black',ls=':'));ax.set(xlabel='x, robot-right (m)',ylabel='y, forward (m)',aspect='equal');ax.grid(alpha=.15)
axes[0].set(xlim=(-.29,.29),ylim=(-.18,.18),title='Full blue-tote interior')
axes[1].set(xlim=(.01,.26),ylim=(-.16,.11),title='Sampled region, enlarged')
for ax in axes:
 ax.scatter(xyz[~ok,0],xyz[~ok,1],c='#d64545',s=20,alpha=.5)
 ax.scatter(xyz[ok,0],xyz[ok,1],c='#159447',s=40,edgecolors='white',linewidths=.4,zorder=3)
ax=axes[1];ax.legend(handles=[Line2D([],[],marker='o',ls='',color='#159447',label='At least one successful tested angle'),Line2D([],[],marker='o',ls='',color='#d64545',label='No successful tested angle yet')],loc='lower left',fontsize=8)
fig.suptitle(f'INTERIM: {len(rows):,} / {planned:,} poses • {ok.sum():,} full placements\n170 g wrench; 20% → 80%',fontsize=14)
fig.text(.5,.025,'Angles overlap in this 2D projection; green is drawn on top. Blank = not yet sampled here.\nRed reflects completed tests only; some locations still have angles pending. No boundary interpolation.',ha='center',fontsize=10);fig.tight_layout(rect=(0,.08,1,.91));fig.savefig(P/'xy_scatter.png',dpi=170);plt.close(fig)
f=plt.figure(figsize=(11,9));ax=f.add_subplot(projection='3d');ax.scatter(*xyz[~ok].T,c='#d64545',s=8,alpha=.2);ax.scatter(*xyz[ok].T,c='#159447',s=23,alpha=.95);ax.set(xlabel='x (m)',ylabel='y (m)',zlabel='Initial yaw (degrees)',xlim=(.02,.25),ylim=(-.15,.1),zlim=(0,360),title=f'INTERIM: {len(rows):,}/{planned:,} completed poses; {ok.sum():,} placements');ax.view_init(elev=23,azim=-55);f.savefig(P/'green_red_3d.png',dpi=160);plt.close(f)
f=go.Figure()
for name,mask,color,opacity in [('Initial clearance failure',~ok&clear,'#d64545',.2),('Other failure',~ok&~clear,'#a51c30',.65),('Full placement success',ok,'#159447',1)]:
 f.add_trace(go.Scatter3d(x=xyz[mask,0],y=xyz[mask,1],z=xyz[mask,2],mode='markers',name=f'{name} ({mask.sum()})',marker=dict(size=4,color=color,opacity=opacity)))
f.update_layout(title=f'INTERIM: {len(rows):,}/{planned:,} poses, {ok.sum():,} full placements',scene=dict(xaxis=dict(title='x (m)',range=[.02,.25]),yaxis=dict(title='y (m)',range=[-.15,.1]),zaxis=dict(title='Yaw (degrees)',range=[0,360]),aspectmode='cube'),height=850);f.write_html(P/'green_red_3d.html',include_plotlyjs=True)
meta=dict(completed_snapshot=len(rows),successes=int(ok.sum()),locations_observed=len(groups),locations_complete=sum(len(rr)==expected[k] for k,rr in groups.items()),locations_with_success=sum(any(r['success'] for r in rr) for rr in groups.values()),timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());(P/'snapshot.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta))
