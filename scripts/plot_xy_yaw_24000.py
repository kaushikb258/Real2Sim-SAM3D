from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import plotly.graph_objects as go
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_xy_yaw_24000'
rows=[json.loads(s) for s in (OUT/'attempts.jsonl').read_text().splitlines()];assert len(rows)==24000;locations=json.loads((OUT/'locations.json').read_text());groups=collections.defaultdict(list)
for r in rows:groups[r['location_id']].append(r)
assert len(groups)==1000 and all(len(v)==24 for v in groups.values())
per=[]
for loc in locations:
 rr=groups[loc['attempt']];per.append({'location_id':loc['attempt'],'plot_x':loc['plot_x'],'plot_y':loc['plot_y'],'angles_tested':24,'full_successes':sum(r['success'] for r in rr),'verified_pickups':sum(r['pickup_verified'] for r in rr),'physical_episodes':sum(r['motion_started'] for r in rr),'clearance_rejections':sum(r['planning']['reason'] in ['initial_boundary_clearance','settled_boundary_clearance'] for r in rr),'success_fraction':sum(r['success'] for r in rr)/24,'successful_angles_deg':sorted(r['spawn']['yaw_deg'] for r in rr if r['success'])})
(OUT/'per_location_results.json').write_text(json.dumps(per,indent=2));success=[r for r in per if r['full_successes']];none=[r for r in per if not r['full_successes']]
fig,axes=plt.subplots(1,2,figsize=(15,8))
for ax in axes:
 ax.add_patch(Rectangle((0,-.1651),.27305,.3302,fill=False,ec='#175cd3',lw=2));ax.add_patch(Rectangle((.02,-.15),.23,.25,fill=False,ec='#667085',ls=':'));ax.set(xlim=(0,.28),ylim=(-.17,.17),xlabel='Robot-right from blue-tote center (m)',ylabel='Forward from blue-tote center (m)');ax.set_aspect('equal');ax.grid(alpha=.12)
axes[0].scatter([r['plot_x'] for r in none],[r['plot_y'] for r in none],s=15,marker='x',c='#d92d20',label=f'0/24 successes: {len(none)}');axes[0].scatter([r['plot_x'] for r in success],[r['plot_y'] for r in success],s=20,c='#079455',label=f'At least one success: {len(success)}');axes[0].legend(fontsize=9);axes[0].set_title('Observed feasible XY projection across angles')
sc=axes[1].scatter([r['plot_x'] for r in per],[r['plot_y'] for r in per],c=[r['success_fraction'] for r in per],cmap='RdYlGn',vmin=0,vmax=1,s=25);fig.colorbar(sc,ax=axes[1],shrink=.65,label='Full pick-and-place successes / 24 random angles');axes[1].set_title('Orientation robustness at each XY')
fig.suptitle('24,000 trials: 24 random initial angles at each of 1,000 XY locations',fontsize=15,weight='bold');fig.text(.5,.025,'All angle draws retained, including clearance/planning rejects. No early stopping.\nRed means none of the 24 sampled angles succeeded, not that every possible angle fails.',ha='center',fontsize=10);fig.tight_layout(rect=[0,.1,1,.94]);fig.savefig(OUT/'xy_angle_success_maps.png',dpi=180);fig.savefig(OUT/'xy_angle_success_maps.pdf');plt.close(fig)
fig3=go.Figure()
categories=[('Full pick-and-place','#079455',lambda r:r['success'],True),('Pickup only','#f59e0b',lambda r:r['pickup_verified'] and not r['success'],True),('Planning / physical failure','#d92d20',lambda r:not r['pickup_verified'] and r['planning']['reason'] not in ['initial_boundary_clearance','settled_boundary_clearance'],True),('Clearance rejection','#98a2b3',lambda r:r['planning']['reason'] in ['initial_boundary_clearance','settled_boundary_clearance'],'legendonly')]
for name,color,test,visible in categories:
 rr=[r for r in rows if test(r)];fig3.add_trace(go.Scatter3d(x=[r['spawn']['plot_x'] for r in rr],y=[r['spawn']['plot_y'] for r in rr],z=[r['spawn']['yaw_deg'] for r in rr],mode='markers',name=f'{name}: {len(rr)}',visible=visible,marker=dict(size=3,color=color,opacity=.8),text=[f"Location {r['location_id']}; trial {r['attempt']}<br>{r['reason']}" for r in rr],hovertemplate='x=%{x:.3f} m<br>y=%{y:.3f} m<br>yaw=%{z:.1f}°<br>%{text}<extra></extra>'))
fig3.update_layout(title='3D observed outcomes: (x, y, initial screwdriver angle)',scene=dict(xaxis_title='Robot-right x (m)',yaxis_title='Forward y (m)',zaxis=dict(title='Yaw (degrees)',range=[0,360]),aspectmode='cube'),margin=dict(l=0,r=0,b=70,t=60),annotations=[dict(text='0° and 360° are identical. Each XY has 24 random yaw samples; this is sampled evidence, not an interpolated continuous boundary.',xref='paper',yref='paper',x=.5,y=-.08,showarrow=False)])
fig3.write_html(OUT/'xy_yaw_success_3d.html',include_plotlyjs=True,full_html=True)
summary={'trials':24000,'locations':1000,'angles_per_location':24,'locations_with_any_full_success':len(success),'locations_with_zero_full_success':len(none),'physical_episodes':sum(r['motion_started'] for r in rows),'verified_pickups':sum(r['pickup_verified'] for r in rows),'full_successes':sum(r['success'] for r in rows),'reason_counts':dict(collections.Counter(r['reason'] for r in rows))}
(OUT/'analysis.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
(OUT/'report.md').write_text('''# 24,000 random-angle trials

Exactly 24 independent uniform initial yaw angles in [0,360) were preselected for each of the existing 1,000 XY locations. Every trial is retained; no early stopping or failed-start replacement. The 15° fixed forward lean, right-shifted chest home, 3cm whole-tool half-tote clearance, 0.90 reach margin, vertical slow descent and black-handle-midpoint grasp remain unchanged. Planner budget: 600 IK iterations, 48 initial configurations per equivalent vertical orientation, 5mm Cartesian waypoints. Planner seeds are held fixed within each XY location.

All outcomes are in analysis.json; per-location angle success counts are in per_location_results.json. The standalone interactive xy_yaw_success_3d.html can be rotated and zoomed, with outcome classes toggled. The XY maps show whether any sampled angle succeeds and the fraction of 24 angles completing pick-and-place. These finite samples do not prove a continuous 3D boundary or impossibility at red locations. 0° and 360° are equivalent. Clearance and planning rejects are trial starts, not physically executed episodes. No pi0.5 training was started.
''')
