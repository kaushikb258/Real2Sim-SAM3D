from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_dewalt_60percent_2000'
rows=sorted([json.loads(l) for l in (OUT/'attempts.jsonl').read_text().splitlines()],key=lambda r:r['attempt']);assert len(rows)==2000
success=np.array([r['success'] for r in rows]);xyz=np.array([[r['spawn']['plot_x'],r['spawn']['plot_y'],r['spawn']['yaw_deg']] for r in rows]);n=int(success.sum());physical=sum(r['physical_episodes'] for r in rows);reasons=dict(collections.Counter(r['reason'] for r in rows))
for r in rows:
 for c in r['candidate_results']:
  if c['success']:assert c['audit']['passed']
f=plt.figure(figsize=(14,6));a=f.add_subplot(121);b=f.add_subplot(122,projection='3d')
for mask,color,label in [(~success,'#d94a46','Failed pose'),(success,'#159447','Successful placement')]:
 a.scatter(xyz[mask,0],xyz[mask,1],c=color,s=10,alpha=.5,label=label);b.scatter(*xyz[mask].T,c=color,s=10,alpha=.5,label=label)
a.set(xlim=(.02,.25),ylim=(-.15,.1),xlabel='x (m)',ylabel='y (m)',title='Observed XY outcomes');a.legend();a.set_aspect('equal');b.set(xlim=(.02,.25),ylim=(-.15,.1),zlim=(0,360),xlabel='x (m)',ylabel='y (m)',zlabel='Initial angle (degrees)',title='Observed 3D outcomes');f.suptitle(f'DeWalt: 60% handle targets + sized opening — {n}/2000 successes ({n/20:.1f}%)');f.tight_layout();f.savefig(OUT/'green_red_scatter.png',dpi=170);f.savefig(OUT/'green_red_scatter.pdf');plt.close(f)
fig=go.Figure()
for mask,color,label in [(~success,'#d94a46','Failure'),(success,'#159447','Success')]:
 rr=[r for r,m in zip(rows,mask) if m];fig.add_trace(go.Scatter3d(x=xyz[mask,0],y=xyz[mask,1],z=xyz[mask,2],mode='markers',marker=dict(color=color,size=3,opacity=.4 if label=='Failure' else 1),name=f'{label}: {len(rr)}',text=[f"Trial {r['attempt']}: {r['reason']}; second handle retry={r['retry_used']}" for r in rr],hovertemplate='x=%{x:.4f}<br>y=%{y:.4f}<br>angle=%{z:.1f}°<br>%{text}<extra></extra>'))
fig.update_layout(title=f'DeWalt 60% handle targets + sized opening: {n}/2000 successes',scene=dict(xaxis_title='x (m)',yaxis_title='y (m)',zaxis_title='Initial angle (degrees)'),height=850);fig.write_html(OUT/'green_red_3d.html',include_plotlyjs=True)
text=f'''# DeWalt 60% handle study

- Full pick-and-place successes: {n}/2000 ({n/20:.2f}%).
- Physical attempts, including alternate-handle retries: {physical}.
- Verified pickups: {sum(r['pickup_verified'] for r in rows)}.
- Successes recovered by the other handle: {sum(r['retry_recovered'] for r in rows)}.
- Failure/outcome counts: {json.dumps(reasons)}.

The same 2000 uniform initial poses and planner seeds as the baseline were used. Baseline: zero full successes. This comparison changes both the grasp location (60% along each reconstructed handle centerline) and the aperture before descent (local width + 6 mm clearance). It does not isolate the effect of location alone. The approximate handle junction is local x=0; annotations document the centerlines and targets. Home pose, 15-degree lean, vertical approach, slow descent, IK budget, whole-object 3 cm clearance and contact verification remain in force.

Green/red points are observed samples, not an interpolated continuous boundary. All successful trajectories passed the execution-time audit. No training was started.
'''
(OUT/'report.md').write_text(text);(OUT/'READY.json').write_text(json.dumps(dict(status='complete',successes=n,trials=2000,plots=['green_red_scatter.png','green_red_3d.html']),indent=2));print(text)
