"""Observed XY projection and interactive XY/yaw samples, without interpolated zones."""
from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import plotly.graph_objects as go
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_clearance_angle_retries_840'
original=[json.loads(s) for s in (ROOT/'outputs/digit_uniform_xy_1000_lean15_right_home/attempts.jsonl').read_text().splitlines()];retry=[json.loads(s) for s in (OUT/'results.jsonl').read_text().splitlines()];assert len(original)==1000 and len(retry)==840
byid={r['source_attempt']:r for r in retry};successposes=[]
for r in original:
 if r['success']:successposes.append({'source_attempt':r['attempt'],'origin':'original_angle','spawn':r['spawn']})
 elif r['attempt'] in byid:
  success=next((t for t in byid[r['attempt']]['tests'] if t['success']),None)
  if success:successposes.append({'source_attempt':r['attempt'],'origin':'alternative_angle','spawn':success['spawn']})
(OUT/'known_successful_xyz_yaw.json').write_text(json.dumps(successposes,indent=2))
fig,ax=plt.subplots(figsize=(10,8));ax.add_patch(Rectangle((-.27305,-.1651),.5461,.3302,fill=False,ec='#175cd3',lw=2));ax.axvline(0,color='#667085',ls='--');ax.add_patch(Rectangle((.02,-.15),.23,.25,fill=False,ec='#667085',ls=':'))
good={r['source_attempt'] for r in successposes};others=[r for r in original if r['attempt'] not in good]
ax.scatter([r['spawn']['plot_x'] for r in others],[r['spawn']['plot_y'] for r in others],s=14,c='#c5c9d0',marker='x',label=f'No full success found: {len(others)}')
for label,color,kind in [('Original-angle success','#176747','original_angle'),('Recovered by changing angle','#12b76a','alternative_angle')]:
 rr=[r for r in successposes if r['origin']==kind];ax.scatter([r['spawn']['plot_x'] for r in rr],[r['spawn']['plot_y'] for r in rr],s=24,c=color,label=f'{label}: {len(rr)}')
ax.set(xlim=(-.29,.29),ylim=(-.18,.18),xlabel='Robot-right from blue-tote center (m)',ylabel='Forward from blue-tote center (m)',title='Locations with at least one demonstrated full pick-and-place');ax.set_aspect('equal');ax.grid(alpha=.15);ax.legend(loc='lower left',fontsize=9);ax.text(-.14,.08,'Left half\nnot sampled',ha='center',color='#667085');fig.text(.5,.025,'Projection across tested angles only. Grey does not prove all angles fail.\nAngle retries cover the 840 original clearance rejects; the other 160 locations were not angle-swept.',ha='center');fig.tight_layout(rect=[0,.08,1,1]);fig.savefig(OUT/'combined_known_success_xy.png',dpi=180);plt.close(fig)
trials=original+[t for r in retry for t in r['tests']]
groups=[('Full pick-and-place','#079455',lambda t:t['success'],True),('Pickup only','#f59e0b',lambda t:t['pickup_verified'] and not t['success'],True),('Planning / physical failure','#d92d20',lambda t:not t['pickup_verified'] and t['planning']['reason'] not in ['initial_boundary_clearance','settled_boundary_clearance'],True),('Clearance rejection','#98a2b3',lambda t:t['planning']['reason'] in ['initial_boundary_clearance','settled_boundary_clearance'],'legendonly')]
fig3=go.Figure()
for label,color,test,visible in groups:
 rr=[t for t in trials if test(t)]
 fig3.add_trace(go.Scatter3d(x=[t['spawn']['plot_x'] for t in rr],y=[t['spawn']['plot_y'] for t in rr],z=[t['spawn']['yaw_deg'] for t in rr],mode='markers',marker=dict(size=4 if label.startswith('Full') else 2,color=color,opacity=.85 if visible is True else .15),name=f'{label} ({len(rr)})',visible=visible,text=[f"Trial {t['attempt']}<br>{t['reason']}" for t in rr],hovertemplate='x=%{x:.3f} m<br>y=%{y:.3f} m<br>yaw=%{z:.1f}°<br>%{text}<extra></extra>'))
fig3.update_layout(title='Observed (x, y, initial angle) outcomes — rotate and zoom',scene=dict(xaxis=dict(title='Robot-right x (m)',range=[.02,.25]),yaxis=dict(title='Forward y (m)',range=[-.15,.1]),zaxis=dict(title='Initial yaw (degrees)',range=[0,360]),aspectmode='cube'),margin=dict(l=0,r=0,b=60,t=60),annotations=[dict(text='0° and 360° are identical. Untested angles are not failures. Search stops at first full success; this is not a complete 3D boundary.',xref='paper',yref='paper',x=.5,y=-.08,showarrow=False)],legend=dict(x=0,y=1))
fig3.write_html(OUT/'xy_yaw_outcomes_3d.html',include_plotlyjs=True,full_html=True)
summary={'original_full_success_locations':sum(r['origin']=='original_angle' for r in successposes),'additional_full_success_locations':sum(r['origin']=='alternative_angle' for r in successposes),'total_known_full_success_locations':len(successposes),'original_unique_xy_locations':1000,'angle_retry_locations':840,'note':'At-least-one-angle coverage, not random-angle or policy success rate.'}
(OUT/'combined_workspace_summary.json').write_text(json.dumps(summary,indent=2));print(summary)
