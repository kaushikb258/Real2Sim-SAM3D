from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_other_tools_2000';AID='dewalt_dwht82821'
rows=[json.loads(l) for l in (OUT/'attempts.jsonl').read_text().splitlines()];rows=sorted([r for r in rows if r['asset_id']==AID],key=lambda r:r['attempt']);assert len(rows)==2000
folder=OUT/'plots';folder.mkdir(exist_ok=True)
fig=go.Figure()
categories=[('Successful placement','#159447',lambda r:r['success'],5,1.),('Failed: initial clearance','#d94a46',lambda r:not r['success'] and r['reason']=='initial_boundary_clearance',3,.35),('Failed: passed initial clearance','#b71c1c',lambda r:not r['success'] and r['reason']!='initial_boundary_clearance',6,1.)]
for name,color,predicate,size,opacity in categories:
 rr=[r for r in rows if predicate(r)]
 fig.add_trace(go.Scatter3d(x=[r['spawn']['plot_x'] for r in rr],y=[r['spawn']['plot_y'] for r in rr],z=[r['spawn']['yaw_deg'] for r in rr],mode='markers',name=f'{name} ({len(rr)})',marker=dict(color=color,size=size,opacity=opacity),text=[f"Trial {r['attempt']}<br>Outcome: {r['reason']}<br>Physical attempts: {r['physical_episodes']}<br>Other handle retried: {r['retry_used']}<br>"+'<br>'.join(f"Handle {c['candidate_index']+1}: {c['reason']}" for c in r['candidate_results']) for r in rr],hovertemplate='x=%{x:.4f} m<br>y=%{y:.4f} m<br>angle=%{z:.1f}°<br>%{text}<extra></extra>'))
fig.update_layout(title=dict(text='DeWalt pliers: 2,000 sampled poses — 0 successful placements<br><sup>Green = success; red = failure. No green points were observed. These samples do not establish a continuous boundary.</sup>',font=dict(size=19)),scene=dict(xaxis=dict(title='x, robot-right (m)',range=[.02,.25]),yaxis=dict(title='y, forward (m)',range=[-.15,.1]),zaxis=dict(title='Initial angle (degrees)',range=[0,360]),aspectmode='cube'),height=850,margin=dict(t=150),legend=dict(orientation='h',y=1.04),updatemenus=[dict(type='buttons',direction='right',x=0,y=1.15,buttons=[dict(label='All 2,000 poses',method='update',args=[{'visible':[True,True,True]}]),dict(label='35 poses passing initial clearance',method='update',args=[{'visible':[True,False,True]}])])])
fig.write_html(folder/f'{AID}_green_red_3d.html',include_plotlyjs=True)
f=plt.figure(figsize=(15,7))
for i,filtered in enumerate([False,True]):
 ax=f.add_subplot(1,2,i+1,projection='3d');rr=[r for r in rows if not filtered or r['reason']!='initial_boundary_clearance'];xyz=np.array([[r['spawn']['plot_x'],r['spawn']['plot_y'],r['spawn']['yaw_deg']] for r in rr]);colors=['#159447' if r['success'] else '#cf3535' for r in rr]
 ax.scatter(xyz[:,0],xyz[:,1],xyz[:,2],c=colors,s=22 if filtered else 8,alpha=.85 if filtered else .35,depthshade=False);ax.set(xlim=(.02,.25),ylim=(-.15,.1),zlim=(0,360),xlabel='x, robot-right (m)',ylabel='y, forward (m)',zlabel='Initial angle (degrees)',title='35 poses passing initial clearance' if filtered else 'All 2,000 sampled poses');ax.view_init(elev=24,azim=-55)
f.suptitle('DeWalt pliers: green = successful placement; red = failure\n0 successes — no observed green zone',fontsize=16);f.text(.5,.015,'1,965 initial-clearance rejections • 34 final contact failures • 1 final planning failure\n35 unique poses passed initial clearance; 67 physical attempts include alternate-handle retries.',ha='center',fontsize=10);f.subplots_adjust(bottom=.15,top=.83,wspace=.12);f.savefig(folder/f'{AID}_green_red_3d.png',dpi=160);f.savefig(folder/f'{AID}_green_red_3d.pdf');plt.close(f)
print(folder/f'{AID}_green_red_3d.html')
