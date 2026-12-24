from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import plotly.graph_objects as go
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_dewalt_bend_100g_2400'
rows=[json.loads(l) for l in (OUT/'attempts.jsonl').read_text().splitlines()];assert len(rows)==2400
p=OUT/'plots';p.mkdir(exist_ok=True)
xyz=np.array([[r['spawn']['plot_x'],r['spawn']['plot_y'],r['spawn']['yaw_deg']] for r in rows]);ok=np.array([r['success'] for r in rows]);clear=np.array([r['reason']=='initial_boundary_clearance' for r in rows]);fig=go.Figure()
for name,mask,color,opacity in [('Failed initial clearance',~ok&clear,'#dc5555',.15),('Other failure',~ok&~clear,'#b82525',.5),('Successful placement',ok,'#139747',1.)]:
 fig.add_trace(go.Scatter3d(x=xyz[mask,0],y=xyz[mask,1],z=xyz[mask,2],mode='markers',name=f'{name} ({mask.sum()})',marker=dict(size=3,color=color,opacity=opacity)))
fig.update_layout(title='Bend grasps, 0.10 kg DeWalt pliers: 2,400 sampled poses, 40 N nominal setting',scene=dict(xaxis_title='x (m)',yaxis_title='y (m)',zaxis_title='Initial yaw (degrees)',aspectmode='cube'),height=900,updatemenus=[dict(buttons=[dict(label='All outcomes',method='restyle',args=[{'visible':[True,True,True]}]),dict(label='Hide initial clearance failures',method='restyle',args=[{'visible':[False,True,True]}]),dict(label='Successes only',method='restyle',args=[{'visible':[False,False,True]}])])]);fig.write_html(p/'green_red_3d.html',include_plotlyjs=True)
f=plt.figure(figsize=(12,9));ax=f.add_subplot(projection='3d');ax.scatter(*xyz[~ok].T,c='#d64545',s=3,alpha=.12);ax.scatter(*xyz[ok].T,c='#159447',s=10,alpha=.9);ax.set(xlabel='x (m)',ylabel='y (m)',zlabel='Initial yaw (degrees)',title=f'Lighter pliers: {ok.sum():,} successful placements / 2,400 poses');f.savefig(p/'green_red_3d.png',dpi=180);plt.close(f)
groups=collections.defaultdict(list)
for r in rows:groups[r['location_id']].append(r)
loc=np.array([[rr[0]['spawn']['plot_x'],rr[0]['spawn']['plot_y'],sum(t['success'] for t in rr)] for _,rr in sorted(groups.items())]);assert len(loc)==100 and all(len(rr)==24 for rr in groups.values())
f,axes=plt.subplots(1,2,figsize=(15,7))
for ax in axes:
 ax.add_patch(Rectangle((-.27305,-.1651),.5461,.3302,fill=False,lw=2,color='royalblue'));ax.axvline(0,c='royalblue',ls='--');ax.add_patch(Rectangle((.02,-.15),.23,.25,fill=False,lw=1,color='black',ls=':'));ax.set(xlabel='x, robot-right (m)',ylabel='y, forward (m)',xlim=(-.29,.29),ylim=(-.18,.18),aspect='equal')
axes[0].scatter(loc[:,0],loc[:,1],c=np.where(loc[:,2]>0,'#159447','#d64545'),s=16);axes[0].set_title('Green: ≥1 successful angle; red: 0/24')
sc=axes[1].scatter(loc[:,0],loc[:,1],c=loc[:,2]/24,cmap='RdYlGn',vmin=0,vmax=1,s=18);axes[1].set_title('Fraction of 24 angles with successful placement');f.colorbar(sc,ax=axes[1],label='Success fraction',shrink=.65);f.suptitle('Full blue-tote interior and sampled right-side region');f.tight_layout();f.savefig(p/'xy_success_maps.png',dpi=180);f.savefig(p/'xy_success_maps.pdf');plt.close(f)
summary=json.loads((OUT/'summary.json').read_text());summary.update(locations_with_success=int(np.sum(loc[:,2]>0)),plots=str(p));(OUT/'READY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)

base_rows=[json.loads(l) for l in (ROOT/'outputs/digit_dewalt_100g_2400/attempts.jsonl').read_text().splitlines()]
base_by_id={r['attempt']:r for r in base_rows}
paired=collections.Counter()
for r in rows:
 b=base_by_id[r['paired_2400_attempt']]
 for key in ['plot_x','plot_y','yaw_deg','planner_seed']:assert r['spawn'][key]==b['spawn'][key]
 paired['both_success' if r['success'] and b['success'] else 'bend_only_success' if r['success'] else '40pct_only_success' if b['success'] else 'both_failed']+=1
comparison=dict(paired_poses=len(rows),handle_40pct_successes=sum(r['success'] for r in base_rows),bend_successes=sum(r['success'] for r in rows),paired_outcomes=dict(paired))
(OUT/'paired_comparison.json').write_text(json.dumps(comparison,indent=2));print(json.dumps(comparison),flush=True)
