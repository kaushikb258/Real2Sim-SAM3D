from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import plotly.graph_objects as go
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_stanley_wrench_best2_24000'
schedule=json.loads((OUT/'schedule.json').read_text());planned=len(schedule);expected=collections.Counter(s['location_id'] for s in schedule)
rows=[json.loads(l) for l in (OUT/'attempts.jsonl').read_text().splitlines()];assert len(rows)==planned and {r['attempt'] for r in rows}=={s['attempt'] for s in schedule}
p=OUT/'plots';p.mkdir(exist_ok=True)
xyz=np.array([[r['spawn']['plot_x'],r['spawn']['plot_y'],r['spawn']['yaw_deg']] for r in rows]);ok=np.array([r['success'] for r in rows]);clear=np.array([r['reason']=='initial_boundary_clearance' for r in rows]);fig=go.Figure()
for name,mask,color,opacity in [('Failed initial clearance',~ok&clear,'#dc5555',.15),('Other failure',~ok&~clear,'#b82525',.5),('Successful placement',ok,'#139747',1.)]:
 fig.add_trace(go.Scatter3d(x=xyz[mask,0],y=xyz[mask,1],z=xyz[mask,2],mode='markers',name=f'{name} ({mask.sum()})',marker=dict(size=3,color=color,opacity=opacity)))
fig.update_layout(title=f'0.17 kg Stanley wrench (20% → 80%): {planned:,} sampled poses, 40 N nominal setting',scene=dict(xaxis_title='x (m)',yaxis_title='y (m)',zaxis_title='Initial yaw (degrees)',aspectmode='cube'),height=900,updatemenus=[dict(buttons=[dict(label='All outcomes',method='restyle',args=[{'visible':[True,True,True]}]),dict(label='Hide initial clearance failures',method='restyle',args=[{'visible':[False,True,True]}]),dict(label='Successes only',method='restyle',args=[{'visible':[False,False,True]}])])]);fig.write_html(p/'green_red_3d.html',include_plotlyjs=True)
f=plt.figure(figsize=(12,9));ax=f.add_subplot(projection='3d');ax.scatter(*xyz[~ok].T,c='#d64545',s=3,alpha=.12);ax.scatter(*xyz[ok].T,c='#159447',s=10,alpha=.9);ax.set(xlabel='x (m)',ylabel='y (m)',zlabel='Initial yaw (degrees)',title=f'Stanley wrench: {ok.sum():,} successful placements / {planned:,} poses');f.savefig(p/'green_red_3d.png',dpi=180);plt.close(f)
groups=collections.defaultdict(list)
for r in rows:groups[r['location_id']].append(r)
loc=np.array([[rr[0]['spawn']['plot_x'],rr[0]['spawn']['plot_y'],sum(t['success'] for t in rr)] for _,rr in sorted(groups.items())]);assert len(loc)==len(expected) and all(len(rr)==expected[k] for k,rr in groups.items())
f,axes=plt.subplots(1,2,figsize=(15,7))
for ax in axes:
 ax.add_patch(Rectangle((-.27305,-.1651),.5461,.3302,fill=False,lw=2,color='royalblue'));ax.axvline(0,c='royalblue',ls='--');ax.add_patch(Rectangle((.02,-.15),.23,.25,fill=False,lw=1,color='black',ls=':'));ax.set(xlabel='x, robot-right (m)',ylabel='y, forward (m)',xlim=(-.29,.29),ylim=(-.18,.18),aspect='equal')
axes[0].scatter(loc[:,0],loc[:,1],c=np.where(loc[:,2]>0,'#159447','#d64545'),s=16);axes[0].set_title('Green: ≥1 successful angle; red: no successful tested angle')
sc=axes[1].scatter(loc[:,0],loc[:,1],c=loc[:,2]/np.array([expected[k] for k in sorted(groups)]),cmap='RdYlGn',vmin=0,vmax=1,s=18);axes[1].set_title('Success fraction per location (16 or 24 tested angles)');f.colorbar(sc,ax=axes[1],label='Success fraction',shrink=.65);f.suptitle('Wrench: 4,504 completed poses; user-requested early stop\n187 locations × 24 angles; one × 16. Blank areas untested.');f.tight_layout();f.savefig(p/'xy_success_maps.png',dpi=180);f.savefig(p/'xy_success_maps.pdf');plt.close(f)
(OUT/'successful_pose_samples.json').write_text(json.dumps([dict(attempt=r['attempt'],location_id=r['location_id'],plot_x=r['spawn']['plot_x'],plot_y=r['spawn']['plot_y'],yaw_deg=r['spawn']['yaw_deg'],winning_candidate=r['winning_candidate']) for r in rows if r['success']],indent=2));summary=json.loads((OUT/'summary.json').read_text());summary.update(locations_with_success=int(np.sum(loc[:,2]>0)),plots=str(p));(OUT/'READY.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
