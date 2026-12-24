"""Audit the paired schedule and plot observed outcomes, without interpolating boundaries."""
from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import plotly.graph_objects as go
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_other_tools_2000'
def main():
 rows=[json.loads(l) for l in (OUT/'attempts.jsonl').read_text().splitlines()];p=json.loads((OUT/'protocol.json').read_text());schedule=json.loads((OUT/'schedule.json').read_text());ids=p['assets'];assert len(rows)==18000 and len({(r['asset_id'],r['attempt']) for r in rows})==18000
 names={aid:json.loads((ROOT/'assets'/aid/'asset.json').read_text())['name'] for aid in ids};group={aid:sorted([r for r in rows if r['asset_id']==aid],key=lambda r:r['attempt']) for aid in ids}
 successful_audits=0
 for aid,rr in group.items():
  assert len(rr)==2000
  for r in rr:
   s=schedule[r['attempt']]
   for k in ['attempt','seed','planner_seed','plot_x','plot_y','yaw_deg']:assert r['spawn'][k]==s[k]
   cs=r['candidate_results'];assert len(cs)==(2 if r['retry_used'] else 1)
   assert r['success']==any(c['success'] for c in cs) and r['first_success']==cs[0]['success']
   for c in cs:
    assert c['spawn']==r['spawn']
    if c['success']:assert c['audit']['passed'];successful_audits+=1
 audit=dict(passed=True,paired_uniform_starts_per_object=2000,objects=9,unique_object_pose_pairs=18000,successful_trajectories_checked=successful_audits,scope='Schedule and reset-pose identity audited here; physical success trajectories checked by forward kinematics during execution.')
 (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
 summary=json.loads((OUT/'complete.json').read_text());stats=summary['objects'];ranking=sorted(ids,key=lambda aid:stats[aid]['full_successes'],reverse=True)
 fig,axs=plt.subplots(3,3,figsize=(17,14),sharex=True,sharey=True)
 for ax,aid in zip(axs.flat,ids):
  rr=group[aid];x=np.array([r['spawn']['plot_x'] for r in rr]);y=np.array([r['spawn']['plot_y'] for r in rr]);success=np.array([r['success'] for r in rr]);retry=np.array([r['retry_recovered'] for r in rr]);failure=~success
  ax.add_patch(Rectangle((-.27305,-.1651),.5461,.3302,fill=False,color='navy',lw=1.5));ax.axvline(0,color='navy',lw=.7)
  ax.add_patch(Rectangle((.02,-.15),.23,.25,fill=False,color='black',ls='--',lw=.8))
  ax.scatter(x[failure],y[failure],c='#d94a46',s=7,alpha=.32,label='Failed sampled pose',rasterized=True);ax.scatter(x[success&~retry],y[success&~retry],c='#159447',s=12,alpha=.85,label='First grasp success',rasterized=True);ax.scatter(x[retry],y[retry],c='#83d630',s=16,edgecolors='darkgreen',linewidths=.25,label='Other handle recovered',rasterized=True)
  st=stats[aid];ax.set_title(f"{aid}\n{st['full_successes']}/2000 full successes ({st['full_successes']/20:.1f}%)",fontsize=10);ax.set_xlim(-.29,.29);ax.set_ylim(-.18,.18);ax.set_aspect('equal');ax.grid(alpha=.15)
 for ax in axs[-1]:ax.set_xlabel('x: robot-right from blue tote center (m)')
 for ax in axs[:,0]:ax.set_ylabel('y: forward from blue tote center (m)')
 axs[0,0].legend(loc='upper left',fontsize=6);fig.suptitle('Nine tools: 2,000 uniform (x, y, angle) poses each\nFull blue tote interior shown; right-half sampling. Each point has its own random angle.',fontsize=15);fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(OUT/'all_tools_success_scatter.png',dpi=180);fig.savefig(OUT/'all_tools_success_scatter.pdf');plt.close(fig)
 fig,ax=plt.subplots(figsize=(13,7));xx=np.arange(len(ranking));first=np.array([stats[a]['first_successes']/20 for a in ranking]);recover=np.array([stats[a]['retry_recoveries']/20 for a in ranking]);ax.barh(xx,first,color='#159447',label='First attempt');ax.barh(xx,recover,left=first,color='#83d630',label='Recovered on other handle');ax.set_yticks(xx,[names[a] for a in ranking],fontsize=9);ax.invert_yaxis();ax.set_xlabel('Full pick-and-place success / all 2,000 sampled starts (%)');ax.legend();ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(OUT/'success_rate_ranking.png',dpi=160);plt.close(fig)
 plot=go.Figure();buttons=[]
 for i,aid in enumerate(ids):
  rr=group[aid]
  for category,color in [('failure','#d94a46'),('first','#159447'),('retry','#83d630')]:
   pts=[r for r in rr if (not r['success'] if category=='failure' else r['first_success'] if category=='first' else r['retry_recovered'])]
   plot.add_trace(go.Scatter3d(x=[r['spawn']['plot_x'] for r in pts],y=[r['spawn']['plot_y'] for r in pts],z=[r['spawn']['yaw_deg'] for r in pts],text=[f"trial {r['attempt']}: {r['reason']}" for r in pts],mode='markers',marker=dict(size=3 if category!='failure' else 2,color=color,opacity=.9 if category!='failure' else .25),name=category,visible=i==0))
  buttons.append(dict(label=aid,method='update',args=[{'visible':[j//3==i for j in range(27)]},{'title':names[aid]+': observed (x, y, initial angle) outcomes'}]))
 plot.update_layout(title=names[ids[0]]+': observed (x, y, initial angle) outcomes',updatemenus=[dict(buttons=buttons,x=0,y=1.12)],scene=dict(xaxis_title='x (m)',yaxis_title='y (m)',zaxis_title='Initial angle (degrees)',xaxis=dict(range=[.02,.25]),yaxis=dict(range=[-.15,.1]),zaxis=dict(range=[0,360])),height=850)
 plot.write_html(OUT/'all_tools_xy_angle_3d.html',include_plotlyjs=True)
 lines=['# Nine-tool 2,000-pose comparison','','Each tool uses the same 2,000 IID uniform initial poses: x 0.02–0.25 m, y −0.15–0.10 m, yaw 0–360°. All clearance and planning failures remain in the denominator. Two-handle retries reset the same initial pose and use the same planner seed.','','| Tool | First success | Retry recovery | Total full success | Verified pickup | Physical attempts |','|---|---:|---:|---:|---:|---:|']
 for aid in ranking:
  s=stats[aid];lines.append(f"| {names[aid]} | {s['first_successes']} | {s['retry_recoveries']} | {s['full_successes']}/2000 ({s['full_successes']/20:.1f}%) | {s['verified_pickups']} | {s['physical_episodes']} |")
 lines+=['','The plots show observed samples, not a proven continuous boundary. A red point can succeed at a different angle; 2,000 samples per object are a screening study, substantially sparser than the screwdriver’s 24,000-trial study. Objects with larger footprints may lose more starts to the fixed whole-object 3 cm clearance rule. Ranking therefore measures this complete task and sampling policy, not gripper ability alone.','','All masses and physical COMs remain provisional. Grasp targets use the model COM and real cross-sections; two-handle targets are constrained to separated handle sections. The model retains the previous minimum TCP-floor clearance and friction settings. No pi0.5 training was started.','','## Failure reasons','']
 for aid in ranking:lines.extend([f"### {names[aid]}",json.dumps(stats[aid]['reasons'],sort_keys=True),''])
 (OUT/'report.md').write_text('\n'.join(lines));(OUT/'READY.json').write_text(json.dumps(dict(status='complete_and_audited',summary='complete.json',report='report.md',scatter='all_tools_success_scatter.png',interactive='all_tools_xy_angle_3d.html',ranking=ranking),indent=2));print(json.dumps(audit))
if __name__=='__main__':main()
