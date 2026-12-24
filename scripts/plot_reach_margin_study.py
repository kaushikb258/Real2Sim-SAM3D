"""Observed XY outcomes for the reach/boundary-screened 200-episode study."""
from pathlib import Path
import argparse,json,collections,math,ast,re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--run',default='digit_screwdriver_reach_margin_200');a=p.parse_args();out=ROOT/'outputs'/a.run
rows=[json.loads(l) for l in (out/'attempts.jsonl').read_text().splitlines()];schedule=json.loads((out/'schedule.json').read_text());assert len(rows)==len(schedule)==200 and len({r['attempt'] for r in rows})==200
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
def draw(ax,rr,title):
 ax.add_patch(Rectangle((.45-.1651,.1648-.27305),.3302,.5461,fill=False,color='#344054',lw=2,label='Blue tote inner walls'))
 ax.axhline(.1648,color='#667085',ls='--',lw=1)
 ax.add_patch(Rectangle((.45-.1651+.03,.1648-.27305+.03),.3302-.06,.27305-.06,fill=False,color='#1675bf',ls=':',lw=1.5,label='3 cm inset region'))
 for success,color,marker in [(True,'#079455','o'),(False,'#d92d20','x')]:
  pts=np.array([r['spawn']['position'][:2] for r in rr if r['success']==success])
  if len(pts):ax.scatter(*pts.T,c=color,marker=marker,s=36,alpha=.8,label=f"{'Success' if success else 'Failure'} ({len(pts)})")
 n=sum(r['success'] for r in rr);ax.set_title(f'{title}\n{n}/{len(rr)} successes ({n/len(rr):.1%})',weight='bold');ax.set(xlim=(.27,.63),ylim=(-.125,.19),xlabel='Initial object X (m) — farther from robot →',ylabel='Initial object Y (m) — robot-left →');ax.set_aspect('equal');ax.grid(alpha=.15);ax.legend(loc='upper left',fontsize=8)
fig,ax=plt.subplots(figsize=(10,8));draw(ax,rows,'Revised randomized screwdriver study');fig.text(.5,.02,'Full 0–360° yaw range • reach margin + 3 cm whole-tool clearance + motion feasibility\nJacobian and additional joint-margin constraints disabled. Dots show object origin, not handle center.',ha='center',fontsize=10);fig.tight_layout(rect=[0,.07,1,1]);fig.savefig(out/'success_failure_xy.png',dpi=180);fig.savefig(out/'success_failure_xy.pdf');plt.close(fig)
stats=[];fig,axes=plt.subplots(3,4,figsize=(14,10))
for k,ax in enumerate(axes.flat):
 rr=[r for r in rows if r['yaw_bin']==k];n=len(rr);s=sum(r['success'] for r in rr);rate=s/n;z=1.96;center=(rate+z*z/(2*n))/(1+z*z/n);half=z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
 stats.append(dict(bin_start_deg=30*k,bin_end_deg=30*(k+1),attempts=n,successes=s,success_rate=rate,wilson95=[center-half,center+half]));ax.pie([s,n-s],colors=['#079455','#d92d20'],startangle=90,wedgeprops={'edgecolor':'white'},autopct=lambda x:f'{x:.0f}%' if x>=1 else '');ax.set_title(f'{k*30}–{(k+1)*30}°: {s}/{n} ({rate:.1%})')
fig.suptitle('Revised success rate by initial screwdriver angle',weight='bold',fontsize=18);fig.legend(handles=[Patch(color='#079455',label='Success'),Patch(color='#d92d20',label='Failure')],loc='lower center',ncol=2);fig.tight_layout(rect=[0,.05,1,.95]);fig.savefig(out/'success_by_angle_pies.png',dpi=180);fig.savefig(out/'success_by_angle_pies.pdf');plt.close(fig)
reasons=collections.Counter(r['reason'] for r in rows if not r['success']);rejections=collections.Counter()
for r in schedule:rejections.update(r['pickup_workspace']['rejected_proposals'])
recorded_draws=sum(r['pickup_workspace']['proposal_draws'] for r in schedule)
if (out/'screening_errors.jsonl').exists():
 for line in (out/'screening_errors.jsonl').read_text().splitlines():
  error=json.loads(line);match=re.search(r'in (\d+) proposals: (.*)',error['screening_error'])
  if match:recorded_draws+=int(match[1]);rejections.update(ast.literal_eval(match[2]))
summary=dict(episodes=len(rows),successes=sum(r['success'] for r in rows),failures=dict(reasons),proposal_draws=recorded_draws,proposal_count_is_lower_bound=(out/'screening_restart.json').exists(),proposal_rejections=dict(rejections),angle_statistics=stats)
(out/'analysis.json').write_text(json.dumps(summary,indent=2));(out/'angle_statistics.json').write_text(json.dumps(stats,indent=2))
s=summary['successes'];report=f'''# Revised 200-episode screwdriver study

**{s}/200 successes ({s/200:.1%})**.

All 12 yaw bins across 0–360 degrees have 16 or 17 physical attempts. Initial XY and yaw are randomized proposals, then conditioned on the requested constraints. For difficult bins, continuation rounds use a mixture of 80% proposals biased toward the reachable low-X/low-Y side and 20% uniform proposals; yaw proposals still cover the full bin. Later rounds also use 4 mm XY perturbations around accepted same-bin poses, retaining their successful planner seeds; every perturbed pose is re-screened. This is adaptive constrained sampling, not uniform sampling across the tote. Each accepted pose is attempted once; physical failures are not replaced.

Active checks: maximum planned shoulder-to-wrist extension ratio 0.90; minimum whole-tool source-boundary inset 3 cm; vertical descent/lift IK and collision feasibility; collision-checked transit from fixed chest home. Jacobian and additional joint-limit-margin constraints are disabled. Ordinary model joint limits remain in IK. Centered black-handle grasp and strict vertical pickup remain.

## Sampling
At least {summary['proposal_draws']} proposals were screened to select 200 episodes. This count includes completed unsuccessful searches; interrupted searches during screening restarts are not fully counted. Planner seeds vary with proposals and are preserved for physical execution. Screening rejections are not physical episode failures and are recorded separately: {dict(rejections)}.

These selected poses do not establish a success rate for arbitrary placements or guarantee success throughout a rectangular zone.

## Outcomes by angle
| Yaw | Successes / attempts | Rate |
|---|---:|---:|
'''
for r in stats:report+=f"| {r['bin_start_deg']}–{r['bin_end_deg']}° | {r['successes']}/{r['attempts']} | {r['success_rate']:.1%} |\n"
report+=f'\nPhysical failure reasons: {dict(reasons)}.\n\nPlots: success_failure_xy.png, full_blue_tote_xy.png, success_by_angle_pies.png (PDF copies included). XY coordinates refer to initial object origin, not handle center. The plotted inset applies to every mesh vertex, so an object origin inside the box does not itself guarantee clearance.\n\nIndependent audits are saved in fixed_home_handle_audit.json and saved_state_audit.json. pi0.5 training remains paused.\n';(out/'report.md').write_text(report);print(json.dumps(summary,indent=2))
