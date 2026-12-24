"""Pie-chart success fractions by initial yaw; failures stay in denominators."""
from pathlib import Path
import json,argparse,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--run',default='digit_screwdriver_angles_200');a=p.parse_args();out=ROOT/'outputs'/a.run;rows=[json.loads(x) for x in (out/'attempts.jsonl').read_text().splitlines()];schedule=json.loads((out/'schedule.json').read_text());assert len(rows)==len(schedule)==200;assert len({r['attempt'] for r in rows})==200
fig,axes=plt.subplots(3,4,figsize=(14,10),facecolor='white');stats=[];colors=['#008f83','#d8dce3']
for k,ax in enumerate(axes.flat):
 selected=[r for r in rows if r['yaw_bin']==k];n=len(selected);s=sum(r['success'] for r in selected);rate=s/n;z=1.96;center=(rate+z*z/(2*n))/(1+z*z/n);half=z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/(1+z*z/n)
 ax.pie([s,n-s],colors=colors,startangle=90,counterclock=False,wedgeprops={'edgecolor':'white','linewidth':2},autopct=lambda value:f'{value:.0f}%' if value>=1 else '',textprops={'fontsize':11,'weight':'bold'})
 ax.set_title(f'{30*k}–{30*(k+1)}°\n{s}/{n} succeeded · {rate:.1%}',fontsize=12,pad=5);stats.append(dict(bin_start_deg=30*k,bin_end_deg=30*(k+1),attempts=n,successes=s,failures=n-s,success_rate=rate,wilson95=[center-half,center+half]))
success=sum(r['success'] for r in rows);fig.suptitle(f'Screwdriver success by initial angle\n{success}/200 succeeded · fixed home · centered black-handle grasp',fontsize=20,y=.985)
fig.legend(handles=[Patch(color=colors[0],label='Success'),Patch(color=colors[1],label='Failure')],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.035),fontsize=12)
fig.text(.5,.012,'Each pie shows success/failure within its own angle bin. Random XY in the right half of the blue tote; all failures counted.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.07,1,.92));fig.savefig(out/'success_by_angle_pies.png',dpi=180);fig.savefig(out/'success_by_angle_pies.pdf');plt.close(fig)
(out/'angle_statistics.json').write_text(json.dumps(stats,indent=2));best=sorted(stats,key=lambda x:x['success_rate'],reverse=True)
from collections import Counter
report=f'# Fixed-home screwdriver angle study\n\n{success}/200 successes ({success/200:.1%}). All attempts counted.\n\n| Initial yaw | Successes / attempts | Success rate | 95% Wilson interval |\n|---|---:|---:|---:|\n'
for r in stats:report+=f"| {r['bin_start_deg']}–{r['bin_end_deg']}° | {r['successes']}/{r['attempts']} | {r['success_rate']:.1%} | {r['wilson95'][0]:.1%}–{r['wilson95'][1]:.1%} |\n"
report+='\nThese are observed rates from only 16–17 attempts per bin, with randomized XY. They are not proof that angle alone causes a difference. The new fixed-home, full-yaw, full-half-tote test differs from the earlier 70% baseline.\n\nFailure reasons: '+str(dict(Counter(r['reason'] for r in rows if not r['success'])))+'\n\npi0.5 training remains paused.\n';(out/'report.md').write_text(report);print(json.dumps(dict(successes=success,attempts=200,best_observed=best[:3]),indent=2))
