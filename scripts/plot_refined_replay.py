from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_refined_matched_replay';rows=[json.loads(l) for l in (OUT/'results.jsonl').read_text().splitlines()]
fig,axes=plt.subplots(1,2,figsize=(15,7))
for ax in axes:
 ax.add_patch(Rectangle((-.27305,-.1651),.5461,.3302,fill=False,edgecolor='#175cd3',lw=2));ax.axvline(0,color='#667085',ls='--',lw=1);ax.set(xlim=(-.29,.29),ylim=(-.18,.18),xlabel='Robot-right from tote center (m) →',ylabel='Forward from tote center (m) →');ax.set_aspect('equal');ax.text(-.14,.02,'Left half\nnot sampled',ha='center',color='#667085');ax.grid(alpha=.12)
pts=np.array([r['spawn']['position'][:2] for r in rows]);axes[0].scatter(.1648-pts[:,1],pts[:,0]-.45,color='#d92d20',marker='x',s=55,label=f'Planning rejected ({len(rows)})');axes[0].set_title('Original planner — same 23 poses');axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.18),frameon=False)
for name,select,col,marker in [('Still rejected',lambda r:not r['new_screen']['green'],'#d92d20','x'),('Plan found, physical failure',lambda r:r['physical'] and not r['physical']['success'],'#f59e0b','s'),('Verified physical success',lambda r:r['physical'] and r['physical']['success'],'#079455','o')]:
 rr=[r for r in rows if select(r)]
 if rr:
  pts=np.array([r['spawn']['position'][:2] for r in rr]);axes[1].scatter(.1648-pts[:,1],pts[:,0]-.45,c=col,marker=marker,s=65,label=f'{name} ({len(rr)})',zorder=5)
  if marker=='o':
   for r in rr:axes[1].annotate(f"Attempt {r['attempt']}",(.1648-r['spawn']['position'][1],r['spawn']['position'][0]-.45),xytext=(12,15),textcoords='offset points',arrowprops={'arrowstyle':'-','color':'#079455'})
axes[1].set_title('Refined planner — identical XY, yaw and seed');axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.18),frameon=False)
fig.suptitle('Can the revised planner recover previously rejected pickups?',fontsize=17,weight='bold');fig.text(.5,.025,'23 earlier rejections selected by failure category, before replay. Scene, home, grasp and constraints unchanged.\nRecovered candidates execute once in physics; no physical failure is replaced. This is a diagnostic sample, not a workspace success-rate estimate.',ha='center',fontsize=10);fig.subplots_adjust(bottom=.25,top=.86,wspace=.25)
for ext in ['png','pdf']:fig.savefig(OUT/f'matched_pose_scatter.{ext}',dpi=180)
recovered=[r for r in rows if r['new_screen']['green'] and not r['old_screen']['green']]
report='# Matched-pose planner diagnostic\n\nReplayed 23 earlier screening failures from the retained 400-attempt study. Each used its original position, orientation and first planner seed. Original screening rejected all 23 again. Refined screening accepted one; it then completed a physical pick-and-place. The other 22 remained rejected.\n\nThe refined search uses up to 300 IK iterations, 24 starting configurations per vertical orientation, and checks the descent/lift, extension and home route for each candidate before accepting it. The scene, black-handle target, fixed home, vertical orientation, clearance and reach thresholds were unchanged. No dexterity rejection gate was added.\n\n'
for r in recovered:report+=f"Recovered attempt {r['attempt']}: original reason `{r['old_screen']['reason']}`; XY {r['spawn']['position'][:2]}, yaw {r['spawn']['yaw_deg']:.2f} degrees. Refined candidate search evaluated {r['new_screen']['candidates_evaluated']} candidates. Physical outcome: `{r['physical']['reason']}`.\n\n"
report+='The independent saved-state audit is in saved_state_audit.json. The comparison demonstrates a missed feasible solution, but does not establish that all remaining rejections are true geometric impossibilities. Source sample was chosen by category and attempt ID, not randomly from the entire workspace.\n';(OUT/'report.md').write_text(report)
print(OUT/'matched_pose_scatter.png')
