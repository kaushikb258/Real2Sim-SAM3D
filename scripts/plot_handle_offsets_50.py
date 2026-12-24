from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_handle_offset_failures_50';rows=[json.loads(l) for l in (OUT/'results.jsonl').read_text().splitlines()];assert len(rows)==50
fig,axes=plt.subplots(1,2,figsize=(13,8))
for ax in axes:
 ax.set(xlim=(.02,.25),ylim=(-.15,.1),xlabel='Robot-right from tote center (m) →',ylabel='Forward from tote center (m) →');ax.set_aspect('equal');ax.grid(alpha=.15)
axes[0].scatter([r['spawn']['plot_x'] for r in rows],[r['spawn']['plot_y'] for r in rows],color='#d92d20',marker='x',s=50,label='Original planning rejection (50)');axes[0].set_title('Original handle-midpoint target');axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.15),frameon=False,fontsize=9)
for label,col,marker,select in [('Still no planning solution','#d92d20','x',lambda r:not any(t['planning']['green'] for t in r['offset_tests'])),('Plan found; pickup not verified','#f59e0b','s',lambda r:any(t['planning']['green'] for t in r['offset_tests']) and not r['pickup_recovered']),('Verified pickup recovered','#079455','o',lambda r:r['pickup_recovered'])]:
 rr=[r for r in rows if select(r)]
 if rr:axes[1].scatter([r['spawn']['plot_x'] for r in rr],[r['spawn']['plot_y'] for r in rr],c=col,marker=marker,s=55,label=f'{label} ({len(rr)})')
axes[1].set_title('Same starts; grasp shifted ±5 or ±10 mm');axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.15),frameon=False,fontsize=9);fig.suptitle('Can a small shift along the black handle recover rejected pickups?',weight='bold',fontsize=15);fig.text(.5,.025,'Object position/yaw, planner seed, vertical descent, home pose, reach and clearance limits are unchanged.\nEach source pose gets up to four offset tests; stop at first full-task success. All tested failures are retained.',ha='center',fontsize=10);fig.subplots_adjust(bottom=.27,top=.87,wspace=.27)
for ext in ['png','pdf']:fig.savefig(OUT/f'handle_offset_recovery_scatter.{ext}',dpi=180)
summary=json.loads((OUT/'complete.json').read_text());offsets=[]
for r in rows:
 for t in r['offset_tests']:
  if t['pickup_verified']:offsets.append(dict(source_attempt=r['source_attempt'],offset_mm=1000*t['offset_m'],full_success=t['physical']['success'],physical_reason=t['physical']['reason']))
summary['recovered_offset_details']=offsets;(OUT/'analysis.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
report=f'''# Handle-axis offset diagnostic

Selected 50 unchanged start poses uniformly from the 129 clearance-valid planning rejections in the fresh uniform-1000 study. The original midpoint target was replayed with identical pose and seed, reproducing {summary['baseline_rejections']} rejections.

For each selected pose, target shifts of 5 mm and 10 mm along either direction of the tool-local long axis were tried. Near offsets first, with initial sign alternating by attempt parity. Testing stops at the first full-task success; every previous failure is retained. Targets remain in the central black handle (local X 0.038–0.058 m); the original force-bearing handle-contact bounds 0.025–0.073 m are unchanged.

Across {summary['offset_tests']} offset tests, {summary['planning_recoveries']} of the 50 source poses gained a planning solution, {summary['pickup_recoveries']} gained a physically verified pickup, and {summary['full_task_recoveries']} completed pick-and-place. There were {summary['physical_executions']} physical executions. These are unique-source-pose recovery counts, not per-offset success rates.

The refined planner uses 600 iterations, 48 initial configurations per vertical orientation and 5 mm descent/lift waypoints. Same scene, fixed body and chest home, vertical slow final descent, reach and clearance constraints. Extra dexterity rejection remains disabled. No training started.

## Verified recovery offsets
'''
for r in offsets:report+=f"- Source attempt {r['source_attempt']}: {r['offset_mm']:+.0f} mm; physical outcome `{r['physical_reason']}`.\n"
(OUT/'report.md').write_text(report)
