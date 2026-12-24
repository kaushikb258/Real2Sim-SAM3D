from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_clearance_angle_retries_100'
rows=[json.loads(s) for s in (OUT/'results.jsonl').read_text().splitlines()];assert len(rows)==100
summary=json.loads((OUT/'complete.json').read_text())
summary['geometry_feasible_but_not_recovered']=sum(bool(r['geometry_valid_angles_1deg']) and not r['full_success_recovered'] for r in rows)
summary['no_geometry_fit_on_1deg_grid']=sum(not r['geometry_valid_angles_1deg'] for r in rows)
summary['no_fit_15deg_but_fit_1deg']=sum(not r['geometry_valid_angles_15deg'] and bool(r['geometry_valid_angles_1deg']) for r in rows)
summary['angle_trial_failure_reasons']=dict(collections.Counter(t['reason'] for r in rows for t in r['tests'] if not t['success']))
recovered=[]
for r in rows:
 success=next((t for t in r['tests'] if t['success']),None)
 if success:recovered.append({'source_attempt':r['source_attempt'],'plot_x':r['original_spawn']['plot_x'],'plot_y':r['original_spawn']['plot_y'],'original_yaw_deg':r['original_spawn']['yaw_deg'],'successful_yaw_deg':success['spawn']['yaw_deg'],'angular_change_deg':float(abs((success['spawn']['yaw_deg']-r['original_spawn']['yaw_deg']+180)%360-180)),'angle_trials':len(r['tests'])})
summary['median_abs_angle_change_recovered_deg']=float(np.median([r['angular_change_deg'] for r in recovered])) if recovered else None
(OUT/'analysis.json').write_text(json.dumps(summary,indent=2));(OUT/'recovered_locations.json').write_text(json.dumps(recovered,indent=2))
fig,axes=plt.subplots(1,2,figsize=(15,8))
for ax in axes:
 ax.add_patch(Rectangle((0,-.1651),.27305,.3302,fill=False,edgecolor='#175cd3',lw=2));ax.add_patch(Rectangle((.03,-.1351),.21305,.2702,fill=False,edgecolor='#667085',ls=':',lw=1));ax.set(xlim=(0,.28),ylim=(-.17,.17),xlabel='Robot-right from blue-tote center (m)',ylabel='Forward from blue-tote center (m)');ax.set_aspect('equal');ax.grid(alpha=.12)
axes[0].scatter([r['original_spawn']['plot_x'] for r in rows],[r['original_spawn']['plot_y'] for r in rows],c='#98a2b3',s=38,label='Original clearance rejection: 100');axes[0].set_title('Original angle: all 100 rejected');axes[0].legend(loc='upper left',fontsize=9)
groups=[('No geometry-valid angle on 1° grid','#98a2b3','x',lambda r:not r['geometry_valid_angles_1deg']),('Alternative angle fits, no full success','#d92d20','x',lambda r:bool(r['geometry_valid_angles_1deg']) and not r['full_success_recovered']),('Recovered full pick-and-place','#079455','o',lambda r:r['full_success_recovered'])]
for label,color,marker,test in groups:
 rr=[r for r in rows if test(r)]
 if rr:axes[1].scatter([r['original_spawn']['plot_x'] for r in rr],[r['original_spawn']['plot_y'] for r in rr],c=color,s=42,marker=marker,label=f'{label}: {len(rr)}')
axes[1].set_title('Same XY, alternative orientations');axes[1].legend(loc='upper left',fontsize=8)
fig.suptitle('Can changing screwdriver angle recover a clearance-rejected location?',weight='bold',fontsize=15);fig.text(.5,.025,'100 randomly selected clearance rejections; same XY, lean, home, planner seeds and clearance rules.\n15° yaw grid plus 1° follow-up for four narrow-fit cases; stop at first full success. Dotted line is the 3 cm inset, not a tool-center boundary.',ha='center',fontsize=10);fig.tight_layout(rect=[0,.09,1,.94]);fig.savefig(OUT/'angle_recovery_scatter.png',dpi=180);fig.savefig(OUT/'angle_recovery_scatter.pdf');plt.close(fig)
(OUT/'report.md').write_text(f'''# Angle-only recovery of 100 clearance rejections

Randomly selected 100 of the leaned 1,000-start study's 840 clearance rejections, without selecting for recoverability. Each selected XY, height and planner seed stayed fixed. Alternative yaw angles on the 0,15,...,345-degree grid were tried in order of smallest change from the original yaw; testing stopped at the first full physical pick-and-place success. All other scene, grasp and planner constraints stayed unchanged.

{summary['full_success_recoveries']} of 100 locations recovered a full pick-and-place, and {summary['pickup_recoveries']} recovered a verified pickup. {summary['locations_with_geometry_valid_15deg_angle']} had at least one angle satisfying initial geometry clearance on the 15-degree grid. {summary['no_geometry_fit_on_1deg_grid']} had no valid geometry angle even on a separate 1-degree grid; this is a sampled diagnostic, not a mathematical proof for continuous yaw. {summary['no_fit_15deg_but_fit_1deg']} had a finer-grid-only fit, and all four received additional IK/physics tests at their valid 1-degree angles. One additional location recovered through this follow-up.

{summary['angle_trials']} angle trials were retained, including clearance rejects; {summary['physical_executions']} reached physical execution. This is an angle-search recovery rate per selected location, not a single-attempt policy success rate. Unrecovered XY points are not automatically unreachable: failures may arise from geometry, planning or grasp physics.

See angle_recovery_scatter.png/pdf, recovered_locations.json, analysis.json, protocol.json and per-trial result/trajectory files. No training started.
''');print(json.dumps(summary,indent=2))
