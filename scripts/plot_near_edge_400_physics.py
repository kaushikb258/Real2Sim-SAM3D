from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.colors import ListedColormap,BoundaryNorm
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_near_edge_400_physics';SOURCE=ROOT/'outputs/digit_pickup_refined_near_edge_5mm'
rows=[json.loads(l) for l in (OUT/'attempts.jsonl').read_text().splitlines()];assert len(rows)==400 and len({r['attempt'] for r in rows})==400
maps=[json.loads(l) for l in (SOURCE/'map.jsonl').read_text().splitlines()];p=json.loads((SOURCE/'protocol.json').read_text());xe=np.array(p['x_edges']);ye=np.array(p['y_edges']);z=np.zeros((len(xe)-1,len(ye)-1));mg=collections.defaultdict(list)
for r in maps:mg[r['ix'],r['iy']].append(r)
for (i,j),rr in mg.items():z[i,j]=0 if all(r['reason']=='boundary_clearance' for r in rr) else 2 if any(r['green'] for r in rr) else 1
fig,axes=plt.subplots(1,2,figsize=(16,7))
for ax in axes:
 ax.set(xlim=(.02,.27305),ylim=(-.1651,-.045),xlabel='Robot-right from tote center (m) →',ylabel='Forward from tote center (m) →');ax.set_aspect('equal');ax.axhline(-.05,color='#667085',ls='--',lw=1);ax.grid(alpha=.15)
axes[0].pcolormesh(.1648-ye[::-1],xe-.45,z[:,::-1],cmap=ListedColormap(['#d0d5dd','#ee8888','#56b870']),norm=BoundaryNorm([-.5,.5,1.5,2.5],3),shading='flat',edgecolors='white',linewidth=.12);axes[0].set_title('Refined planning boundary: 5 mm grid')
axes[0].legend(handles=[Patch(color=c,label=l) for c,l in [('#d0d5dd','No tested yaw fits clearance'),('#ee8888','No feasible tested yaw'),('#56b870','At least one feasible yaw')]],loc='upper center',bbox_to_anchor=(.5,-.25),frameon=False,fontsize=9)
groups=collections.defaultdict(list)
for r in rows:
 r['pickup_verified']=bool(r.get('handle_grasp_established') and r.get('hold_fraction',0)>=.8 and any(s['stage']=='hold' for s in r.get('stages',[])))
 groups[tuple(r['source_cell'])].append(r)
for label,col,selector in [('All tested pickups verified','#079455',lambda n,k:n==k),('Mixed pickup outcomes','#f59e0b',lambda n,k:0<n<k),('No tested pickup verified','#d92d20',lambda n,k:n==0)]:
 chosen=[rr for rr in groups.values() if selector(sum(r['pickup_verified'] for r in rr),len(rr))]
 if chosen:
  axes[1].scatter([.1648-rr[0]['spawn']['position'][1] for rr in chosen],[rr[0]['spawn']['position'][0]-.45 for rr in chosen],s=[25+5*len(rr) for rr in chosen],c=col,label=f'{label} ({len(chosen)} cells)',edgecolor='white',linewidth=.4)
axes[1].set_title('400 physical episodes: pickup outcomes by XY');axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.25),frameon=False,fontsize=9)
fig.suptitle('Lower strip: plot X ≥ 0.02 m, plot Y < −0.05 m',fontsize=17,weight='bold');fig.text(.5,.035,'Pickup verified = black-handle grasp plus suspended hold. Later transfer/placement failures are recorded separately.\nPhysical episodes sample planning-feasible cells; gray/red planning cells are not counted as physical episodes. Dot size reflects trials per cell.',ha='center',fontsize=10);fig.subplots_adjust(bottom=.31,top=.86,wspace=.25)
for ext in ['png','pdf']:fig.savefig(OUT/f'near_edge_boundary_and_400_pickups.{ext}',dpi=180)
summary=dict(episodes=len(rows),distinct_xy_cells=len(groups),pickup_verified=sum(r['pickup_verified'] for r in rows),full_task_successes=sum(r['success'] for r in rows),all_start_in_requested_region=all(.1648-r['spawn']['position'][1]>=.02 and r['spawn']['position'][0]-.45<-.05 for r in rows),full_task_failure_reasons=dict(collections.Counter(r['reason'] for r in rows if not r['success'])),pickup_failure_reasons=dict(collections.Counter(r['reason'] for r in rows if not r['pickup_verified'])))
assert summary['all_start_in_requested_region'];(OUT/'analysis.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
report=f"# Near-edge physical pickup validation\\n\\n{summary['episodes']} actual physics episodes across {summary['distinct_xy_cells']} distinct XY cells; all start with plot X >=0.02 m and plot Y <-0.05 m. {summary['pickup_verified']} established a central black-handle grasp and suspended hold; {summary['full_task_successes']} completed the full transfer and placement.\\n\\nPositions/orientations were selected round-robin over refined planning-feasible cells, without duplicate XY/yaw combinations or replacement of physical failures. Planning rejections were not counted as episodes. Fixed chest home, vertical descent, slow final approach, reach and clearance limits retained. No dexterity rejection. No training.\\n\\nThe plot focuses on pickup, not subsequent transfer/placement. A green physical cell means every tested orientation there achieved verified pickup; other orientations and sub-cell positions remain unverified. Gray areas in the planning map violate whole-tool clearance for every tested yaw. Red planning cells mean no solution was found by this planner.\\n"
(OUT/'report.md').write_text(report.replace('\\n','\n'))
