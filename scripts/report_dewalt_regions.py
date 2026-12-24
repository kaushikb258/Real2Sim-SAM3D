from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_dewalt_region_screen';AID='dewalt_dwht82821'
rows=[json.loads(l) for l in (OUT/'attempts.jsonl').read_text().splitlines()];assert len(rows)==104 and len({(r['attempt'],r['candidate_index']) for r in rows})==104
p=json.loads((OUT/'protocol.json').read_text());ann=json.loads((OUT/'grasp_annotations.json').read_text())[AID]['candidates'];pose_ids=p['pose_ids'];table=[];matrix=np.zeros((13,8))
for ci,c in enumerate(ann):
 rr=[r for r in rows if r['candidate_index']==ci];assert len(rr)==8
 row=dict(region=c['label'],trials=8,physical=sum(r['motion_started'] for r in rr),grasp_established=sum(bool(r.get('handle_grasp_established')) for r in rr),pickup=sum(r['pickup_verified'] for r in rr),success=sum(r['success'] for r in rr),reasons=dict(collections.Counter(r['reason'] for r in rr)));table.append(row)
 for r in rr:
  matrix[ci,pose_ids.index(r['attempt'])]=4 if r['success'] else 3 if r['pickup_verified'] else 2 if r.get('handle_grasp_established') else 1 if r['motion_started'] else 0
  if r['success']:assert r['audit']['passed']
colors=['#b5b5b5','#d94a46','#e4ab31','#51a5cf','#159447'];cmap=ListedColormap(colors);norm=BoundaryNorm(np.arange(-.5,5),5)
f,ax=plt.subplots(figsize=(12,9));im=ax.imshow(matrix,cmap=cmap,norm=norm,aspect='auto');ax.set_xticks(range(8),[str(i) for i in pose_ids]);ax.set_yticks(range(13),[c['label'] for c in ann]);ax.set_xlabel('Fixed initial pose ID');ax.set_title('DeWalt grasp-region comparison — 8 identical poses per region');bar=f.colorbar(im,ax=ax,ticks=range(5),shrink=.65);bar.ax.set_yticklabels(['Planning rejected','Physical failure','Grip established','Cleared-rim pickup','Full placement']);f.tight_layout();f.savefig(OUT/'region_outcomes.png',dpi=170);f.savefig(OUT/'region_outcomes.pdf');plt.close(f)
lines=['# DeWalt grasp-region screening','','Eight fixed clearance-valid poses per region; these are paired diagnostic rates, not uniform-population estimates.','','| Region | Physical attempts | Grip established | Cleared-rim pickup | Full placement |','|---|---:|---:|---:|---:|']
for r in sorted(table,key=lambda r:(r['success'],r['pickup'],r['grasp_established']),reverse=True):lines.append(f"| {r['region']} | {r['physical']}/8 | {r['grasp_established']}/8 | {r['pickup']}/8 | {r['success']}/8 |")
lines+=['','All regions use the same poses, home, vertical descent, physics and refined planner. Openings fit local geometry. TCP floor clearance accounts for the lowest fingertip across closure; lift/transfer/retreat height is 1.12 m for all regions. The jaw ROI permits the complete outer head; handle ROIs permit only the selected handle region. No attachments or disabled contacts. No training started.','','A successful full task requires release and stable placement in the gray tote. A grip alone does not imply adequate tote-rim clearance. Larger follow-up sampling is needed before ranking general reliability.']
(OUT/'report.md').write_text('\n'.join(lines));(OUT/'region_results.json').write_text(json.dumps(table,indent=2));(OUT/'READY.json').write_text(json.dumps(dict(status='complete_and_audited',tests=104,successes=sum(r['success'] for r in rows),report='report.md',plot='region_outcomes.png'),indent=2));print('\n'.join(lines))
