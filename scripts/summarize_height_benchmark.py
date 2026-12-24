"""Compare matched table-height trials; preserve failures and provenance."""
from pathlib import Path
import json,collections
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/dex1_height_comparison';out.mkdir(exist_ok=True)
runs={}
for cm in [0,5,10]:
 directory=ROOT/f'outputs/dex1_height_plus{cm}cm'
 rows=[json.loads(s) for s in (directory/'attempts.jsonl').read_text().splitlines()]
 protocol=json.loads((directory/'protocol.json').read_text());runs[cm]=(rows,protocol)
keyed=lambda rows:{(r['asset_id'],r['seed']):r for r in rows}
base=keyed(runs[0][0]);summary=[]
for cm,(rows,protocol) in runs.items():
 assert len(rows)==100 and keyed(rows).keys()==base.keys()
 assert protocol['controller_sha256']==runs[0][1]['controller_sha256']
 assert protocol['offset_y_m']==-.14
 for key,row in keyed(rows).items():
  assert np.allclose(np.array(base[key]['spawn']['position'])+[0,0,cm/100],row['spawn']['position'],atol=1e-12)
  assert np.allclose(base[key]['spawn']['quaternion_wxyz'],row['spawn']['quaternion_wxyz'],atol=1e-12)
 summary.append({'table_rise_cm':cm,'table_height_cm':100*protocol['table_top_m'],'attempts':len(rows),'successes':sum(r['success'] for r in rows),'pregrasp_passes':sum(r['reason'] not in ['pregrasp_ik_unreachable','source_containment'] for r in rows),'failures':dict(collections.Counter(r['reason'] for r in rows if not r['success'])),'per_tool':{a:{'successes':sum(r['success'] for r in rows if r['asset_id']==a),'attempts':sum(r['asset_id']==a for r in rows)} for a in sorted({r['asset_id'] for r in rows})}})
previous=keyed([json.loads(s) for s in (ROOT/'outputs/dex1_offset_14cm/attempts.jsonl').read_text().splitlines()])
baseline_matches=all(base[k]['reason']==previous[k]['reason'] and base[k]['success']==previous[k]['success'] for k in base)
report={'results':summary,'matched_conditions':'Same 100 asset/seed pairs, spawn XY and rotations; only vertical translation changes. Same controller hash, fixed 14 cm robot-right offset, touching totes. All relative heights and clearances translated equally.','baseline_matches_previous_offset_run':baseline_matches,'limitations':'Current controller; initialization at pregrasp rather than a parked-arm path; mostly provisional masses. IK rejection does not prove mathematical unreachability. Initial robot/object settling is part of each attempt.'}
(out/'results.json').write_text(json.dumps(report,indent=2))
lines=['# Table height comparison','',report['matched_conditions'],'','| Tabletop height | Increase | Pre-grasp passes | Successful episodes |','|---|---:|---:|---:|']
for r in summary:lines.append(f"| {r['table_height_cm']:.1f} cm | +{r['table_rise_cm']} cm | {r['pregrasp_passes']}/100 | {r['successes']}/100 |")
lines+=['','## Failures','']
for r in summary:lines.append(f"- +{r['table_rise_cm']} cm: "+', '.join(f'{k}: {v}' for k,v in r['failures'].items()))
lines+=['',f'Baseline outcomes reproduce prior 14 cm offset run: {baseline_matches}.','',report['limitations'],'','Raised configurations are saved under outputs/dex1_height_plus5cm/scenes/ and outputs/dex1_height_plus10cm/scenes/. These scenes contain full collision geometry; Gaussian visual bindings must translate by the same table rise if rendered.']
(out/'report.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(report,indent=2))
