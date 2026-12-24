"""Summarize the matched four-offset benchmark; never equate IK with task success."""
from pathlib import Path
import json,collections
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'outputs/dex1_offset_comparison';out.mkdir(exist_ok=True)
runs={}
for cm in [4,8,12,14]:
 directory=ROOT/f'outputs/dex1_offset_{cm}cm'
 rows=[json.loads(s) for s in (directory/'attempts.jsonl').read_text().splitlines()]
 protocol=json.loads((directory/'protocol.json').read_text())
 runs[cm]=(rows,protocol)
base=runs[4][0];assert len(base)==100
by_key=lambda rows:{(r['asset_id'],r['seed']):r for r in rows}
b=by_key(base)
summary=[]
for cm,(rows,protocol) in runs.items():
 assert len(rows)==100 and by_key(rows).keys()==b.keys()
 assert protocol['controller_sha256']==runs[4][1]['controller_sha256']
 for key,row in by_key(rows).items():
  expected=np.array(b[key]['spawn']['position'])+[0,-cm/100+.04,0]
  assert np.allclose(expected,row['spawn']['position'],atol=1e-12)
  assert np.allclose(b[key]['spawn']['quaternion_wxyz'],row['spawn']['quaternion_wxyz'],atol=1e-12)
 centers=protocol['tote_centers']
 assert np.isclose(centers['blue'][1]-centers['gray'][1],.6096)
 assert max(abs(v[1])+.3048 for v in centers.values())<=.762
 failures=dict(collections.Counter(r['reason'] for r in rows if not r['success']))
 summary.append({'right_offset_cm':cm,'attempts':len(rows),'successes':sum(r['success'] for r in rows),'pregrasp_passes':sum(r['reason'] not in ['pregrasp_ik_unreachable','source_containment'] for r in rows),'failures':failures,'per_tool':{a:{'successes':sum(r['success'] for r in rows if r['asset_id']==a),'attempts':sum(r['asset_id']==a for r in rows)} for a in sorted({r['asset_id'] for r in rows})}})
report={'comparison_checks':'Same 100 tool/seed pairs, identical spawn orientations, spawn translations equal offset differences, identical controller hash, touching totes fully on table','results':summary,'scope':'End-to-end simulated pick/place from initialized pregrasp; no parked-arm approach; provisional masses; current controller only. Pregrasp passes are NOT successful episodes.'}
(out/'results.json').write_text(json.dumps(report,indent=2))
lines=['# Matched lateral-offset benchmark','', '100 attempts per offset (10 per tool), identical seeds and controller. All failures counted. Positive offsets below mean robot-right; blue remains left of grey, totes touching.','', '| Rightward offset | Successful episodes | Passed pre-grasp planning |','|---|---:|---:|']
for r in summary:lines.append(f"| {r['right_offset_cm']} cm | {r['successes']}/100 | {r['pregrasp_passes']}/100 |")
lines+=['','## Failure counts','']
for r in summary:lines.append(f"- {r['right_offset_cm']} cm: "+', '.join(f'{k}: {v}' for k,v in r['failures'].items()))
lines+=['','## Validation and limitations','',report['comparison_checks']+'.', '',report['scope'], '', 'No evidence of increased end-to-end success unless successful episodes are recorded. Saved scenes and per-attempt logs are in the neighboring dex1_offset_*cm directories.']
(out/'report.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(report,indent=2))
