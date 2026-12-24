import json,collections
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'outputs/digit_dewalt_light_014kg';rows=[json.loads(l) for l in (p/'attempts.jsonl').read_text().splitlines()];assert len(rows)==13
for r in rows:
 assert abs(r['mass_kg']-.14)<1e-10 and r['nominal_force_setting_N']==40
 if r['success']:assert r['audit']['passed']
reasons=dict(collections.Counter(r['reason'] for r in rows));n=sum(r['success'] for r in rows);pickups=sum(r['pickup_verified'] for r in rows)
text=f'''# Lighter DeWalt comparison

Mass: 0.14 kg, versus 0.45 kg baseline. Inertia scaled by 0.311111; shape and COM preserved. Nominal grip setting remains 40 N. Same 13 case/handle pairs, motion, friction and planning settings.

- Verified pickups: {pickups}/13.
- Full placements: {n}/13 (baseline: 0/13).
- Outcomes: {json.dumps(reasons)}.

This is a hypothetical uniform mass/inertia reduction, not a verified metal replacement. Results concern the selected baseline pickup cases. Live per-finger force and relative tool motion are saved per case in force_trace.npz and result.json.
'''
(p/'report.md').write_text(text);(p/'READY.json').write_text(json.dumps(dict(status='complete',tests=13,pickups=pickups,successes=n,report='report.md'),indent=2));print(text)
