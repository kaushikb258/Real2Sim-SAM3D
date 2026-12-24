from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/digit_dewalt_force_sweep';rows=[json.loads(l) for l in (OUT/'attempts.jsonl').read_text().splitlines()];assert len(rows)==52 and len({(r['nominal_force_setting_N'],r['attempt'],r['candidate_index']) for r in rows})==52
original=[json.loads(l) for l in (ROOT/'outputs/digit_dewalt_region_screen/attempts.jsonl').read_text().splitlines()];baseline={(r['attempt'],r['candidate_index']):r for r in original};comparison=[]
for r in rows:
 if r['success']:assert r['audit']['passed']
 if r['nominal_force_setting_N']==40:
  old=baseline[r['attempt'],r['candidate_index']];comparison.append(dict(attempt=r['attempt'],candidate=r['candidate_index'],matched=all(old.get(k)==r.get(k) for k in ['reason','success','pickup_verified'])))
summary=[]
for force in [40,60,80,100]:
 rr=[r for r in rows if r['nominal_force_setting_N']==force];assert len(rr)==13
 hold=[r['force_measurements']['hold']['total_normal_mean_N'] for r in rr if 'hold' in r['force_measurements']];transfer=[r['force_measurements']['transfer']['total_normal_mean_N'] for r in rr if 'transfer' in r['force_measurements']];slip=[r['force_measurements']['relative_tool_motion_after_hold']['max_translation_m']*1000 for r in rr if 'relative_tool_motion_after_hold' in r['force_measurements']]
 summary.append(dict(nominal_force_N=force,trials=13,pickups=sum(r['pickup_verified'] for r in rr),successes=sum(r['success'] for r in rr),mean_hold_contact_N=float(np.mean(hold)) if hold else None,mean_transfer_contact_N=float(np.mean(transfer)) if transfer else None,median_max_relative_translation_mm=float(np.median(slip)) if slip else None,reasons=dict(collections.Counter(r['reason'] for r in rr)),hold_values=hold))
f,axes=plt.subplots(1,2,figsize=(12,5));xs=np.arange(4);axes[0].bar(xs-.18,[s['pickups'] for s in summary],width=.36,label='Verified pickup');axes[0].bar(xs+.18,[s['successes'] for s in summary],width=.36,label='Full placement',color='#159447');axes[0].set_xticks(xs,[str(s['nominal_force_N']) for s in summary]);axes[0].set(xlabel='Nominal force setting (N)',ylabel='Cases out of 13',ylim=(0,14));axes[0].legend();axes[1].boxplot([s['hold_values'] for s in summary],tick_labels=[str(s['nominal_force_N']) for s in summary]);axes[1].set(xlabel='Nominal force setting (N)',ylabel='Measured total finger normal force during hold (N)');f.suptitle('DeWalt: matched 40% handle grasps, force-limit sweep');f.tight_layout();f.savefig(OUT/'force_comparison.png',dpi=170);f.savefig(OUT/'force_comparison.pdf');plt.close(f)
lines=['# DeWalt measured-force sweep','','13 matched case/handle pairs that previously passed pickup; 52 fresh tests. Nominal settings change only the torque cap through the assumed 0.057 m lever. They do not directly command contact force.','','| Nominal setting | Verified pickups | Full placements | Mean measured hold force | Mean measured transfer force |','|---|---:|---:|---:|---:|']
for s in summary:
 fmt=lambda v:'n/a' if v is None else f'{v:.2f} N'
 lines.append(f"| {s['nominal_force_N']} N | {s['pickups']}/13 | {s['successes']}/13 | {fmt(s['mean_hold_contact_N'])} | {fmt(s['mean_transfer_contact_N'])} |")
lines+=['','Measured forces sum the normal forces at both fingers. The summary averages each trial’s phase mean over trials reaching that phase; compare the saved per-case force traces for matched analysis. Force saturation and relative tool translation/rotation are saved in each result. A higher torque cap may not increase contact force if the position controller is not torque-limited.','','These are simulation-only settings, not verified hardware capacities. Motion, grip aperture, grasp targets, mass, friction, and controller gains remain fixed. Successes require the unchanged full task and trajectory audit.','','Baseline reproduction: '+str(sum(c['matched'] for c in comparison))+'/13 matched prior outcome and pickup status.','','## Outcomes by force']
for s in summary:lines.append(f"\n{s['nominal_force_N']} N: {json.dumps(s['reasons'])}")
(OUT/'report.md').write_text('\n'.join(lines));(OUT/'comparison.json').write_text(json.dumps(dict(summary=summary,baseline_reproduction=comparison),indent=2));(OUT/'READY.json').write_text(json.dumps(dict(status='complete',tests=52,baseline_reproduced=all(c['matched'] for c in comparison),successes=sum(r['success'] for r in rows),report='report.md',plot='force_comparison.png'),indent=2));print('\n'.join(lines))
