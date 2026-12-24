"""Check fixed initial state, handle constraints and recorded motion for every trial."""
from pathlib import Path
import argparse,json,numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();out=ROOT/'outputs'/a.run;rows=[json.loads(x) for x in (out/'attempts.jsonl').read_text().splitlines()];schedule=json.loads((out/'schedule.json').read_text());home=np.array(json.loads((out/'fixed_home.json').read_text())['arm_qpos']);assert len(rows)==len(schedule)==200
assert {r['attempt'] for r in rows}==set(range(200));audit=[]
for r in rows:
 t=np.load(out/r['asset_id']/f"attempt_{r['attempt']:03d}"/'trajectory.npz');q=t['qpos'];np.testing.assert_array_equal(q[0,:7],home);assert t['time'][0]==0 and t['stage'][0]=='home';assert np.all(np.diff(t['time'])>0);assert np.isfinite(q).all();max_step=float(np.max(np.abs(np.diff(q[:,:7],axis=0)))) if len(q)>1 else 0.
 if r['success']:
  assert r['home_to_pregrasp_executed'] and 'home_to_pregrasp' in t['stage'];assert r['handle_grasp_established'];assert r['grasp_region']=='black_handle_only';np.testing.assert_allclose(r['grasp_local'],[.048,0,0]);lo,hi=r['handle_contact_x_range_m'];assert .025<=lo<=hi<=.073;assert not r['artificial_attachment'];assert max_step<.1
 audit.append(dict(attempt=r['attempt'],success=r['success'],identical_home=True,max_arm_step_rad=max_step,handle_validated=bool(r['success'])))
(out/'fixed_home_handle_audit.json').write_text(json.dumps(audit,indent=2));print('All200 identical home starts; all successful trajectories contain executed transit and central-handle contacts.')
