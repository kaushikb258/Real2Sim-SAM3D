"""Uniform XY/yaw mapping of the validated hypothetical 0.10 kg pliers."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,shutil,time,argparse,collections,concurrent.futures,multiprocessing
from pathlib import Path
import numpy as np
import study_dewalt_regions as region
base=region.base;ROOT=base.ROOT;AID=region.AID
OUT=ROOT/'outputs/digit_dewalt_100g_2400';SOURCE=ROOT/'outputs/digit_dewalt_light_014kg/force_40N'
base.OUT=OUT;base.b.MASS[AID]=.10;base.b.MASS_SOURCE[AID]='Hypothetical 0.10 kg uniform-density tool; uniformly scaled mass and inertia.'
old_new=base.new_episode
def new_episode(*a,**kw):
 e=old_new(*a,**kw);e.grip_force=40.;e.result.update(grip_target_total_N=40.,simulation_only_force_limit=True);return e
base.new_episode=new_episode

def prepare():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();(OUT/'source').mkdir()
 for name in ['fixed_home.json','grasp_annotations.json']:shutil.copy2(SOURCE/name,OUT/name)
 shutil.copy2(SOURCE/'scenes'/f'{AID}.xml',OUT/'scenes'/f'{AID}.xml')
 import mujoco
 import xml.etree.ElementTree as ET
 scene=OUT/'scenes'/f'{AID}.xml';old=mujoco.MjModel.from_xml_path(str(scene));tid=old.body('task_tool').id;ratio=.10/old.body_mass[tid];root=ET.parse(scene).getroot();body=root.find(".//body[@name='task_tool']");assert body.find('inertial') is None
 for geom in body.findall('geom'):
  if geom.get('mass') is not None:geom.set('mass',str(float(geom.get('mass'))*ratio))
 ET.ElementTree(root).write(scene,encoding='unicode');m=mujoco.MjModel.from_xml_path(str(scene));assert np.isclose(m.body_mass[tid],.10)
 np.testing.assert_allclose(m.body_inertia[tid],old.body_inertia[tid]*ratio,rtol=1e-10);np.testing.assert_allclose(m.body_ipos[tid],old.body_ipos[tid]);np.testing.assert_array_equal(m.geom_friction,old.geom_friction)
 others=np.arange(m.nbody)!=tid;np.testing.assert_array_equal(m.body_mass[others],old.body_mass[others]);np.testing.assert_array_equal(m.actuator_gainprm,old.actuator_gainprm)
 (OUT/'mass_validation.json').write_text(json.dumps(dict(passed=True,mass_kg=float(m.body_mass[tid]),scale_ratio=float(ratio),inertia_scaled=True,COM_unchanged=True,friction_unchanged=True,other_masses_unchanged=True),indent=2))
 schedule=json.loads((ROOT/'outputs/digit_dewalt_light_24000/schedule.json').read_text())[:2400]
 assert len(schedule)==2400 and len({s['location_id'] for s in schedule})==100
 xy=np.array([[schedule[i*24]['plot_x'],schedule[i*24]['plot_y']] for i in range(100)])
 (OUT/'schedule.json').write_text(json.dumps(schedule,indent=2));(OUT/'locations.json').write_text(json.dumps([dict(location_id=i,plot_x=float(x),plot_y=float(y)) for i,(x,y) in enumerate(xy)],indent=2))
 protocol=dict(trials=2400,locations=100,angles_per_location=24,sampling_seed=20261219024000,ranges=dict(x=[.02,.25],y=[-.15,.1],angle_deg=[0,360]),sampling='First 100 uniformly sampled locations and their 24 random angles from the prior 140 g study, reused exactly for paired mass comparison. No replacement or filtering; rejections retained.',mass_kg=.10,nominal_force_N=40,candidate_indices=[3,4],retry='Negative-side 40% handle first, positive-side 40% after failure with identical reset and seed; shared geometry clearance rejection skips duplicate.',lean_deg=15,ik_iterations=600,starts_per_orientation=48,waypoint_spacing_m=.005,clearance_m=.03,max_extension_ratio=.90,lift_world_z_m=1.12,controller='Validated region-screen geometry-aware floor height, pre-descent aperture and slow vertical final descent; fixed chest/right home.',training='Not started',interpretation='2,400 sampled poses including clearance and planning rejections. Physical executions and alternate-handle retries counted separately. Finite samples estimate a green zone, not an exact continuous boundary.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 for p in (ROOT/'scripts').glob('*.py'):shutil.copy2(p,OUT/'source'/p.name)
 print('Prepared 2,400 poses',flush=True)

def run(s):
 results=[base.candidate_run(AID,s,3)]
 if not results[0]['success'] and results[0]['reason'] not in ['initial_boundary_clearance','settled_boundary_clearance']:results.append(base.candidate_run(AID,s,4))
 r=dict(attempt=s['attempt'],location_id=s['location_id'],angle_index=s['angle_index'],spawn=results[0]['spawn'],success=any(t['success'] for t in results),pickup_verified=any(t['pickup_verified'] for t in results),physical_episodes=sum(t['motion_started'] for t in results),retry_used=len(results)>1,retry_recovered=len(results)>1 and results[1]['success'],reason='verified' if any(t['success'] for t in results) else results[-1]['reason'],candidate_results=results)
 (OUT/AID/f"attempt_{s['attempt']:04d}"/'result.json').write_text(json.dumps(r,indent=2));return r

def main():
 global OUT
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args()
 if a.prepare:prepare();return
 if a.smoke:
  dest=OUT/'validation';dest.mkdir(exist_ok=False);(dest/'scenes').mkdir()
  for n in ['fixed_home.json','grasp_annotations.json']:shutil.copy2(OUT/n,dest/n)
  shutil.copy2(OUT/'scenes'/f'{AID}.xml',dest/'scenes'/f'{AID}.xml');base.OUT=dest
  s=json.loads((SOURCE/'schedule.json').read_text())[199];r=base.candidate_run(AID,s,3);assert r['success'] and r['audit']['passed'];print('Validated known successful pose199 / handle3',flush=True);return
 schedule=json.loads((OUT/'schedule.json').read_text());ledger=OUT/'attempts.jsonl';rows=[json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else [];done={r['attempt'] for r in rows};start=time.time();prior=json.loads((OUT/'summary.json').read_text()).get('elapsed_seconds',0) if (OUT/'summary.json').exists() else 0
 with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
  futures=[pool.submit(run,s) for s in schedule if s['attempt'] not in done]
  for future in concurrent.futures.as_completed(futures):
   r=future.result();rows.append(r)
   with ledger.open('a') as f:f.write(json.dumps(r)+'\n')
   if len(rows)%25==0 or len(rows)==2400:
    counts=collections.Counter(t['location_id'] for t in rows);summary=dict(completed=len(rows),planned=2400,locations_complete=sum(n==24 for n in counts.values()),full_task_successes=sum(t['success'] for t in rows),verified_pickups=sum(t['pickup_verified'] for t in rows),physical_episodes=sum(t['physical_episodes'] for t in rows),retries=sum(t['retry_used'] for t in rows),elapsed_seconds=round(prior+time.time()-start,1),reasons=dict(collections.Counter(t['reason'] for t in rows)))
    tmp=OUT/'summary.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(OUT/'summary.json')
    if len(rows)%250==0:print(json.dumps(summary),flush=True)
 assert len(rows)==2400 and len({r['attempt'] for r in rows})==2400 and all(n==24 for n in counts.values())
 assert all(c.get('audit',{}).get('passed') for r in rows for c in r['candidate_results'] if c['success'])
 (OUT/'complete.json').write_bytes((OUT/'summary.json').read_bytes());print('COMPLETE',flush=True)
if __name__=='__main__':main()
