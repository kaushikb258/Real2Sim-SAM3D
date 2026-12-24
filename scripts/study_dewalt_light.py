"""0.14 kg DeWalt mass-only comparison at unchanged 40 N nominal grip setting."""
import json,shutil,time,argparse,concurrent.futures,multiprocessing
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,mujoco
import study_dewalt_force as force
ROOT=force.ROOT;OUT=ROOT/'outputs/digit_dewalt_light_014kg';SOURCE=ROOT/'outputs/digit_dewalt_force_sweep';AID=force.AID
force.OUT=OUT;force.base.b.MASS[AID]=.14;force.base.b.MASS_SOURCE[AID]='Hypothetical uniform-density mass scaling: 0.14 kg, twice the assumed 0.07 kg screwdriver; not a material specification.'
def prepare():
 OUT.mkdir(exist_ok=False);(OUT/'source').mkdir();folder=OUT/'force_40N';folder.mkdir();(folder/'scenes').mkdir()
 for name in ['fixed_home.json','schedule.json','grasp_annotations.json']:shutil.copy2(SOURCE/'force_40N'/name,folder/name)
 shutil.copy2(SOURCE/'selected_cases.json',OUT/'selected_cases.json')
 source=SOURCE/'force_40N/scenes'/f'{AID}.xml';old=mujoco.MjModel.from_xml_path(str(source));tid=old.body('task_tool').id;ratio=.14/old.body_mass[tid];root=ET.parse(source).getroot();body=root.find(".//body[@name='task_tool']");assert body.find('inertial') is None
 for geom in body.findall('geom'):
  if geom.get('mass') is not None:geom.set('mass',str(float(geom.get('mass'))*ratio))
 dest=folder/'scenes'/f'{AID}.xml';ET.ElementTree(root).write(dest,encoding='unicode');new=mujoco.MjModel.from_xml_path(str(dest));assert np.isclose(new.body_mass[tid],.14);np.testing.assert_allclose(new.body_inertia[tid],old.body_inertia[tid]*ratio,rtol=1e-10);np.testing.assert_allclose(new.body_ipos[tid],old.body_ipos[tid],atol=1e-12);others=np.arange(old.nbody)!=tid;np.testing.assert_array_equal(new.body_mass[others],old.body_mass[others]);np.testing.assert_array_equal(new.body_inertia[others],old.body_inertia[others]);np.testing.assert_array_equal(new.geom_friction,old.geom_friction);np.testing.assert_array_equal(new.actuator_gainprm,old.actuator_gainprm)
 (OUT/'mass_validation.json').write_text(json.dumps(dict(passed=True,original_mass_kg=float(old.body_mass[tid]),new_mass_kg=float(new.body_mass[tid]),scale_ratio=float(ratio),original_inertia_kg_m2=old.body_inertia[tid].tolist(),new_inertia_kg_m2=new.body_inertia[tid].tolist(),COM_unchanged=True,other_body_masses_and_inertias_unchanged=True,friction_and_controller_gains_unchanged=True),indent=2))
 (OUT/'protocol.json').write_text(json.dumps(dict(tests=13,mass_kg=.14,baseline_mass_kg=.45,nominal_force_N=40,change='Only tool mass and inertia scaled proportionally; same geometry, COM, friction, force setting, poses, seeds, grasp regions, opening and motion.',interpretation='Hypothetical lighter tool, not a verified metal substitution. Same 13 baseline-successful pickup cases; not population sampling.',measurement='Actual finger normal force, actuator torque, relative tool motion and full task success; same instrumentation as force sweep.'),indent=2))
 for name in ['study_dewalt_light.py','study_dewalt_force.py','study_dewalt_regions.py','study_dewalt_60percent.py','study_other_tools_2000.py']:(OUT/'source'/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 print((OUT/'mass_validation.json').read_text(),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args()
 if a.prepare:prepare();return
 cases=json.loads((OUT/'selected_cases.json').read_text());rows=[];start=time.time()
 with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
  futures=[pool.submit(force.run,(40,c)) for c in cases]
  for f in concurrent.futures.as_completed(futures):
   r=f.result();rows.append(r)
   with (OUT/'attempts.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   summary=dict(completed=len(rows),planned=13,elapsed_s=time.time()-start,pickups=sum(r['pickup_verified'] for r in rows),successes=sum(r['success'] for r in rows));tmp=OUT/'summary.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(OUT/'summary.json');print(json.dumps(dict(summary=summary,last=[r['attempt'],r['candidate_index'],r['reason']])),flush=True)
 assert len(rows)==13
 (OUT/'complete.json').write_bytes((OUT/'summary.json').read_bytes())
if __name__=='__main__':main()
