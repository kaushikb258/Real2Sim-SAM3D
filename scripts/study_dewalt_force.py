"""Paired force-limit sweep with live contact/actuator measurements."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,shutil,time,concurrent.futures,multiprocessing,argparse
from pathlib import Path
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
import study_dewalt_regions as region
base=region.base;ROOT=base.ROOT;OUT=ROOT/'outputs/digit_dewalt_force_sweep';SOURCE=ROOT/'outputs/digit_dewalt_region_screen';AID=region.AID
FORCE=40.;LAST=None
old_new=base.new_episode;old_step=base.b.Episode.step

def new_episode(*args,**kwargs):
 global LAST
 e=old_new(*args,**kwargs);e.grip_force=FORCE;e.result.update(grip_target_total_N=FORCE,force_model='Experimental nominal-force proxy sets linkage torque cap F*0.057; position controller and all gains unchanged. Actual force is measured.',simulation_only_force_limit=True);e.force_samples=[];LAST=e;return e
base.new_episode=new_episode

def step(self,stage,steps=20,monitor=True):
 old_step(self,stage,steps=steps,monitor=monitor)
 forces=np.zeros(2)
 for i,c in enumerate(self.d.contact):
  bodies=[self.m.geom_bodyid[c.geom1],self.m.geom_bodyid[c.geom2]]
  if self.tool not in bodies:continue
  other=self.m.body(bodies[1] if bodies[0]==self.tool else bodies[0]).name
  if other not in ['link3','link4']:continue
  f=np.zeros(6);mujoco.mj_contactForce(self.m,self.d,i,f);forces[['link3','link4'].index(other)]+=max(0.,f[0])
 R=self.d.site_xmat[self.site].reshape(3,3);pos=(self.d.xpos[self.tool]-self.d.site_xpos[self.site])@R;rot=R.T@self.d.xmat[self.tool].reshape(3,3)
 self.force_samples.append((float(self.d.time),stage,forces,float(self.d.actuator_force[7]),float(self.m.actuator_forcerange[7,1]),pos,rot))
base.b.Episode.step=step

def prepare():
 OUT.mkdir(exist_ok=False);(OUT/'source').mkdir()
 rows=[json.loads(l) for l in (SOURCE/'attempts.jsonl').read_text().splitlines()];selected=sorted([dict(attempt=r['attempt'],candidate_index=r['candidate_index'],baseline_reason=r['reason']) for r in rows if r['candidate_index'] in [3,4] and r['pickup_verified']],key=lambda r:(r['attempt'],r['candidate_index']));assert len(selected)==13
 for force in [40,60,80,100]:
  folder=OUT/f'force_{force}N';folder.mkdir();(folder/'scenes').mkdir()
  for name in ['fixed_home.json','schedule.json','grasp_annotations.json']:shutil.copy2(SOURCE/name,folder/name)
  shutil.copy2(SOURCE/'scenes'/f'{AID}.xml',folder/'scenes'/f'{AID}.xml')
 (OUT/'selected_cases.json').write_text(json.dumps(selected,indent=2));(OUT/'protocol.json').write_text(json.dumps(dict(cases=13,levels_N=[40,60,80,100],tests=52,selection='All 13 verified pickups at the two 40% handle targets in the region screen; not an unbiased population success-rate estimate.',change='Only nominal force proxy / linkage torque cap; unchanged position gains, closing command, trajectory, floor clearance, aperture, friction, mass, planner, pose and seed.',measurement='Live total normal contact force separately per finger, actuator torque and saturation, tool pose relative to gripper every 20ms. Motion since last hold sample measures displacement/rotation during transfer/lowering.',limits='Simulation-only settings; physical gripper ratings not established. Torque cap is not direct contact-force control.'),indent=2))
 for name in ['study_dewalt_force.py','study_dewalt_regions.py','study_dewalt_60percent.py','study_other_tools_2000.py','benchmark_digit.py']:(OUT/'source'/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 print('Prepared 52 paired tests',flush=True)

def run(task):
 global FORCE,LAST
 force,case=task;FORCE=float(force);folder=OUT/f'force_{force}N';base.OUT=folder;LAST=None
 schedule=json.loads((folder/'schedule.json').read_text());r=base.candidate_run(AID,schedule[case['attempt']],case['candidate_index']);r['nominal_force_setting_N']=force
 samples=LAST.force_samples if LAST is not None else [];measure={}
 if samples:
  st=np.array([s[1] for s in samples]);fs=np.array([s[2] for s in samples]);torque=np.array([s[3] for s in samples]);cap=np.array([s[4] for s in samples]);pos=np.array([s[5] for s in samples]);rot=np.array([s[6] for s in samples]);hold=np.where(st=='hold')[0]
  for phase in ['squeeze','lift','hold','transfer','lower','release']:
   mask=st==phase
   if mask.any():measure[phase]=dict(samples=int(mask.sum()),left_normal_mean_N=float(fs[mask,0].mean()),right_normal_mean_N=float(fs[mask,1].mean()),total_normal_mean_N=float(fs[mask].sum(1).mean()),total_normal_min_N=float(fs[mask].sum(1).min()),total_normal_peak_N=float(fs[mask].sum(1).max()),bilateral_fraction=float(np.mean(np.all(fs[mask]>=.1,axis=1))),mean_abs_actuator_torque_Nm=float(np.abs(torque[mask]).mean()),torque_limit_fraction=float(np.mean(np.abs(torque[mask])>=.98*cap[mask])))
  moving=np.where(np.isin(st,['transfer','lower']))[0]
  if len(hold) and len(moving):
   ref=hold[-1];measure['relative_tool_motion_after_hold']=dict(max_translation_m=float(np.linalg.norm(pos[moving]-pos[ref],axis=1).max()),max_rotation_deg=float(max(np.rad2deg(Rotation.from_matrix(rot[i]@rot[ref].T).magnitude()) for i in moving)))
  trial=folder/AID/f"attempt_{case['attempt']:04d}"/f"candidate_{case['candidate_index']}";np.savez_compressed(trial/'force_trace.npz',time=[s[0] for s in samples],stage=st,finger_normal_force_N=fs,actuator_torque_Nm=torque,torque_cap_Nm=cap,tool_position_in_gripper=pos,tool_rotation_in_gripper=rot)
 r['force_measurements']=measure;(folder/AID/f"attempt_{case['attempt']:04d}"/f"candidate_{case['candidate_index']}"/'result.json').write_text(json.dumps(r,indent=2));return r

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');args=p.parse_args()
 if args.prepare:prepare();return
 cases=json.loads((OUT/'selected_cases.json').read_text());tasks=[(f,c) for f in [40,60,80,100] for c in cases];rows=[];start=time.time()
 with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
  futures=[pool.submit(run,t) for t in tasks]
  for future in concurrent.futures.as_completed(futures):
   r=future.result();rows.append(r)
   with (OUT/'attempts.jsonl').open('a') as fp:fp.write(json.dumps(r)+'\n')
   summary=dict(completed=len(rows),planned=52,elapsed_s=time.time()-start,successes=sum(r['success'] for r in rows));tmp=OUT/'summary.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(OUT/'summary.json');print(json.dumps(dict(summary=summary,last=[r['nominal_force_setting_N'],r['attempt'],r['candidate_index'],r['reason']])),flush=True)
 (OUT/'complete.json').write_bytes((OUT/'summary.json').read_bytes())
if __name__=='__main__':main()
