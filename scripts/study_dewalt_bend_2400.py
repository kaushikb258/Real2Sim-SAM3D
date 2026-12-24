"""Bend-apex grasp screen, 100 locations by 24 paired random angles."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,shutil,time,ast,textwrap,concurrent.futures,multiprocessing,collections,argparse
import numpy as np
import mujoco
from scipy.signal import savgol_filter
import study_dewalt_100g_2400 as previous
base=previous.base;region=previous.region;ROOT=previous.ROOT;AID=previous.AID
OUT=ROOT/'outputs/digit_dewalt_bend_100g_2400';SOURCE=previous.OUT
base.OUT=OUT
TANGENT=np.array([1.,0.,0.]);old_setup=base.setup

def setup(aid,ci):
 global TANGENT
 result=old_setup(aid,ci);TANGENT=np.array(result[3]['candidates'][ci]['tangent']);return result
base.setup=setup
# Apply the same tangent alignment and geometry corrections in screening and execution.
p=ROOT/'scripts/benchmark_digit.py';src=p.read_text();tree=ast.parse(src);node=next(n for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='Episode' for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='execute');s=textwrap.dedent(ast.get_source_segment(src,node))
s=s.replace('.015875+.011','.015875+get_floor_clearance()').replace('1.04+self.height_shift','get_lift_height()+self.height_shift').replace('self.d.xmat[self.tool].reshape(3,3)[:,0].copy()','(self.d.xmat[self.tool].reshape(3,3)@get_tangent()).copy()')
base.b.__dict__['get_tangent']=lambda:TANGENT
exec(compile(s,'<bend-execute>','exec'),base.b.__dict__);base.b.Episode.execute=base.b.execute
s=(ROOT/'scripts/refined_pickup_workspace.py').read_text().replace("e.hold('home_settle',.6)","e.hold('home_settle',.6);e.command[7:]=get_opening()*gripper_signs").replace('.015875+.011','.015875+get_floor_clearance()').replace('1.04+e.height_shift','get_lift_height()+e.height_shift').replace('e.d.xmat[e.tool].reshape(3,3)[:,0].copy()','(e.d.xmat[e.tool].reshape(3,3)@get_tangent()).copy()')
base.refined.__dict__['get_tangent']=lambda:TANGENT
exec(compile(s,'<bend-screen>','exec'),base.refined.__dict__)

def prepare():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();(OUT/'source').mkdir()
 shutil.copy2(SOURCE/'fixed_home.json',OUT/'fixed_home.json');shutil.copy2(SOURCE/'scenes'/f'{AID}.xml',OUT/'scenes'/f'{AID}.xml')
 original=json.loads((SOURCE/'schedule.json').read_text());schedule=[]
 for i in range(100):
  for j in range(24):
   s=dict(original[i*24+j]);s.update(attempt=i*24+j,paired_2400_attempt=i*24+j);schedule.append(s)
 (OUT/'schedule.json').write_text(json.dumps(schedule,indent=2))
 old=json.loads((ROOT/'outputs/digit_dewalt_60percent_2000/grasp_annotations.json').read_text())[AID]
 m=mujoco.MjModel.from_xml_path(str(OUT/'scenes'/f'{AID}.xml'));assert np.isclose(m.body_mass[m.body('task_tool').id],.1)
 mesh=base.b.base.trimesh.load(ROOT/'assets'/AID/'reconstruction/mesh_metric.glb',force='mesh');v=mesh.vertices;d=mujoco.MjData(m);sid=m.site('right_grasp').id;cs=[]
 for original_c in old['candidates']:
  line=np.array(original_c['centerline']);line[:,1:]=savgol_filter(line[:,1:],31,3,axis=0);fraction=np.linspace(0,1,len(line));chord=line[0]+fraction[:,None]*(line[-1]-line[0]);distance=np.linalg.norm(line[:,:2]-chord[:,:2],axis=1);distance[(fraction<.2)|(fraction>.8)]=-1;idx=int(np.argmax(distance));target=line[idx];tangent=line[min(idx+8,len(line)-1)]-line[max(idx-8,0)];tangent[2]=0;tangent/=np.linalg.norm(tangent);normal=np.array([-tangent[1],tangent[0],0]);side=v[(v[:,1]*np.sign(target[1])>0)&(v[:,0]>=0)];section=side[np.abs((side-target)@tangent)<.018];width=float(np.ptp(section@normal));low=section.min(0)-.003;high=section.max(0)+.003
  options=[]
  for angle in np.linspace(.25,.85,301):
   gap,floor=region.hand_geometry(m,d,sid,angle)
   if gap>=width+.006:options.append((gap-width-.006,float(angle),gap))
  assert options,'Bend exceeds gripper aperture';_,angle,gap=min(options)
  floor=max(region.hand_geometry(m,d,sid,a)[1] for a in np.linspace(.25,.925,136))+.0015
  cs.append(dict(label=('negative' if target[1]<0 else 'positive')+'_handle_bend',target=target.tolist(),tangent=tangent.tolist(),low=low.tolist(),high=high.tolist(),pre_descent_linkage_rad=angle,estimated_inner_pad_gap_m=gap,tcp_floor_clearance_m=floor,handle_width_m=width,centerline=line.tolist(),bend_fraction=float(fraction[idx]),bend_deviation_m=float(distance[idx])))
 cs.sort(key=lambda c:c['target'][1]);(OUT/'grasp_annotations.json').write_text(json.dumps({AID:dict(mass_kg=.1,candidates=cs)},indent=2))
 (OUT/'protocol.json').write_text(json.dumps(dict(trials=2400,locations=100,angles_per_location=24,mass_kg=.1,nominal_force_N=40,selection='Same 100 uniform XY locations and all 24 uniform random angles at each from 100 g 2400 study.',bend='Largest smoothed centerline deviation from endpoint chord, restricted to central 20–80% to exclude tips; approximate curve apex.',orientation='Fingers close across local centerline tangent, aligned before vertical descent.',retry='Negative handle bend first, positive handle bend after failure, identical reset; shared clearance rejection skips duplicate.',other_settings='Same fixed home, 15 degree lean, refined IK, 3cm source clearance, 0.9 reach margin, slow vertical descent and 1.12m transfer height.',training='Not started'),indent=2))
 for p in (ROOT/'scripts').glob('*.py'):shutil.copy2(p,OUT/'source'/p.name)
 print(json.dumps([{k:c[k] for k in ['label','target','tangent','bend_fraction','handle_width_m']} for c in cs]),flush=True)

def run(s):
 results=[base.candidate_run(AID,s,0)]
 if not results[0]['success'] and results[0]['reason'] not in ['initial_boundary_clearance','settled_boundary_clearance']:results.append(base.candidate_run(AID,s,1))
 r=dict(attempt=s['attempt'],location_id=s['location_id'],angle_index=s['angle_index'],paired_2400_attempt=s['paired_2400_attempt'],spawn=results[0]['spawn'],success=any(t['success'] for t in results),pickup_verified=any(t['pickup_verified'] for t in results),physical_episodes=sum(t['motion_started'] for t in results),retry_used=len(results)>1,reason='verified' if any(t['success'] for t in results) else results[-1]['reason'],candidate_results=results)
 (OUT/AID/f"attempt_{s['attempt']:04d}"/'result.json').write_text(json.dumps(r,indent=2));return r

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');args=p.parse_args()
 if args.prepare:prepare();return
 rows=[];start=time.time();schedule=json.loads((OUT/'schedule.json').read_text())
 with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
  for r in pool.map(run,schedule):
   rows.append(r)
   with (OUT/'attempts.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
   summary=dict(completed=len(rows),planned=2400,full_task_successes=sum(t['success'] for t in rows),verified_pickups=sum(t['pickup_verified'] for t in rows),physical_episodes=sum(t['physical_episodes'] for t in rows),elapsed_seconds=round(time.time()-start,1),reasons=dict(collections.Counter(t['reason'] for t in rows)))
   tmp=OUT/'summary.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(OUT/'summary.json')
   if len(rows)%240==0:print(json.dumps(summary),flush=True)
 assert len(rows)==2400 and len({r['attempt'] for r in rows})==2400
 assert all(c.get('audit',{}).get('passed') for r in rows for c in r['candidate_results'] if c['success'])
 (OUT/'complete.json').write_bytes((OUT/'summary.json').read_bytes())
if __name__=='__main__':main()
