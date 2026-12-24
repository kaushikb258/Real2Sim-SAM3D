"""Paired uniform nine-tool study; alternate-handle retries reset the full scene."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
import json,copy,collections,time,concurrent.futures,multiprocessing,argparse,hashlib
import xml.etree.ElementTree as ET
import numpy as np,mujoco
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import benchmark_digit as b
import screwdriver_grasp as sg
import refined_pickup_workspace as refined
from tote_layout import source_xy_bounds,TOTE_CENTERS,BASE_THICKNESS,contains
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/digit_other_tools_2000'
SEED=2026122902000
SPLIT={'dewalt_dwht82821','klein_11046','milwaukee_48_22_6500','stanley_stht84401'}
# Local X handle intervals from metric geometry and vertex colours; metres.
HANDLE_X={'dewalt_dwht82821':(.025,.105),'klein_11046':(-.060,-.010),'milwaukee_48_22_6500':(.025,.090),'stanley_stht84401':(-.060,-.020),'stanley_stht60083':(.010,.080)}

def annotations(aid,m,mesh):
 v=mesh.vertices;com=m.body_ipos[m.body('task_tool').id].copy();candidates=[]
 if aid in SPLIT:
  lo,hi=HANDLE_X[aid];poss=[]
  for x in np.linspace(lo,hi,41):
   slab=v[np.abs(v[:,0]-x)<.005]
   neg=slab[slab[:,1]<0];pos=slab[slab[:,1]>0]
   if len(neg)<12 or len(pos)<12:continue
   # Reject the joined head/hinge: require an actual gap between handles.
   if np.quantile(pos[:,1],.05)-np.quantile(neg[:,1],.95)<.006:continue
   pts=[]
   for part in [neg,pos]:
    p=(part.min(0)+part.max(0))/2;p[0]=x;pts.append((p,part))
   poss.append((min(np.linalg.norm(p-com) for p,_ in pts),pts))
  if not poss:raise ValueError('No separated handle section: '+aid)
  pts=min(poss,key=lambda t:t[0])[1]
  for p,part in pts:
   low=np.array([p[0]-.018,part[:,1].min()-.003,v[:,2].min()-.003]);high=np.array([p[0]+.018,part[:,1].max()+.003,v[:,2].max()+.003])
   candidates.append(dict(target=p.tolist(),low=low.tolist(),high=high.tolist(),label='negative_y_handle' if p[1]<0 else 'positive_y_handle'))
 elif aid in HANDLE_X:
  lo,hi=HANDLE_X[aid];x=float(np.clip(com[0],lo+.008,hi-.008));part=v[np.abs(v[:,0]-x)<.005];p=(part.min(0)+part.max(0))/2;p[0]=x
  candidates=[dict(target=p.tolist(),low=[max(lo,x-.020),float(v[:,1].min()-.003),float(v[:,2].min()-.003)],high=[min(hi,x+.020),float(v[:,1].max()+.003),float(v[:,2].max()+.003)],label='handle_near_simulated_COM')]
 else:
  # Choose a real transverse section near simulated COM, rather than empty mesh space.
  x=float(com[0]);part=v[np.abs(v[:,0]-x)<.004];p=(part.min(0)+part.max(0))/2;p[0]=x
  candidates=[dict(target=p.tolist(),low=[x-.020,float(v[:,1].min()-.003),float(v[:,2].min()-.003)],high=[x+.020,float(v[:,1].max()+.003),float(v[:,2].max()+.003)],label='section_near_simulated_COM')]
 candidates.sort(key=lambda c:np.linalg.norm(np.array(c['target'])-com))
 for c in candidates:c['distance_to_simulated_COM_m']=float(np.linalg.norm(np.array(c['target'])-com))
 return dict(asset_id=aid,simulated_COM_local_m=com.tolist(),mass_kg=b.MASS[aid],mass_source=b.MASS_SOURCE[aid],COM_note='MuJoCo collision-body COM; provisional equal-mass convex-part model, not measured physical COM.',candidates=candidates)

def prepare():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();(OUT/'source').mkdir()
 ids=[a['id'] for a in json.loads((ROOT/'assets/catalog.json').read_text())['assets'] if a['id']!='stanley_stht60039']
 frozen=ROOT/'outputs/digit_xy_yaw_24000'
 (OUT/'fixed_home.json').write_bytes((frozen/'fixed_home.json').read_bytes())
 draws=np.random.default_rng(SEED).random((2000,3));schedule=[]
 for i,(ux,uy,ua) in enumerate(draws):
  schedule.append(dict(attempt=i,seed=SEED+i,planner_seed=SEED+i,plot_x=float(.02+.23*ux),plot_y=float(-.15+.25*uy),yaw_deg=float(360*ua)))
 (OUT/'schedule.json').write_text(json.dumps(schedule,indent=2));ann={}
 for aid in ids:
  root=ET.parse(frozen/'scenes/stanley_stht60039.xml').getroot();new,_,mesh=b.build(aid)
  asset=root.find('asset');world=root.find('worldbody')
  for item in list(asset):
   if item.get('name','').startswith('tool_'):asset.remove(item)
  world.remove(world.find("body[@name='task_tool']"))
  for item in new.find('asset'):
   if item.get('name','').startswith('tool_'):asset.append(copy.deepcopy(item))
  world.append(copy.deepcopy(new.find("worldbody/body[@name='task_tool']")))
  ET.ElementTree(root).write(OUT/'scenes'/f'{aid}.xml',encoding='unicode')
  m=mujoco.MjModel.from_xml_path(str(OUT/'scenes'/f'{aid}.xml'));ann[aid]=annotations(aid,m,mesh)
 (OUT/'grasp_annotations.json').write_text(json.dumps(ann,indent=2))
 protocol=dict(assets=ids,trials_per_asset=2000,total_initial_poses=18000,seed=SEED,ranges=dict(x=[.02,.25],y=[-.15,.1],angle_deg=[0,360]),sampling='Same 2000 IID uniform XYZ-angle draws per object; no rejected-start replacement.',coordinates='plot x=.1648-worldY; plot y=worldX-.45',lean_deg=15,ik_iterations=600,starts_per_orientation=48,waypoint_spacing_m=.005,source_clearance_m=.03,max_extension_ratio=.90,home='Frozen from completed 24000 study',retry='For four two-handle assets, reset identical initial state and planner seed and try the second handle after any failed first candidate. Geometry clearance failure is shared and needs no duplicate simulation.',grasp='Near simulated COM on a real cross-section; two-handle candidates restricted to separated handle regions. Bilateral force-bearing contact in selected ROI required. Same 11mm minimum TCP floor clearance as prior study.',success='Actuated grasp, suspended bilateral hold, release and stable placement in gray tote left half; no attachments.',training='Not started',mass='Existing provisional per-asset mass estimates retained; see grasp_annotations.json',comparison='Screened 2000 random poses per object, not 2000 guaranteed physical executions. Alternate-handle retries reported separately.')
 (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
 for name in ['study_other_tools_2000.py','benchmark_digit.py','refined_pickup_workspace.py','screwdriver_grasp.py','digit_home_motion.py','pickup_workspace.py','benchmark_dex1.py','generate_episodes.py','tote_layout.py']:(OUT/'source'/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 return ids

CACHE={}
def setup(aid,candidate):
 if aid not in CACHE:
  # Bound memory: a worker retains only its current object's model.
  CACHE.clear()
  import gc
  gc.collect()
  m=mujoco.MjModel.from_xml_path(str(OUT/'scenes'/f'{aid}.xml'));mesh=b.base.trimesh.load(ROOT/'assets'/aid/'reconstruction/mesh_metric.glb',force='mesh');home=json.loads((OUT/'fixed_home.json').read_text());ann=json.loads((OUT/'grasp_annotations.json').read_text())[aid]
  CACHE[aid]=(m,mesh,home,ann,mesh.vertices[ConvexHull(mesh.vertices[:,:2]).vertices,:2])
 m,mesh,home,ann,hull=CACHE[aid];c=ann['candidates'][candidate]
 b.ASSET=aid;sg.ASSET=aid
 for name,val in [('HANDLE_CENTER',c['target']),('HANDLE_LOW',c['low']),('HANDLE_HIGH',c['high'])]:setattr(b,name,np.array(val));setattr(sg,name,np.array(val))
 b.grasp_local=lambda asset,mesh:np.array(c['target']);refined.grasp_local=b.grasp_local
 return m,mesh,home,ann,hull

def new_episode(m,mesh,aid,spawn,home):
 e=b.Episode(m,mesh,aid,spawn['seed'],spawn_override=spawn);e.home=home;e.d.qpos[:7]=home['arm_qpos'];e.command=e.d.qpos[:13].copy();mujoco.mj_forward(m,e.d);return e

def audit(e,r):
 if not r.get('success'):return None
 q=np.array([v[1] for v in e.records]);times=np.array([v[0] for v in e.records]);assert times[0]==0 and np.all(np.diff(times)>0);np.testing.assert_array_equal(q[0,:7],e.home['arm_qpos']);assert np.isfinite(q).all() and np.max(np.abs(np.diff(q[:,:7],axis=0)))<.1
 assert r['handle_grasp_established'] and r['hold_fraction']>=.8 and not r['artificial_attachment'] and r['home_to_pregrasp_executed'];assert r['planning']['max_extension_ratio']<=.90
 d=mujoco.MjData(e.m);errors=[];xy=[];held=[]
 for row in e.records:
  stage=row[6]
  if stage not in ['approach','lift','lower','hold']:continue
  d.qpos[:]=row[1];mujoco.mj_forward(e.m,d)
  if stage!='hold':errors.append(Rotation.from_matrix(e.R@d.site_xmat[e.site].reshape(3,3).T).magnitude())
  if stage=='approach':xy.append(np.linalg.norm(d.site_xpos[e.site,:2]-np.array(r['grasp_world'])[:2]))
  if stage=='hold':held.append((e.mesh.vertices@d.xmat[e.tool].reshape(3,3).T+d.xpos[e.tool])[:,2].min()>e.table_top+.127+.005)
 assert max(errors)<=.0875 and max(xy)<=.00801 and np.mean(held)>=.8
 assert contains(e.vertices(),e.m,e.d,'gray',left_half=True,check_height=True)
 return dict(passed=True,max_orientation_error_deg=float(np.rad2deg(max(errors))),max_approach_xy_error_m=float(max(xy)),suspended_fraction=float(np.mean(held)))

def candidate_run(aid,s,ci):
 m,mesh,home,ann,hull=setup(aid,ci);spawn=dict(s);yaw=np.deg2rad(s['yaw_deg']);spawn.update(position=[.45+s['plot_y'],.1648-s['plot_x'],float(TOTE_CENTERS['blue'][2]+BASE_THICKNESS-mesh.vertices[:,2].min()+.002)],quaternion_wxyz=[float(np.cos(yaw/2)),0,0,float(np.sin(yaw/2))])
 folder=OUT/aid/f"attempt_{s['attempt']:04d}"/f'candidate_{ci}';folder.mkdir(parents=True,exist_ok=False)
 v=hull@np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]).T;lo,hi=source_xy_bounds(.03);xy=np.array(spawn['position'][:2]);e=None
 if np.any(v.min(0)+xy<lo) or np.any(v.max(0)+xy>hi):check=dict(green=False,reason='initial_boundary_clearance')
 else:
  e=new_episode(m,mesh,aid,spawn,home);e.step('home',steps=0);check=refined.screen_refined(e,starts=48,iterations=600,path_step=.005)
 r=dict(asset_id=aid,attempt=s['attempt'],candidate_index=ci,spawn=spawn,planning=check,motion_started=False,pickup_verified=False,success=False,reason=check['reason'],grasp_candidate=ann['candidates'][ci])
 if check['green']:
  e=new_episode(m,mesh,aid,spawn,home);e.ik_max_iterations=600
  def selected(target,R):
   if np.linalg.norm(np.array(check['rotation'])-R)<1e-6 and np.linalg.norm(np.array(check['high'])-target)<1e-6:
    d=mujoco.MjData(m);d.qpos[:]=check['pregrasp_qpos'];mujoco.mj_forward(m,d);pe=float(np.linalg.norm(d.site_xpos[e.site]-target));re=float(Rotation.from_matrix(R@d.site_xmat[e.site].reshape(3,3).T).magnitude());return dict(qpos=np.array(check['pregrasp_qpos']),position_error=pe,orientation_error=re,penetration=0.,score=pe+.15*re)
   return dict(qpos=e.d.qpos.copy(),position_error=999.,orientation_error=999.,penetration=999.,score=999.)
  e.pregrasp=selected;r.update(e.execute());r['grasp_region']=ann['candidates'][ci]['label'];r['motion_started']=True;r['pickup_verified']=bool(r.get('handle_grasp_established') and r.get('hold_fraction',0)>=.8 and any(t['stage']=='hold' for t in r.get('stages',[])))
  r['audit']=audit(e,r)
 (folder/'result.json').write_text(json.dumps(r,indent=2));(folder/'scene.xml').symlink_to(OUT/'scenes'/f'{aid}.xml')
 if e is not None and e.records:
  rows=e.records;np.savez_compressed(folder/'trajectory.npz',time=[x[0] for x in rows],qpos=[x[1] for x in rows],qvel=[x[2] for x in rows],actions=[x[3] for x in rows],actuator_controls=[x[5] for x in rows],stage=[x[6] for x in rows],contact_force_N=[x[7] for x in rows],grasp_position=[x[8] for x in rows])
 return r

def run(task):
 aid,s=task;r=candidate_run(aid,s,0);results=[r]
 if aid in SPLIT and not r['success'] and r['reason'] not in ['initial_boundary_clearance','settled_boundary_clearance']:results.append(candidate_run(aid,s,1))
 result=dict(asset_id=aid,attempt=s['attempt'],spawn=r['spawn'],first_success=r['success'],success=any(t['success'] for t in results),pickup_verified=any(t['pickup_verified'] for t in results),retry_used=len(results)>1,retry_recovered=len(results)>1 and results[1]['success'],physical_episodes=sum(t['motion_started'] for t in results),reason='verified' if any(t['success'] for t in results) else results[-1]['reason'],candidate_results=results)
 (OUT/aid/f"attempt_{s['attempt']:04d}"/'result.json').write_text(json.dumps(result,indent=2));return result

def summary(rows,ids):
 return {aid:dict(completed=len(rr),planned=2000,first_successes=sum(r['first_success'] for r in rr),full_successes=sum(r['success'] for r in rr),verified_pickups=sum(r['pickup_verified'] for r in rr),retries=sum(r['retry_used'] for r in rr),retry_recoveries=sum(r['retry_recovered'] for r in rr),physical_episodes=sum(r['physical_episodes'] for r in rr),reasons=dict(collections.Counter(r['reason'] for r in rr))) for aid in ids for rr in [[r for r in rows if r['asset_id']==aid]]}

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--workers',type=int,default=12);p.add_argument('--smoke',action='store_true');args=p.parse_args()
 if args.prepare:print(prepare());return
 protocol=json.loads((OUT/'protocol.json').read_text());ids=protocol['assets'];schedule=json.loads((OUT/'schedule.json').read_text());start=time.time()
 if args.smoke:
  # One initial-clearance-valid sampled pose per asset; retained in main study.
  tasks=[]
  for aid in ids:
   m,mesh,home,ann,hull=setup(aid,0);lo,hi=source_xy_bounds(.03)
   for s in schedule:
    yaw=np.deg2rad(s['yaw_deg']);v=hull@np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]).T;xy=np.array([.45+s['plot_y'],.1648-s['plot_x']])
    if np.all(v.min(0)+xy>=lo) and np.all(v.max(0)+xy<=hi):tasks.append((aid,s));break
 else:tasks=[(aid,s) for aid in ids for s in schedule]
 rows=[];done=set();ledger=OUT/'attempts.jsonl'
 if ledger.exists():
  rows=[json.loads(l) for l in ledger.read_text().splitlines()];done={(r['asset_id'],r['attempt']) for r in rows}
 tasks=[(aid,s) for aid,s in tasks if (aid,s['attempt']) not in done]
 for current_asset in ids:
  object_tasks=[t for t in tasks if t[0]==current_asset]
  if not object_tasks:continue
  # Destroy worker processes between assets, releasing native model allocations.
  with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
   futures=[pool.submit(run,t) for t in object_tasks]
   for f in concurrent.futures.as_completed(futures):
    r=f.result();rows.append(r)
    with ledger.open('a') as fp:fp.write(json.dumps(r)+'\n')
    sums=summary(rows,ids);tmp=OUT/'summary.tmp';tmp.write_text(json.dumps(dict(completed=len(rows),planned=18000,elapsed_this_run_s=time.time()-start,objects=sums),indent=2));tmp.replace(OUT/'summary.json')
    if args.smoke or len(rows)%100==0:print(json.dumps(dict(completed=len(rows),latest=[r['asset_id'],r['attempt'],r['reason']],elapsed_s=round(time.time()-start))),flush=True)
 if not args.smoke:
  assert len(rows)==18000 and len({(r['asset_id'],r['attempt']) for r in rows})==18000
  (OUT/'complete.json').write_bytes((OUT/'summary.json').read_bytes())
if __name__=='__main__':main()
