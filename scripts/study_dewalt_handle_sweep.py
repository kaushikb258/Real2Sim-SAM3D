"""Independent paired coarse grasp-point search on both handles."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,shutil,time,collections,concurrent.futures,multiprocessing,argparse
import numpy as np,mujoco
from scipy.signal import savgol_filter
import study_dewalt_bend_400 as bend
base=bend.base;region=bend.region;ROOT=bend.ROOT;AID=bend.AID
OUT=ROOT/'outputs/digit_dewalt_100g_handle_sweep_9600';SOURCE=ROOT/'outputs/digit_dewalt_100g_2400';base.OUT=OUT

def prepare():
 OUT.mkdir(exist_ok=False);(OUT/'scenes').mkdir();(OUT/'source').mkdir()
 shutil.copy2(SOURCE/'fixed_home.json',OUT/'fixed_home.json');shutil.copy2(SOURCE/'scenes'/f'{AID}.xml',OUT/'scenes'/f'{AID}.xml')
 original=json.loads((SOURCE/'schedule.json').read_text());schedule=[]
 for i in range(100):
  for j in range(12):
   s=dict(original[i*24+j]);s.update(attempt=i*12+j,paired_2400_attempt=i*24+j);schedule.append(s)
 assert len(schedule)==1200
 (OUT/'schedule.json').write_text(json.dumps(schedule,indent=2))
 old=json.loads((ROOT/'outputs/digit_dewalt_60percent_2000/grasp_annotations.json').read_text())[AID]
 m=mujoco.MjModel.from_xml_path(str(OUT/'scenes'/f'{AID}.xml'));assert np.isclose(m.body_mass[m.body('task_tool').id],.1)
 mesh=base.b.base.trimesh.load(ROOT/'assets'/AID/'reconstruction/mesh_metric.glb',force='mesh');v=mesh.vertices;d=mujoco.MjData(m);sid=m.site('right_grasp').id;cs=[]
 angles=np.linspace(.25,.85,301);geometries=[region.hand_geometry(m,d,sid,a) for a in angles];floor=max(region.hand_geometry(m,d,sid,a)[1] for a in np.linspace(.25,.925,136))+.0015
 for sign,handle in [(-1,'A_negative_y'),(1,'B_positive_y')]:
  original_c=next(c for c in old['candidates'] if np.sign(c['target'][1])==sign)
  line=np.array(original_c['centerline']);line[:,1:]=savgol_filter(line[:,1:],31,3,axis=0);length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
  for fraction in [.2,.4,.6,.8]:
   arc=fraction*length[-1];target=np.array([np.interp(arc,length,line[:,j]) for j in range(3)])
   before=np.array([np.interp(max(0,arc-.008),length,line[:,j]) for j in range(3)]);after=np.array([np.interp(min(length[-1],arc+.008),length,line[:,j]) for j in range(3)]);tangent=after-before;tangent[2]=0;tangent/=np.linalg.norm(tangent);normal=np.array([-tangent[1],tangent[0],0]);side=v[(v[:,1]*sign>0)&(v[:,0]>=0)];section=side[np.abs((side-target)@tangent)<.018];assert len(section)>0
   width=float(np.ptp(section@normal));low=section.min(0)-.003;high=section.max(0)+.003;options=[(g[0]-width-.006,float(a),g[0]) for a,g in zip(angles,geometries) if g[0]>=width+.006];assert options,'Aperture unavailable'
   _,angle,gap=min(options)
   cs.append(dict(label=f'{handle}_{round(fraction*100)}pct',handle=handle,fraction=fraction,target=target.tolist(),tangent=tangent.tolist(),low=low.tolist(),high=high.tolist(),pre_descent_linkage_rad=angle,estimated_inner_pad_gap_m=gap,tcp_floor_clearance_m=floor,handle_width_m=width,centerline=line.tolist(),centerline_length_m=float(length[-1])))
 (OUT/'grasp_annotations.json').write_text(json.dumps({AID:dict(mass_kg=.1,candidates=cs)},indent=2))
 (OUT/'protocol.json').write_text(json.dumps(dict(total_tests=9600,tests_per_candidate=1200,locations=100,angles_per_location=12,fractions=[.2,.4,.6,.8],handles=['A_negative_y','B_positive_y'],mass_kg=.1,nominal_force_N=40,sampling='Identical 100 uniform XY locations and first 12 independently uniform [0,360) random angles from the 100 g baseline. No rejected-pose replacement.',target='Arc-length percentage along smoothed reconstructed handle centerline, approximate junction to free end. Endpoints excluded.',orientation='Local centerline tangent alignment before slow vertical descent, consistently for every candidate.',retry='None; each handle and location tested independently on all 1200 poses.',comparison='Local orientation and geometry-sized aperture included consistently. Do not treat comparison to older global-axis 40% controller as a location-only experiment.',selection='Rank full placement success separately per handle; inspect paired outcomes. No finer search automatically launched.',training='Not started'),indent=2))
 for p in (ROOT/'scripts').glob('*.py'):shutil.copy2(p,OUT/'source'/p.name)
 print('Prepared eight grasp candidates x 1200 identical poses',flush=True)

def run(task):
 ci,s=task;r=base.candidate_run(AID,s,ci);r.update(location_id=s['location_id'],angle_index=s['angle_index'],paired_2400_attempt=s['paired_2400_attempt'],independent_handle=True)
 (OUT/AID/f"attempt_{s['attempt']:04d}"/f'candidate_{ci}'/'result.json').write_text(json.dumps(r,indent=2));return r

def summarize(rows,start,ann):
 candidates={}
 for ci,c in enumerate(ann):
  rr=[r for r in rows if r['candidate_index']==ci];valid=[r for r in rr if r['reason']!='initial_boundary_clearance'];n=sum(r['success'] for r in rr)
  candidates[str(ci)]=dict(label=c['label'],handle=c['handle'],fraction=c['fraction'],completed=len(rr),planned=1200,successes=n,pickups=sum(r['pickup_verified'] for r in rr),physical_episodes=sum(r['motion_started'] for r in rr),initial_clearance_valid=len(valid),success_rate_all=n/len(rr) if rr else None,success_rate_clearance_valid=n/len(valid) if valid else None,reasons=dict(collections.Counter(r['reason'] for r in rr)))
 return dict(completed=len(rows),planned=9600,elapsed_seconds=round(time.time()-start,1),candidates=candidates)

def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args()
 if a.prepare:prepare();return
 schedule=json.loads((OUT/'schedule.json').read_text());ann=json.loads((OUT/'grasp_annotations.json').read_text())[AID]['candidates'];rows=[];start=time.time()
 for ci in range(8):
  with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
   for r in pool.map(run,[(ci,s) for s in schedule]):
    rows.append(r)
    with (OUT/'attempts.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    if len(rows)%20==0:
     summary=summarize(rows,start,ann);tmp=OUT/'summary.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(OUT/'summary.json')
    if len(rows)%240==0:print(json.dumps(dict(completed=len(rows),candidate=ann[ci]['label'],elapsed_seconds=round(time.time()-start,1))),flush=True)
 assert len(rows)==9600 and len({(r['attempt'],r['candidate_index']) for r in rows})==9600
 assert all(r['audit']['passed'] for r in rows if r['success'])
 summary=summarize(rows,start,ann);summary['best_candidates_by_handle']={h:[c['label'] for c in summary['candidates'].values() if c['handle']==h and c['successes']==max(t['successes'] for t in summary['candidates'].values() if t['handle']==h)] for h in ['A_negative_y','B_positive_y']}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));(OUT/'complete.json').write_bytes((OUT/'summary.json').read_bytes());print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()
