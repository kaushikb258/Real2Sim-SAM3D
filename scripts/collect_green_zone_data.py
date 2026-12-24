"""Collect fresh audited physics demonstrations; RGB/export is a separate stage.
No training or repository publication is performed here.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import argparse, collections, concurrent.futures, hashlib, json, multiprocessing, shutil, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/green_zone_6000_v1'
ITEMS={
 'screwdriver':('stanley_stht60039','digit_xy_yaw_24000',1),
 'pliers':('dewalt_dwht82821','digit_dewalt_best3_24000',3),
 'wrench':('stanley_90_947','digit_stanley_wrench_best2_24000',2),
}
SEED=202612206000

def dump(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def split(x,y):
    cell=(int(np.floor(x/.02)),int(np.floor(y/.02)))
    bucket=int(hashlib.sha256(f'{SEED}:{cell}'.encode()).hexdigest()[:8],16)%10
    return 'validation' if bucket==0 else 'test' if bucket==1 else 'train'

def prepare():
    OUT.mkdir(exist_ok=False)
    (OUT/'source').mkdir()
    for p in (ROOT/'scripts').glob('*.py'):shutil.copy2(p,OUT/'source'/p.name)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/'source').glob('*.py')}
    dump(OUT/'source_hashes.json',hashes)
    for name,(aid,source,nc) in ITEMS.items():
        src=ROOT/'outputs'/source;dest=OUT/name;dest.mkdir();(dest/'scenes').mkdir()
        for f in ['fixed_home.json','grasp_annotations.json','protocol.json']:
            if (src/f).exists():shutil.copy2(src/f,dest/f)
        # Determine asset ID from actual frozen scene (do not assume catalog spelling).
        scenes=list((src/'scenes').glob('*.xml'));assert len(scenes)==1
        actual=scenes[0].stem;assert actual==aid,(actual,aid)
        shutil.copy2(scenes[0],dest/'scenes'/scenes[0].name)
        rows=[json.loads(l) for l in (src/'attempts.jsonl').read_text().splitlines()]
        total=collections.Counter(r['location_id'] for r in rows)
        wins=collections.Counter(r['location_id'] for r in rows if r['success'])
        anchors=[]
        for r in rows:
            if not r['success']:continue
            s=r['spawn'];loc=r['location_id']
            anchors.append(dict(source_attempt=r['attempt'],source_location=loc,
                plot_x=s['plot_x'],plot_y=s['plot_y'],yaw_deg=s['yaw_deg'],z=s['position'][2],
                empirical_xy_fraction=wins[loc]/total[loc],split=split(s['plot_x'],s['plot_y'])))
        failures=[{k:r['spawn'][k] for k in ['plot_x','plot_y','yaw_deg']} for r in rows if not r['success']]
        dump(dest/'anchors.json',anchors);dump(dest/'failed_support.json',failures)
        dump(dest/'collection_protocol.json',dict(asset_id=aid,target_successes=2000,source=str(src),
            candidates=nc,seed=SEED+list(ITEMS).index(name)*1000000,source_successes=len(anchors),
            split_counts=dict(collections.Counter(a['split'] for a in anchors)),
            sampling='Uniform training XY anchor location, then uniform successful yaw anchor; fresh XY within 2 mm disk and yaw within +/-2 degrees. Reject proposals nearer observed failure than success in periodic scaled XY/yaw metric. Do not cross predeclared 20mm split cells; reserve validation/test cells.',
            metric_scales=[.005,.005,5.],rgb_status='pending rendering and dataset export',
            action_semantics='13 desired joint angles recorded at native teacher cadence; first 7 arm and 6 coupled finger coordinates. Actuator controls stored separately. No image or action time compression.',
            input_policy='RGB chin and wrist plus robot proprioception and task text; object pose privileged replay only',
            success='Full pick, transport, release and settled destination containment, unchanged controller criteria; failures retained separately',
            training='not started; JAX pi0.5 LoRA after all 6000 datasets validated and GitHub push'))
    dump(OUT/'plan.json',dict(target_per_item=2000,target_total=6000,order=['collect_and_validate','push_simulator_to_github','pi05_lora_training'],training_started=False,github_destination='deferred by user',gpu='one RTX 5090',status='physics collection prepared; rendering/export pending'))

def worker_init(name):
    global BASE,ITEM,DEST,AID,NC
    ITEM=name;AID,_,NC=ITEMS[name];DEST=OUT/name
    if name=='screwdriver':
        import study_uniform_1000_lean15 as BASE
        BASE.OUT=DEST;BASE.init()
        original=BASE.episode
        original_screen=BASE.screen_refined
        latest_check={}
        def checked_screen(*args,**kwargs):
            result=original_screen(*args,**kwargs);latest_check.clear();latest_check.update(result);return result
        BASE.screen_refined=checked_screen
        def audited_episode(*args,**kwargs):
            e=original(*args,**kwargs);execute=e.execute
            def audited_execute():
                r=execute()
                if r.get('success'):
                    import study_other_tools_2000 as checks
                    r['audit']=checks.audit(e,dict(r,planning=latest_check))
                return r
            e.execute=audited_execute;return e
        BASE.episode=audited_episode
    else:
        if name=='pliers':import study_dewalt_bend_400 as controller
        else:import study_stanley_wrench_400 as controller
        BASE=controller.base;BASE.OUT=DEST

def run_one(s):
    folder=DEST/AID/f"attempt_{s['attempt']:04d}"
    # A durable outer record is authoritative; preserve interrupted candidates on restart.
    marker=folder/'collection_result.json'
    if marker.exists():return json.loads(marker.read_text())
    if folder.exists():
        interrupted=DEST/'interrupted';interrupted.mkdir(exist_ok=True)
        folder.rename(interrupted/f"{folder.name}_{time.time_ns()}")
    results=[]
    for ci in range(NC):
        r=BASE.run(s) if ITEM=='screwdriver' else BASE.candidate_run(AID,s,ci)
        results.append(r)
        if r['success'] or r['reason'] in ['initial_boundary_clearance','settled_boundary_clearance']:break
    win=next((i for i,r in enumerate(results) if r['success']),None)
    trajectory=None
    if win is not None:
        r=results[win];assert r['audit']['passed'] and r.get('settled') and r.get('released') and not r.get('artificial_attachment')
        episode=folder if ITEM=='screwdriver' else folder/f'candidate_{win}'
        with np.load(episode/'trajectory.npz') as data:
            t=data['time'];q=data['qpos'];a=data['actions']
            assert t[0]==0 and np.all(np.diff(t)>0) and q.shape[0]==a.shape[0]==len(t)
            assert a.shape[1]==13 and np.isfinite(q).all() and np.isfinite(a).all()
        trajectory=str(episode)
    record=dict(attempt=s['attempt'],proposal=s,success=win is not None,winning_candidate=win,
        trajectory=trajectory,reason=results[-1]['reason'],candidate_results=results,rgb_status='pending')
    dump(marker,record);return record

class Proposer:
    def __init__(self,name):
        self.name=name;self.dest=OUT/name
        self.anchors=json.loads((self.dest/'anchors.json').read_text())
        self.locations=collections.defaultdict(list)
        for a in self.anchors:
            if a['split']=='train':self.locations[a['source_location']].append(a)
        self.ids=sorted(self.locations)
        def tree(rows):
            xyz=np.array([[r['plot_x']/.005,r['plot_y']/.005,r['yaw_deg']/5] for r in rows])
            return cKDTree(np.concatenate([xyz+[0,0,d] for d in [-72,0,72]]))
        self.good=tree(self.anchors);self.bad=tree(json.loads((self.dest/'failed_support.json').read_text()))
    def proposal(self,attempt):
        seed=SEED+list(ITEMS).index(self.name)*1000000+attempt
        rng=np.random.default_rng(seed)
        for _ in range(10000):
            loc=int(rng.choice(self.ids));choices=self.locations[loc];anchor=choices[int(rng.integers(len(choices)))]
            radius=.002*np.sqrt(rng.random());angle=rng.uniform(0,2*np.pi)
            x=anchor['plot_x']+radius*np.cos(angle);y=anchor['plot_y']+radius*np.sin(angle);yaw=(anchor['yaw_deg']+rng.uniform(-2,2))%360
            if split(x,y)!='train' or not (.02<=x<=.25 and -.15<=y<=.1):continue
            v=[x/.005,y/.005,yaw/5]
            if self.bad.query(v)[0]<=self.good.query(v)[0]:continue
            theta=np.deg2rad(yaw)
            return dict(attempt=attempt,seed=seed,planner_seed=seed,location_id=attempt,angle_index=0,
                plot_x=float(x),plot_y=float(y),yaw_deg=float(yaw),position=[float(.45+y),float(.1648-x),anchor['z']],
                quaternion_wxyz=[float(np.cos(theta/2)),0.,0.,float(np.sin(theta/2))],anchor=anchor,split='train')
        raise RuntimeError('No supported fresh proposal after 10000 draws')

def collect(name,target,cap):
    dest=OUT/name;aid=ITEMS[name][0]
    rows=[json.loads(p.read_text()) for p in sorted((dest/aid).glob('attempt_*/collection_result.json'))]
    assert len({r['attempt'] for r in rows})==len(rows)
    done={r['attempt'] for r in rows};next_id=max(done,default=-1)+1
    successes=sum(r['success'] for r in rows);proposer=Proposer(name);start=time.time()
    def summary(status):
        value=dict(item=name,attempts=len(rows),successful_physics_episodes=sum(r['success'] for r in rows),
            target=2000,current_run_target=target,status=status,rgb_export_status='pending',elapsed_this_run_s=round(time.time()-start,1),
            reasons=dict(collections.Counter(r['reason'] for r in rows)))
        dump(dest/'collection_summary.json',value);print(json.dumps(value),flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn'),initializer=worker_init,initargs=(name,)) as pool:
        while successes<target and len(rows)<cap:
            if shutil.disk_usage(OUT).free<100*1024**3:raise RuntimeError('Free storage below 100 GiB reserve')
            batch=[proposer.proposal(next_id+i) for i in range(min(2,target-successes,cap-len(rows)))]
            next_id+=len(batch)
            for s in batch:dump(dest/f"proposal_{s['attempt']:05d}.json",s)
            for r in pool.map(run_one,batch):
                rows.append(r);successes+=int(r['success'])
                with (dest/'collection_attempts.jsonl').open('a') as f:f.write(json.dumps(r)+'\n');f.flush();os.fsync(f.fileno())
                summary('collecting physics trajectories')
    summary('physics target reached; RGB/export pending' if successes>=target else 'attempt cap reached; needs review')
    dump(dest/'successful_episodes.json',[dict(attempt=r['attempt'],path=r['trajectory'],winning_candidate=r['winning_candidate']) for r in rows if r['success']])
    if successes<target:raise RuntimeError('Attempt cap reached before requested success count')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--item',choices=ITEMS);parser.add_argument('--target',type=int,default=2000);parser.add_argument('--attempt-cap',type=int,default=20000)
    args=parser.parse_args()
    if args.prepare:prepare()
    else:
        assert args.item and 0<args.target<=2000
        collect(args.item,args.target,args.attempt_cap)
