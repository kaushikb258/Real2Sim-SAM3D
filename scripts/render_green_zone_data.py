"""Save synchronized three-view RGB images and native robot/action data.
10 Hz RGB; unmodified native-rate state/actions. Never speed up training data.
"""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import argparse, hashlib, io, json, shutil, tarfile, time
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image
from hybrid_renderer import HybridRenderer
from render_wrench_successes import CachedFisheye
from digit_visuals import set_camera_near_plane
from collect_green_zone_data import OUT,ITEMS,dump

class Renderer:
    def __init__(self,item):
        self.item=item;self.aid=ITEMS[item][0]
        self.m=mujoco.MjModel.from_xml_path(str(OUT/item/'scenes'/f'{self.aid}.xml'))
        m=self.m;set_camera_near_plane(m);m.vis.global_.offwidth=640;m.vis.global_.offheight=360
        self.d=mujoco.MjData(m)
        bodies=[m.body(n).id for n in ['blue_tote','gray_tote','task_tool']]
        proxy=[g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies or (m.geom_bodyid[g]==0 and m.geom(g).name.startswith('table_'))]
        bindings=[dict(asset_id='globalindustrial_318912gy',position=[.46,0,0]),dict(asset_id='uline_s22723blu',body_name='blue_tote'),dict(asset_id='uline_s22723gr',body_name='gray_tote'),dict(asset_id=self.aid,body_name='task_tool')]
        self.rgb=HybridRenderer(m,bindings,proxy,640,360);self.cube=HybridRenderer(m,bindings,proxy,360,360)
        self.side='current_overview' if mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,'current_overview')>=0 else 'room_side'
        self.fish=None
    def close(self):self.cube.close();self.rgb.close()
    def render(self,record):
        source=Path(record['trajectory']);dest=OUT/self.item/'episodes'/f"episode_{record['attempt']:05d}"
        dest.mkdir(parents=True,exist_ok=True)
        if (dest/'READY.json').exists():return
        if shutil.disk_usage(OUT).free<100*1024**3:raise RuntimeError('Storage below 100 GiB reserve')
        raw=np.load(source/'trajectory.npz');t=raw['time'];q=raw['qpos'];v=raw['qvel'];actions=raw['actions']
        # Select actual replay timestamps; retain final release/settling observation.
        indices=np.unique(np.r_[np.searchsorted(t,np.arange(0,t[-1],.1)),len(t)-1])
        assert np.all(indices<len(t)) and np.all(np.diff(t[indices])>0)
        m=self.m;d=self.d;d.qpos[:]=q[0];mujoco.mj_forward(m,d)
        if self.fish is None:self.fish=CachedFisheye(self.cube,m,d,size=360)
        camera_names=['chin_rgb',self.side]+['wrist_cube_'+s for s in ['front','back','right','left','up','down']]
        camera_ids=[m.camera(n).id for n in camera_names];positions=[];rotations=[]
        archive=dest/'rgb.partial.tar';start=time.time()
        with tarfile.open(archive,'w') as tar:
            for frame,i in enumerate(indices):
                d.qpos[:]=q[i];d.qvel[:]=v[i];d.time=float(t[i]);mujoco.mj_forward(m,d)
                views={'chin_rgb':self.rgb.render(d,'chin_rgb'),'wrist_fisheye':self.fish.render(d),'side_rgb':self.rgb.render(d,self.side)}
                for name,rgb in views.items():
                    assert rgb.dtype==np.uint8 and rgb.ndim==3 and rgb.shape[2]==3
                    buffer=io.BytesIO();Image.fromarray(rgb).save(buffer,format='JPEG',quality=95,subsampling=0)
                    payload=buffer.getvalue();info=tarfile.TarInfo(f'{name}/{frame:06d}.jpg');info.size=len(payload);tar.addfile(info,io.BytesIO(payload))
                    if frame==len(indices)//2:Image.fromarray(rgb).save(dest/f'preview_{name}.jpg',quality=95)
                positions.append(d.cam_xpos[camera_ids].copy());rotations.append(d.cam_xmat[camera_ids].copy())
        # Every command at t[j] was applied during (t[j-1], t[j]]. Preserve that interval explicitly.
        np.savez_compressed(dest/'robot_state_actions.npz',timestamps=t,robot_joint_positions=q[:,:13],robot_joint_velocities=v[:,:13],
            applied_joint_targets=actions,actuator_controls=raw['actuator_controls'],
            action_interval_start=t[:-1],action_interval_end=t[1:],interval_joint_targets=actions[1:],
            image_timestamps=t[indices],image_to_state_index=indices,stage=raw['stage'],
            camera_positions=np.array(positions),camera_rotations=np.array(rotations))
        shutil.copy2(source/'trajectory.npz',dest/'privileged_replay.npz')
        dump(dest/'metadata.json',dict(item=self.item,asset=self.aid,source=str(source),attempt=record['attempt'],proposal=record['proposal'],
            instruction=f'Pick up the {self.item} from the blue tote and place it in the gray tote.',
            accepted_release='Release/drop into destination allowed; object must settle fully inside. Gentle set-down not required.',
            saved_views=['chin_rgb','wrist_fisheye','side_rgb'],policy_views=['chin_rgb','wrist_fisheye'],
            policy_state='13 robot joint positions; no object state',side_view_use='review only; excluded from policy inputs',
            dimensions=dict(chin_rgb=[640,360],wrist_fisheye=[360,360],side_rgb=[640,360]),
            image_format='JPEG quality95 4:4:4 in rgb.tar; ordered per view',rgb_hz=10,native_state_action_hz=50,
            temporal_alignment='image_timestamps and image_to_state_index refer to exact replay states. Actions at recorded end-time applied over preceding interval; future action targets start after observation time. Native-rate actions retained, not decimated.',
            cameras=dict(names=camera_names,fovy=m.cam_fovy[camera_ids].tolist(),wrist_projection='180 degree equidistant fisheye, same frozen cubemap calibration as study preview',extrinsic_convention='MuJoCo world camera position and local-to-world rotation'),
            depth_saved=False,depth_future='Re-render simulation depth from privileged_replay.npz plus frozen scene/assets and calibration; not measured sensor depth',
            scene=str(OUT/self.item/'scenes'/f'{self.aid}.xml'),audit=record['candidate_results'][record['winning_candidate']]['audit'],
            training_status='Not trained; policy dataset adapter and closed-loop validation required'))
        # Verify complete three-view archive and all saved alignment arrays before publishing READY.
        with tarfile.open(archive) as tar:
            members=tar.getmembers();assert len(members)==3*len(indices)
            for member in members:
                with Image.open(tar.extractfile(member)) as image:image.verify()
        with np.load(dest/'robot_state_actions.npz') as data:
            assert np.array_equal(data['image_timestamps'],data['timestamps'][data['image_to_state_index']])
            assert data['robot_joint_positions'].shape==(len(t),13)
            assert np.isfinite(data['interval_joint_targets']).all()
        archive.replace(dest/'rgb.tar')
        dump(dest/'READY.json',dict(verified=True,frames_per_view=len(indices),views=3,native_state_records=len(t),duration_s=float(t[-1]),
            render_seconds=round(time.time()-start,1),rgb_bytes=(dest/'rgb.tar').stat().st_size,full_pick_and_place=True))
        print(json.dumps(dict(item=self.item,attempt=record['attempt'],status='three-view episode READY',frames=len(indices),seconds=round(time.time()-start,1))),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--item',choices=ITEMS,required=True);p.add_argument('--limit',type=int);args=p.parse_args()
    renderer=Renderer(args.item);n=0
    try:
        for path in sorted((OUT/args.item/ITEMS[args.item][0]).glob('attempt_*/collection_result.json')):
            record=json.loads(path.read_text())
            if record['success']:
                renderer.render(record);n+=1
                if args.limit and n>=args.limit:break
    finally:renderer.close()
    ready=list((OUT/args.item/'episodes').glob('episode_*/READY.json'))
    dump(OUT/args.item/'rgb_summary.json',dict(ready_episodes=len(ready),target=2000,views=['chin_rgb','wrist_fisheye','side_rgb'],depth_saved=False))
if __name__=='__main__':main()
