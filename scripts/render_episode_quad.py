"""Review-only 2x2 video from recorded RGB and replay-derived RGB-D point clouds."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,json,tarfile,time
from pathlib import Path
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from digit_visuals import set_camera_near_plane
from preview_hybrid_depth import PreviewHybridDepthRenderer
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'outputs/green_zone_6000_v1'
OUT=ROOT/'outputs/pick_place_quad_previews/v4'
W,H=640,360

def cloud(renderer,m,d,phase):
    points=[];colors=[]
    cameras=[]
    for az,el in [(0,-28),(35,-38),(-35,-38),(90,-60)]:
        camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:]=[.18,0,1.0];camera.distance=2.2;camera.azimuth=az;camera.elevation=el
        cameras.append(camera)
    camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE
    target=np.array([.12,0,1.05]);eye=np.array([1.10,.32*np.sin(2*np.pi*phase),2.45]);delta=eye-target
    camera.lookat[:]=target;camera.distance=np.linalg.norm(delta)
    camera.azimuth=np.rad2deg(np.arctan2(delta[1],delta[0]));camera.elevation=-np.rad2deg(np.arctan2(delta[2],np.linalg.norm(delta[:2])))
    cameras.append(camera)
    for camera in cameras:
        rgb,depth,surface_valid,pos,forward,up=renderer.render(d,camera)
        right=np.cross(forward,up)
        hh,ww=depth.shape;yy,xx=np.mgrid[:hh,:ww]
        z=depth;f=hh/(2*np.tan(np.deg2rad(m.vis.global_.fovy)/2))
        xyz=pos+z[...,None]*(forward+((xx+.5-ww/2)/f)[...,None]*right-((yy+.5-hh/2)/f)[...,None]*up)
        valid=surface_valid & np.isfinite(z) & (z>0) & (z<12)
        points.append(xyz[valid]);colors.append(rgb[valid])
    return np.concatenate(points),np.concatenate(colors)

def project(points,colors,phase):
    # Actual moving virtual camera; scene points stay in world coordinates.
    eye=np.array([1.10,.32*np.sin(2*np.pi*phase),2.45]);target=np.array([.12,0,1.05])
    forward=target-eye;forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,0,1.]);right/=np.linalg.norm(right);up=np.cross(right,forward)
    rel=points-eye;z=rel@forward;f=H/(2*np.tan(np.deg2rad(58)/2))
    # Dense depth-tested point splats, supersampled 2x for stable edges.
    sw,sh=W*2,H*2;f*=2
    x=np.rint(sw/2+f*(rel@right)/z).astype(int);y=np.rint(sh/2-f*(rel@up)/z).astype(int)
    valid=(z>.01)&(x>=1)&(x<sw-2)&(y>=1)&(y<sh-2)
    x=x[valid];y=y[valid];z=z[valid];c=colors[valid]
    # 2x2 samples are subpixel surfels at final resolution, not mesh triangles.
    flat=np.concatenate([(y+dy)*sw+x+dx for dx,dy in [(0,0),(1,0),(0,1),(1,1)]])
    zz=np.tile(z,4);cc=np.tile(c,(4,1))
    nearest=np.full(sh*sw,np.inf);np.minimum.at(nearest,flat,zz);sel=np.flatnonzero(zz==nearest[flat])
    canvas=np.full((sh*sw,3),[20,27,36],dtype=np.uint8);canvas[flat[sel]]=cc[sel]
    canvas=np.asarray(Image.fromarray(canvas.reshape(sh,sw,3)).resize((W,H),Image.Resampling.LANCZOS))
    return canvas,eye

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--item',default='screwdriver');parser.add_argument('--episode',type=int,default=0);parser.add_argument('--sequence-index',type=int,default=1);parser.add_argument('--stills',action='store_true');parser.add_argument('--speed',type=float,default=1363/600);args=parser.parse_args();assert args.speed>0
    folder=DATA/args.item/'episodes'/f'episode_{args.episode:05d}'
    meta=json.loads((folder/'metadata.json').read_text());ready=json.loads((folder/'READY.json').read_text());assert ready['verified'] and ready['full_pick_and_place']
    replay=np.load(folder/'privileged_replay.npz');alignment=np.load(folder/'robot_state_actions.npz')
    indices=alignment['image_to_state_index'];times=alignment['image_timestamps'];assert np.array_equal(times,replay['time'][indices])
    m=mujoco.MjModel.from_xml_path(meta['scene']);set_camera_near_plane(m);m.vis.global_.offwidth=960;m.vis.global_.offheight=720;m.vis.global_.fovy=75
    d=mujoco.MjData(m)
    bodies=[m.body(n).id for n in ['blue_tote','gray_tote','task_tool']]
    proxy=[g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies or (m.geom_bodyid[g]==0 and m.geom(g).name.startswith('table_'))]
    bindings=[dict(asset_id='globalindustrial_318912gy',position=[.46,0,0]),dict(asset_id='uline_s22723blu',body_name='blue_tote'),dict(asset_id='uline_s22723gr',body_name='gray_tote'),dict(asset_id=meta['asset'],body_name='task_tool')]
    renderer=PreviewHybridDepthRenderer(m,bindings,proxy,960,720)
    OUT.mkdir(parents=True,exist_ok=True);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20);small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    selected=range(len(indices))
    if args.stills:
        stages=replay['stage'][indices];selected=[]
        for stage in ['approach','hold','transfer','release','final_settle']:
            found=np.where(stages==stage)[0]
            if len(found):selected.append(int(found[len(found)//2]))
        selected=sorted(set([0,*selected,len(indices)-1]))
    video=OUT/f'{args.item}_episode_{args.episode:05d}_quad_preview.mp4';writer=None
    if not args.stills:writer=imageio.get_writer(video,fps=10*args.speed,codec='libx264',quality=8,macro_block_size=16,ffmpeg_params=['-movflags','+faststart'])
    eyes=[];counts=[];started=time.time()
    try:
        with tarfile.open(folder/'rgb.tar') as archive:
            for frame in selected:
                i=int(indices[frame]);d.qpos[:]=replay['qpos'][i];d.qvel[:]=replay['qvel'][i];d.time=float(times[frame]);mujoco.mj_forward(m,d)
                points,colors=cloud(renderer,m,d,float(times[frame]/times[-1]));pc,eye=project(points,colors,float(times[frame]/times[-1]));eyes.append(eye.tolist());counts.append(len(points))
                canvas=Image.new('RGB',(1296,832),(11,17,24));draw=ImageDraw.Draw(canvas)
                labels=['Chin RGB','Wrist fisheye RGB','Side-view RGB','Point cloud | elevated front view']
                views=[]
                for name in ['chin_rgb','wrist_fisheye','side_rgb']:
                    with Image.open(archive.extractfile(f'{name}/{frame:06d}.jpg')) as image:views.append(image.convert('RGB').copy())
                views.append(Image.fromarray(pc))
                for panel,(label,img) in enumerate(zip(labels,views)):
                    x=8+(panel%2)*648;y=8+(panel//2)*400
                    draw.text((x+10,y+5),label,font=font,fill=(231,238,245))
                    canvas.paste(img,(x+(W-img.width)//2,y+34))
                stage=str(replay['stage'][i]).replace('_',' ')
                draw.text((18,810),f'{args.item.capitalize()} | Episode {args.sequence_index}/2 | {times[frame]:05.1f} s | {stage} | {args.speed:.2f}x speed | simulated point cloud',font=small,fill=(189,204,216))
                if args.stills:canvas.save(OUT/f'{args.item}_quad_frame_{frame:04d}.jpg',quality=94)
                else:writer.append_data(np.asarray(canvas))
                if frame%100==0:print(json.dumps(dict(frame=frame,total=len(indices),elapsed_s=round(time.time()-started,1))),flush=True)
    finally:
        if writer is not None:writer.close()
        renderer.close()
    if not args.stills:
        (OUT/f'{args.item}_episode_{args.episode:05d}_quad_manifest.json').write_text(json.dumps(dict(source=str(folder),video=str(video),frames=len(indices),fps=10*args.speed,playback_speed=args.speed,video_duration_s=len(indices)/(10*args.speed),source_duration_s=float(times[-1]),success_audit=meta['audit'],depth_source='Hybrid RGB and expected Gaussian surface depth from the original visual assets, plus native room/robot depth; five 960x720 replay views including the output viewpoint, 2x supersampled point projection',pointcloud='Colored discrete world-space samples, depth-tested point projection; expected-depth reconstruction, not measured RealSense depth',point_counts_range=[min(counts),max(counts)],camera_eye_per_frame=eyes,approval_status='preview awaiting user approval',audio=False),indent=2))
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
