"""Replay three audited wrench successes with full Gaussian assets."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import json,argparse,time
import numpy as np,mujoco,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import map_coordinates
from hybrid_renderer import HybridRenderer
from digit_visuals import set_camera_near_plane
ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'outputs/digit_stanley_wrench_best2_24000';OUT=SOURCE/'rendered_successes';W,H=1280,720;FPS=10
class CachedFisheye:
 def __init__(self,renderer,m,d,size=720):
  self.renderer=renderer;self.size=size;self.faces=[];yy,xx=np.mgrid[:size,:size];u=(xx+.5-size/2)/(size/2);v=-(yy+.5-size/2)/(size/2);rho=np.hypot(u,v);theta=rho*np.pi/2;rays=np.stack([np.sin(theta)*u/np.maximum(rho,1e-12),np.sin(theta)*v/np.maximum(rho,1e-12),-np.cos(theta)],-1)
  forward=np.array([np.cos(np.pi/12),0,np.sin(np.pi/12)]);right=np.array([0.,-1,0]);up=np.cross(right,forward);rays=rays@np.column_stack([right,up,-forward]).T;depth=np.full((size,size),-np.inf);base=m.body('genrobot_base').id
  for face in ['front','back','right','left','up','down']:
   name='wrist_cube_'+face;cid=m.camera(name).id;R=d.xmat[base].reshape(3,3).T@d.cam_xmat[cid].reshape(3,3);cr=rays@R;z=-cr[...,2];x=cr[...,0]/np.maximum(z,1e-9);y=cr[...,1]/np.maximum(z,1e-9);mask=(rho<=1)&(z>depth)&(z>0)&(np.abs(x)<=1+1e-7)&(np.abs(y)<=1+1e-7);coords=np.array([(1-y[mask])*size/2-.5,(1+x[mask])*size/2-.5]);depth[mask]=z[mask]
   if mask.any():self.faces.append((name,mask,coords))
 def render(self,d):
  out=np.zeros((self.size,self.size,3),np.uint8)
  for name,mask,coords in self.faces:
   img=self.renderer.render(d,name)
   for ch in range(3):out[...,ch][mask]=map_coordinates(img[...,ch],coords,order=1,mode='nearest')
  return out

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--preview-only',action='store_true');args=parser.parse_args();OUT.mkdir(exist_ok=True)
 rows=[json.loads(l) for l in (SOURCE/'attempts.jsonl').read_text().splitlines()]
 results=[];used_locations=set()
 for ci in [0,1,0]:
  row=next(r for r in rows if r.get('success') and r['winning_candidate']==ci and r['location_id'] not in used_locations)
  used_locations.add(row['location_id'])
  result=next(r for r in row['candidate_results'] if r['candidate_index']==ci and r['success'])
  assert result['audit']['passed']
  results.append(result)
 folders=[SOURCE/r['asset_id']/f"attempt_{r['attempt']:04d}"/f"candidate_{r['candidate_index']}" for r in results]
 m=mujoco.MjModel.from_xml_path(str(folders[0]/'scene.xml'));set_camera_near_plane(m);m.vis.global_.offwidth=W;m.vis.global_.offheight=H;d=mujoco.MjData(m)
 bodies=[m.body(n).id for n in ['blue_tote','gray_tote','task_tool']];proxy=[g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies or (m.geom_bodyid[g]==0 and m.geom(g).name.startswith('table_'))]
 bindings=[dict(asset_id='globalindustrial_318912gy',position=[.46,0,0]),dict(asset_id='uline_s22723blu',body_name='blue_tote'),dict(asset_id='uline_s22723gr',body_name='gray_tote'),dict(asset_id='stanley_90_947',body_name='task_tool')]
 h=HybridRenderer(m,bindings,proxy,W,H);cube=HybridRenderer(m,bindings,proxy,H,H);first=np.load(folders[0]/'trajectory.npz');d.qpos[:]=first['qpos'][0];mujoco.mj_forward(m,d);fish=CachedFisheye(cube,m,d);side='current_overview' if mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,'current_overview')>=0 else 'room_side'
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',23);small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
 writer=None if args.preview_only else imageio.get_writer(OUT/'three_successes_chin_wrist_side_60s.mp4',fps=FPS,codec='libx264',quality=8,macro_block_size=16,ffmpeg_params=['-movflags','+faststart'])
 manifest=[];frames=0;start=time.time()
 try:
  for ei,(folder,result) in enumerate(zip(folders,results)):
   states=np.load(folder/'trajectory.npz');stage=states['stage'];ts=states['time'];preview={}
   for label in ['close','hold','transfer','release','final_settle']:
    ii=np.where(stage==label)[0]
    if len(ii):preview[label]=int(ii[-1] if label in ['close','hold','final_settle'] else ii[len(ii)//2])
   if args.preview_only:indices=list(preview.values());times=ts[indices]
   else:times=np.linspace(ts[0],ts[-1],200);indices=np.minimum(np.searchsorted(ts,times),len(ts)-1)
   alignment=[]
   for frame,(i,t) in enumerate(zip(indices,times)):
    d.qpos[:]=states['qpos'][i];d.qvel[:]=states['qvel'][i];d.time=float(ts[i]);mujoco.mj_forward(m,d)
    chin=h.render(d,'chin_rgb');wrist=fish.render(d);room=h.render(d,side);canvas=Image.new('RGB',(W*3,800),(17,23,31));draw=ImageDraw.Draw(canvas)
    for col,(label,rgb) in enumerate(zip(['Digit chin RGB','Right wrist fisheye RGB (180 deg assumed)','Elevated room-side RGB'],[chin,wrist,room])):
     canvas.paste(Image.fromarray(rgb),(col*W+(280 if col==1 else 0),48));draw.text((col*W+16,12),label,font=font,fill='white')
    draw.text((16,774),f"Episode {ei+1}/3 | pose {result['attempt']} | {result['grasp_candidate']['label']} | {str(stage[i]).replace('_',' ')} | simulation {t:.1f} s | sped up | 0.17 kg simulated wrench | 40 N nominal setting",font=small,fill='white')
    if args.preview_only:
     label=list(preview)[frame];canvas.save(OUT/f'episode_{ei+1}_{label}.jpg',quality=94)
    else:writer.append_data(np.asarray(canvas));alignment.append((frames,float(ts[i]),int(i)));frames+=1
    if frame%50==0:print(json.dumps(dict(episode=ei+1,frame=frame,of=len(indices),total_frames=frames,elapsed_s=round(time.time()-start))),flush=True)
   if not args.preview_only:np.savez_compressed(OUT/f'episode_{ei+1}_alignment.npz',video_frame=[a[0] for a in alignment],simulation_time=[a[1] for a in alignment],trajectory_index=[a[2] for a in alignment])
   manifest.append(dict(episode=ei+1,source=str(folder),pose=result['attempt'],candidate=result['candidate_index'],duration_s=float(ts[-1]),frames=len(indices),audit=result['audit']))
 finally:
  if writer is not None:writer.close()
  cube.close();h.close()
 (OUT/('preview_manifest.json' if args.preview_only else 'render_complete.json')).write_text(json.dumps(dict(episodes=manifest,frames=frames,fps=FPS,resolution=[3840,800],layout='chin RGB | wrist fisheye RGB | elevated room-side RGB',real_time=False,playback_note='Each complete episode compressed to 20 seconds; three sequential episodes total 60 seconds',all_available_gaussian_points=True,camera_calibration='Frozen scene cameras retained; fisheye assumed 180deg',side_camera=side),indent=2))
 print('COMPLETE',flush=True)
if __name__=='__main__':main()
