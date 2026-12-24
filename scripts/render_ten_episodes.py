"""Render verified episodes in three synchronized columns, then concatenate."""
from pathlib import Path
import os,time,json,subprocess
os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np,mujoco,imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from hybrid_renderer import HybridRenderer
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/episodes_10'
CAT=json.loads((ROOT/'assets/catalog.json').read_text())['assets'];FPS=15;W,H=1280,720
FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
SMALL=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
CAMS=['head_rgb','right_wrist_rgb','room_side'];LABELS=['Unitree head RGB','Right wrist RGB','Room side RGB']
def render(entry,index):
 aid=entry['id'];out=OUT/aid
 if (out/'render_complete.json').exists():return
 m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));m.vis.global_.offwidth=max(m.vis.global_.offwidth,W);m.vis.global_.offheight=max(m.vis.global_.offheight,H);d=mujoco.MjData(m);a=np.load(out/'trajectory.npz')
 bodies=[m.body(n).id for n in ['blue_tote','gray_tote','task_tool']]
 proxy=[g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies or (m.geom_bodyid[g]==0 and (not m.geom(g).name or m.geom(g).name.startswith('table_')))]
 bindings=[{'asset_id':'globalindustrial_318912gy','position':[.46,0,0]},{'asset_id':'uline_s22723blu','body_name':'blue_tote'},{'asset_id':'uline_s22723gr','body_name':'gray_tote'},{'asset_id':aid,'body_name':'task_tool'}]
 h=HybridRenderer(m,bindings,proxy,W,H)
 for cam in CAMS[:2]:(out/cam).mkdir(exist_ok=True)
 writer=imageio.get_writer(out/'three_views.mp4',fps=FPS,codec='libx264',quality=8,macro_block_size=16)
 duration=float(a['time'][-1]+.018);times=np.arange(0,duration,1/FPS);indices=np.minimum(np.searchsorted(a['time'],times),len(a['time'])-1)
 try:
  for n,i in enumerate(indices):
   d.qpos[:]=a['qpos'][i];d.qvel[:]=a['qvel'][i];d.time=float(a['time'][i]);mujoco.mj_forward(m,d)
   canvas=Image.new('RGB',(W*3,H+64),(17,23,31));draw=ImageDraw.Draw(canvas)
   for c,(cam,label) in enumerate(zip(CAMS,LABELS)):
    rgb=h.render(d,cam);im=Image.fromarray(rgb);canvas.paste(im,(W*c,32));draw.text((W*c+12,5),label,font=FONT,fill=(230,235,240))
    if c<2:im.save(out/cam/f'{n:06d}.png')
   text=f"Episode {index+1:02d}/10  |  {aid.replace('_',' ')}  |  {str(a['stage'][i]).replace('_',' ')}  |  {times[n]:.1f} s"
   draw.text((12,H+38),text,font=SMALL,fill=(230,235,240));writer.append_data(np.asarray(canvas))
   if n in [0,int(4*FPS),int(7*FPS),len(indices)-1]:canvas.save(out/f'preview_{n:04d}.jpg')
   if n%60==0:print('RENDER',aid,n,'/',len(indices),flush=True)
 finally:writer.close();h.close()
 np.savez_compressed(out/'rgb_alignment.npz',time=times,trajectory_index=indices,actions=a['actions'][indices],robot_qpos=a['qpos'][indices,:m.jnt_qposadr[m.joint('tool_free').id]])
 (out/'render_complete.json').write_text(json.dumps({'fps':FPS,'frames':len(indices),'size':[W*3,H+64],'cameras':CAMS,'synchronized':True,'rgb_saved':['head_rgb','right_wrist_rgb'],'depth':'Can be rendered from saved full simulation states; not a policy input.'},indent=2))
 print('RENDER_COMPLETE',aid,flush=True)
def main():
 while True:
  for i,e in enumerate(CAT):
   if (OUT/e['id']/'success.json').exists():render(e,i)
  if all((OUT/e['id']/'render_complete.json').exists() for e in CAT):break
  print('WAITING_FOR_REMAINING_VERIFIED_EPISODES',flush=True);time.sleep(30)
 listing=OUT/'concat.txt';listing.write_text(''.join("file '"+str(OUT/e['id']/'three_views.mp4')+"'\n" for e in CAT))
 import imageio_ffmpeg
 subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-f','concat','-safe','0','-i',str(listing),'-c','copy','-movflags','+faststart',str(OUT/'all_10_episodes_three_views.mp4')],check=True)
 (OUT/'video_manifest.json').write_text(json.dumps({'episode_order':[e['id'] for e in CAT],'layout':'head RGB | right wrist RGB | room side RGB','fps':FPS,'episodes':10,'success_checks':[json.loads((OUT/e['id']/'success.json').read_text()) for e in CAT]},indent=2))
 print('ALL_TEN_RENDERED',flush=True)
if __name__=='__main__':main()
