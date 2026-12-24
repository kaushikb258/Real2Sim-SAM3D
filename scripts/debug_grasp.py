from generate_episodes import *
import imageio.v2 as imageio
from PIL import Image,ImageDraw
import sys
id=sys.argv[1];root,m,mesh=build(id);rng=np.random.default_rng(55);p=None
while p is None:p=proposal(id,mesh,rng,0)
angle=np.deg2rad(30);p['R']=np.array([[0,0,1],[-np.sin(angle),np.cos(angle),0],[-np.cos(angle),-np.sin(angle),0]],float);p['opening']=.7;p['site']=np.array([.153,.06,0]);p['position'][0]+=.27-p['grasp'][0];p['grasp'][0]=.27;p['grasp'][2]=BASE+.005;p['thumb']=.95;p['finger']=.4;p['td']=.4;p['fd']=1.3;p['pinch']=True
t=Trial(m,mesh,p)
print('proposal',p,flush=True);frames=[]
rr=mujoco.Renderer(m,480,640)
for name,target,th,f,sec in [('settle',[*p['grasp'][:2],.91],0,0,.6),('preshape',[*p['grasp'][:2],.91],p['opening'],p['opening'],.5),('approach',p['grasp'],p['opening'],p['opening'],2),('close',p['grasp'],p['thumb'],p['finger'],1),('lift',[*p['grasp'][:2],.94],p['thumb'],p['finger'],2)]:
 t.run(name,target,th,f,sec)
 print(name,'tool',t.d.xpos[t.tool],'grasp',t.d.site_xpos[t.site],'hand',t.d.qpos[7:14],'contact',t.contacts(),'stage',t.stages[-1],flush=True)
 camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE;camera.lookat[:]=[.33,-.28,.85];camera.distance=.45;camera.azimuth=135;camera.elevation=-30
 rr.update_scene(t.d,camera=camera);im=Image.fromarray(rr.render().copy());ImageDraw.Draw(im).text((10,10),name,fill='white');frames.append(im)
can=Image.new('RGB',(1920,960))
for i,im in enumerate(frames):can.paste(im,((i%3)*640,(i//3)*480))
can.save(ROOT/'outputs'/f'debug_{id}.jpg');rr.close()
