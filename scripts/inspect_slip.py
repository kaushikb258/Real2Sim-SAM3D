from slip_episodes import *
from PIL import Image,ImageDraw
r,m,mesh=build('stanley_stht84401');p=propose('stanley_stht84401',mesh,np.random.default_rng(20270402),0);t=Trial(m,mesh,p);rr=mujoco.Renderer(m,480,640);frames=[];g=p['grasp'];h=g.copy();h[2]=.91;l=g.copy();l[2]=.94
print('P',p,flush=True)
for name,tar,th,f,sec in [('settle',h,0,0,.6),('preshape',h,p['opening'],p['opening'],.5),('approach',g,p['opening'],p['opening'],2),('close',g,p['thumb'],p['finger'],1),('squeeze',g,p['thumb'],p['finger'],.6),('lift',l,p['thumb'],p['finger'],2)]:
 t.run(name,tar,th,f,sec);print(name,'actualgrasp',t.d.site_xpos[t.site],'tool',t.d.xpos[t.tool],'contacts',t.contacts(),'q',t.d.qpos[7:14],flush=True)
 c=mujoco.MjvCamera();c.type=mujoco.mjtCamera.mjCAMERA_FREE;c.lookat[:]=[.32,-.27,.84];c.distance=.4;c.azimuth=135;c.elevation=-30;rr.update_scene(t.d,camera=c);im=Image.fromarray(rr.render().copy());ImageDraw.Draw(im).text((5,5),name,fill='white');frames.append(im)
can=Image.new('RGB',(1920,960))
for i,im in enumerate(frames):can.paste(im,((i%3)*640,(i//3)*480))
can.save(ROOT/'outputs/inspect_slip.jpg');rr.close()
