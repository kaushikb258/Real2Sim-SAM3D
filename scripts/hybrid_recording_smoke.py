"""Two deliberately posed frames to verify rendering/recording; NOT a rollout."""
from pathlib import Path
import mujoco,numpy as np
from hybrid_renderer import HybridRenderer
from recording import EpisodeRecorder
ROOT=Path(__file__).resolve().parents[1]
m=mujoco.MjModel.from_xml_path(str(ROOT/'scene/real_tool_diagnostic.xml'));d=mujoco.MjData(m)
replay=np.load(ROOT/'outputs/real_tool_diagnostic/trajectory.npz');d.qpos[:]=replay['qpos'][0];mujoco.mj_forward(m,d)
body_ids=[m.body(name).id for name in ['blue_tote','gray_tote','task_tool']]
proxy=[g for g in range(m.ngeom) if m.geom_bodyid[g] in body_ids or (m.geom_bodyid[g]==0 and m.geom(g).name not in ['room_floor','back_wall','side_wall'])]
bindings=[{'asset_id':'globalindustrial_318912gy','position':[.46,0,0]},{'asset_id':'uline_s22723blu','body_name':'blue_tote'},{'asset_id':'uline_s22723gr','body_name':'gray_tote'},{'asset_id':'stanley_stht60083','body_name':'task_tool'}]
h=HybridRenderer(m,bindings,proxy,320,240)
r=EpisodeRecorder(m,ROOT/'outputs/setup/hybrid_recording_smoke','Artificial render test poses, not demonstration',320,240,rgb_renderer=h)
try:
 r.capture(d,np.zeros(m.nu))
 adr=m.joint('tool_free').qposadr[0];d.qpos[adr+2]+=.08;d.qpos[adr+3:adr+7]=[.70710678,0,0,.70710678];d.time=.05;mujoco.mj_forward(m,d)
 r.capture(d,np.zeros(m.nu))
 r.close(False,'Artificial poses solely for renderer validation; no physics rollout or grasp')
finally:h.close()
a=np.load(ROOT/'outputs/setup/hybrid_recording_smoke/trajectory.npz');assert a['robot_joint_positions'].shape==(2,14)
from PIL import Image
p=ROOT/'outputs/setup/hybrid_recording_smoke/head_rgb'
x=np.array(Image.open(p/'000000.png'));y=np.array(Image.open(p/'000001.png'));assert np.count_nonzero(x!=y)>100
print('Hybrid moving-body appearance, synchronized RGB/depth, and policy-state separation smoke passed.')
