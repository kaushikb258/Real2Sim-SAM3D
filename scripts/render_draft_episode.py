"""Replay a physics diagnostic with Gaussian appearance for user review."""
from pathlib import Path
import json
import numpy as np,mujoco,trimesh,imageio.v2 as imageio
from hybrid_renderer import HybridRenderer
from recording import EpisodeRecorder
ROOT=Path(__file__).resolve().parents[1]
m=mujoco.MjModel.from_xml_path(str(ROOT/'scene/real_tool_diagnostic.xml'));d=mujoco.MjData(m)
a=np.load(ROOT/'outputs/real_tool_diagnostic/trajectory.npz');report=json.loads((ROOT/'outputs/real_tool_diagnostic/report.json').read_text())
tool=m.body('task_tool').id;mesh=trimesh.load(ROOT/'assets/stanley_stht60083/reconstruction/mesh_metric.glb',force='mesh')
def bounds(q):
 d.qpos[:]=q;mujoco.mj_forward(m,d);v=mesh.vertices@d.xmat[tool].reshape(3,3).T+d.xpos[tool];return v.min(0),v.max(0)
lo0,hi0=bounds(a['qpos'][0]);lo,hi=bounds(a['qpos'][-1]);recent=a['tool_position'][-25:]
checks={'source_whole_tool_in_right_half':bool(lo0[0]>.45-.5461/2 and hi0[0]<.45+.5461/2 and lo0[1]>-.23-.3302/2 and hi0[1]<-.23),'final_whole_tool_in_gray_tote':bool(lo[0]>.45-.5461/2 and hi[0]<.45+.5461/2 and lo[1]>.23-.3302/2 and hi[1]<.23+.3302/2 and lo[2]>.777875+.015875-.002 and hi[2]<.777875+.127),'lift_above_rim':bool(max(a['tool_position'][:,2])>.94),'settled_position_range_m':np.ptp(recent,axis=0).tolist(),'final_linear_speed_mps':float(np.linalg.norm(a['qvel'][-1,14:17])),'final_angular_speed_radps':float(np.linalg.norm(a['qvel'][-1,17:20])),'max_contact_penetration_m':report['max_penetration_m'],'artificial_grasp_attachment':False,'training_accepted':False,'review_status':'draft_pending_user_review_and_controller_clearance_cleanup'}
checks['completed_transfer']=bool(checks['source_whole_tool_in_right_half'] and checks['final_whole_tool_in_gray_tote'] and checks['lift_above_rim'] and max(checks['settled_position_range_m'])<.002 and checks['final_linear_speed_mps']<.01 and checks['final_angular_speed_radps']<.05)
out=ROOT/'outputs/review/draft_episode_000';out.mkdir(parents=True,exist_ok=True);(out/'validation.json').write_text(json.dumps(checks,indent=2))
body_ids=[m.body(name).id for name in ['blue_tote','gray_tote','task_tool']]
proxy=[g for g in range(m.ngeom) if m.geom_bodyid[g] in body_ids or (m.geom_bodyid[g]==0 and m.geom(g).name not in ['room_floor','back_wall','side_wall'])]
bindings=[{'asset_id':'globalindustrial_318912gy','position':[.46,0,0]},{'asset_id':'uline_s22723blu','body_name':'blue_tote'},{'asset_id':'uline_s22723gr','body_name':'gray_tote'},{'asset_id':'stanley_stht60083','body_name':'task_tool'}]
h=HybridRenderer(m,bindings,proxy,640,480)
r=EpisodeRecorder(m,out,'Pick the screwdriver from the blue tote and place it in the gray tote.',640,480,rgb_renderer=h)
writer=imageio.get_writer(out/'overview.mp4',fps=25,codec='libx264',quality=8,macro_block_size=16)
try:
 for count,i in enumerate(range(0,len(a['time']),2)):
  d.qpos[:]=a['qpos'][i];d.qvel[:]=a['qvel'][i];d.time=float(a['time'][i]);mujoco.mj_forward(m,d)
  r.capture(d,a['actions'][i]);writer.append_data(h.render(d,'overview'))
  if count%50==0:print('RENDERED',count,'time',round(d.time,2),flush=True)
 r.close(False,'Completed physical transfer, draft pending visual review and rim-clearance cleanup; see validation.json')
finally:writer.close();h.close()
print('DRAFT_EPISODE_RENDERED',json.dumps(checks),flush=True)
