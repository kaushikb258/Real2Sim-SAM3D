"""Independently audit saved physics states and the three-column video."""
from pathlib import Path
import json,subprocess
import numpy as np,trimesh,mujoco
from tote_layout import contains
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/episodes_10';CAT=json.loads((ROOT/'assets/catalog.json').read_text())['assets'];rows=[]
for e in CAT:
 aid=e['id'];p=OUT/aid
 if not (p/'success.json').exists():rows.append({'asset_id':aid,'complete':False});continue
 success=json.loads((p/'success.json').read_text());m=mujoco.MjModel.from_xml_path(str(p/'scene.xml'));d=mujoco.MjData(m);a=np.load(p/'trajectory.npz');mesh=trimesh.load(ROOT/'assets'/aid/'reconstruction/mesh_metric.glb',force='mesh');body=m.body('task_tool').id
 def bounds(i):
  d.qpos[:]=a['qpos'][i];d.qvel[:]=a['qvel'][i];mujoco.mj_forward(m,d);v=mesh.vertices@d.xmat[body].reshape(3,3).T+d.xpos[body];return v.min(0),v.max(0)
 settle=np.flatnonzero(a['stage']=='settle')[-1];lo,hi=bounds(settle)
 source=contains(mesh.vertices@d.xmat[body].reshape(3,3).T+d.xpos[body],m,d,'blue',right_half=True)
 lo,hi=bounds(-1);destination=contains(mesh.vertices@d.xmat[body].reshape(3,3).T+d.xpos[body],m,d,'gray',check_height=True)
 recent=a['time']>=a['time'][-1]-.5
 checks={'finite_states':bool(np.isfinite(a['qpos']).all() and np.isfinite(a['qvel']).all()),'monotonic_timestamps':bool((np.diff(a['time'])>0).all()),'source_right_half':source,'destination_containment':destination,'final_speed_mps':float(np.linalg.norm(a['qvel'][-1,14:17])),'final_position_range_m':float(np.ptp(a['qpos'][recent,14:17],axis=0).max()),'no_equality_attachment':m.neq==0,'free_tool_joint':int(m.jnt_type[m.joint('tool_free').id])==int(mujoco.mjtJoint.mjJNT_FREE),'active_robot_joints':m.nu,'gravity':m.opt.gravity.tolist(),'max_penetration_m':success['max_penetration_m'],'hold_fraction':success['hold_fraction']}
 checks['physics_passed']=all(checks[k] for k in ['finite_states','monotonic_timestamps','source_right_half','destination_containment','no_equality_attachment','free_tool_joint']) and checks['final_speed_mps']<.015 and checks['final_position_range_m']<.003 and checks['max_penetration_m']<.0035 and checks['hold_fraction']>=.8
 rendered=(p/'render_complete.json').exists()
 if rendered:
  info=json.loads((p/'render_complete.json').read_text());probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,avg_frame_rate,duration','-of','json',str(p/'three_views.mp4')]))['streams'][0]
  counts={cam:len(list((p/cam).glob('*.png'))) for cam in ['head_rgb','right_wrist_rgb']};alignment=np.load(p/'rgb_alignment.npz');checks['video']=probe;checks['saved_rgb_counts']=counts;checks['render_passed']=probe['width']==info['size'][0] and probe['height']==info['size'][1] and int(probe['nb_frames'])==info['frames'] and all(c==info['frames'] for c in counts.values()) and len(alignment['time'])==info['frames']
 rows.append({'asset_id':aid,'complete':bool(rendered and checks['physics_passed'] and checks.get('render_passed',False)),**checks})
result={'expected_episodes':10,'verified_physics':sum(r.get('physics_passed',False) for r in rows),'complete_rendered_episodes':sum(r['complete'] for r in rows),'episodes':rows}
final=OUT/'all_10_episodes_three_views.mp4'
if final.exists():
 result['combined_video']=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=width,height,nb_frames,avg_frame_rate:format=duration','-of','json',str(final)]));result['all_passed']=len(rows)==10 and all(r['complete'] for r in rows) and int(result['combined_video']['streams'][0]['nb_frames'])==sum(int(r['video']['nb_frames']) for r in rows)
(OUT/'validation.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['episodes','combined_video']},indent=2))
