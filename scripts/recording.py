"""Synchronized simulator recording; privileged replay state is separate."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import mujoco

class EpisodeRecorder:
    def __init__(self, model, directory, instruction, width=640, height=480, rgb_renderer=None):
        self.rgb_renderer=rgb_renderer
        self.model=model;self.root=Path(directory);self.root.mkdir(parents=True,exist_ok=True)
        self.renderer=mujoco.Renderer(model,height,width)
        self.scene_option=mujoco.MjvOption();self.scene_option.geomgroup[5]=1
        if rgb_renderer and (rgb_renderer.width!=width or rgb_renderer.height!=height):
            raise ValueError("RGB renderer dimensions must match recorder dimensions")
        self.width=width;self.height=height;self.frames=[];self.states=[];self.velocities=[];self.actions=[];self.times=[];self.poses={}
        self.robot_qpos_indices=model.jnt_qposadr[model.actuator_trnid[:,0]]
        self.cameras=['head_rgb','right_wrist_rgb']
        intrinsics={}
        for name in self.cameras:
            cid=model.camera(name).id;f=height/(2*np.tan(np.deg2rad(model.cam_fovy[cid])/2))
            intrinsics[name]=[[f,0,width/2],[0,f,height/2],[0,0,1]]
            (self.root/name).mkdir(exist_ok=True);self.poses[name]=[]
        self.metadata={'instruction':instruction,'camera_intrinsics':intrinsics,'width':width,'height':height,'camera_convention':'OpenCV: x right, y down, z forward; camera_to_world matrices','depth_units':'meters, optical-axis depth','depth_use':'auxiliary point-cloud playback only, excluded from policy inputs','action_semantics':'desired robot joint angles in radians; low-level controller convention must be specified for execution','joint_names':[model.joint(int(j)).name for j in model.actuator_trnid[:,0]],'rgb_renderer':'hybrid Gaussian/MuJoCo' if rgb_renderer else 'native MuJoCo','depth_geometry':'MuJoCo geometry; may differ from Gaussian surface','status':'recording_not_validated'}
    def capture(self,data,action):
        i=len(self.times);depth={}
        for name in self.cameras:
            self.renderer.disable_depth_rendering();self.renderer.update_scene(data,camera=name,scene_option=self.scene_option)
            rgb=self.rgb_renderer.render(data,name) if self.rgb_renderer else self.renderer.render();Image.fromarray(rgb).save(self.root/name/f'{i:06d}.png')
            self.renderer.enable_depth_rendering();self.renderer.update_scene(data,camera=name,scene_option=self.scene_option)
            depth[name]=self.renderer.render().copy()
            cid=self.model.camera(name).id;T=np.eye(4);T[:3,:3]=data.cam_xmat[cid].reshape(3,3)@np.diag([1,-1,-1]);T[:3,3]=data.cam_xpos[cid];self.poses[name].append(T)
        self.renderer.disable_depth_rendering()
        (self.root/'depth').mkdir(exist_ok=True);np.savez_compressed(self.root/'depth'/f'{i:06d}.npz',**depth)
        self.times.append(float(data.time));self.states.append(data.qpos.copy());self.velocities.append(data.qvel.copy());self.actions.append(np.array(action).copy())
    def close(self,success=False,reason='Not evaluated'):
        self.renderer.close()
        np.savez_compressed(self.root/'privileged_replay.npz',timestamps=np.array(self.times),qpos=np.array(self.states).reshape(-1,self.model.nq),qvel=np.array(self.velocities).reshape(-1,self.model.nv))
        np.savez_compressed(self.root/'trajectory.npz',timestamps=np.array(self.times),robot_joint_positions=np.array(self.states).reshape(-1,self.model.nq)[:,self.robot_qpos_indices],actions=np.array(self.actions),**{k+'_camera_to_world':np.array(v) for k,v in self.poses.items()})
        self.metadata.update({'success':success,'validation_reason':reason,'status':'success' if success else 'not_accepted','frame_count':len(self.times)})
        (self.root/'metadata.json').write_text(json.dumps(self.metadata,indent=2))
