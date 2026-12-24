"""Center-of-mass targeting with a monitored vertical Cartesian approach.

The assumed COM is the midpoint of the tool's long axis, read after settling.
The grasp site approximates the center between the fingers; it is not the wrist.
No object constraints or state changes are used during the episode.
"""
import json
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from generate_episodes import Trial, BASE


class ApproachRejected(RuntimeError):
    pass


class CenterOfMassTrial(Trial):
    planner_name = 'com_vertical_v1'
    cruise_speed = .04       # m/s
    near_speed = .008        # m/s
    slow_clearance = .03     # m above the highest point of the settled tool
    acceleration = .08      # m/s^2
    xy_tolerance = .005      # actual grasp-site horizontal tracking error
    com_drift_tolerance = .005

    def __init__(self, m, mesh, p):
        p = dict(p)
        local_center = (mesh.bounds[0] + mesh.bounds[1]) / 2.
        local_grasp = np.asarray(p.get('local_grasp', local_center))
        rotation = Rotation.from_quat(np.asarray(p['quat'])[[1,2,3,0]]).as_matrix()
        p['grasp'] = np.asarray(p['position']) + rotation @ local_grasp
        top = float((mesh.vertices @ rotation.T)[:,2].max() + p['position'][2])
        p['preheight'] = top + .09
        super().__init__(m, mesh, p)
        self.approach_trace = []
        self.approach_report = {'planner': self.planner_name,
                                'com_source': 'long-axis midpoint (user-approved geometric assumption)',
                                'cruise_speed_m_s': self.cruise_speed,
                                'near_speed_m_s': self.near_speed,
                                'slow_clearance_m': self.slow_clearance}
        self.local_center = (mesh.bounds[0] + mesh.bounds[1]) / 2.
        self.local_grasp = np.asarray(p.get("local_grasp", self.local_center)).copy()
        self.com_reference = None

    def assumed_com(self):
        return self.d.xpos[self.tool] + self.d.xmat[self.tool].reshape(3, 3) @ self.local_center

    def prepare_grasp(self):
        mujoco.mj_forward(self.m, self.d)
        self.com_reference = self.assumed_com()
        v = self.vertices()
        self.object_top = float(v[:, 2].max())
        # Center the finger grasp site on the assumed COM in world coordinates.
        # Closure feasibility remains a separate requirement; a COM may lie in a gap.
        self.p['grasp'] = self.d.xpos[self.tool] + self.d.xmat[self.tool].reshape(3, 3) @ self.local_grasp
        self.p['preheight'] = self.object_top + .09
        self.p['liftheight'] = max(self.object_top + .14, .97)
        self.approach_report.update(com_world=self.com_reference.tolist(),
                                    tool_top_m=self.object_top,
                                    target_world=self.p['grasp'].tolist(),
                                    grasp_mode=self.p.get('grasp_mode', 'long_axis_midpoint'),
                                    local_grasp=self.local_grasp.tolist(),
                                    offset_from_assumed_com_m=float(np.linalg.norm(self.local_grasp-self.local_center)))

    def hand_command(self, t, f):
        if 'open_hand' in self.p:
            return np.asarray(self.p['open_hand']).copy()
        if self.p.get('pinch'):
            return np.array([0, -.5, -.4, self.p['finger'], self.p['fd'],
                             self.p['finger'], self.p['fd']])
        return np.array([0, -t, -t, f, f, f, f])

    def run(self, name, target, t, f, seconds):
        if name != 'approach':
            return super().run(name, target, t, f, seconds)
        m, d = self.m, self.d
        target = np.asarray(target, dtype=float)
        mujoco.mj_forward(m, d)
        actual = d.site_xpos[self.site].copy()
        if np.linalg.norm(actual[:2] - target[:2]) > self.xy_tolerance:
            raise ApproachRejected('pregrasp_not_above_grasp_point')
        if actual[2] < self.object_top + .05:
            raise ApproachRejected('insufficient_pregrasp_clearance')
        z = float(actual[2])
        speed = 0.
        control_steps = max(1, round(.02 / m.opt.timestep))
        dt = control_steps * m.opt.timestep
        start_time = float(d.time)
        max_error = 0.
        end_hold = 0.
        while d.time - start_time < 30.:
            remaining = max(0., z - target[2])
            clearance = z - self.object_top
            # Smooth reduction between 60 and 30 mm above the tool; crawl below.
            blend = np.clip((clearance - self.slow_clearance) / .03, 0., 1.)
            blend = blend * blend * (3. - 2. * blend)
            limit = self.near_speed + (self.cruise_speed - self.near_speed) * blend
            limit = min(limit, np.sqrt(2. * self.acceleration * remaining))
            speed = float(np.clip(limit, max(0., speed - self.acceleration * dt),
                                  speed + self.acceleration * dt))
            z = max(float(target[2]), z - speed * dt)
            waypoint = np.array([target[0], target[1], z])
            q, error = self.pose(waypoint)
            max_error = max(max_error, error)
            if error > .003:
                raise ApproachRejected('cartesian_waypoint_unreachable')
            q[7:] = self.hand_command(t, f)
            self.command = q
            for _ in range(control_steps):
                d.ctrl[:] = self.command + d.qfrc_bias[:14] / m.actuator_gainprm[:, 0]
                mujoco.mj_step(m, d)
                for contact in d.contact:
                    if -float(contact.dist) > self.pen:
                        self.pen = -float(contact.dist)
                        self.worst_contact = [m.body(m.geom_bodyid[contact.geom1]).name,
                                              m.body(m.geom_bodyid[contact.geom2]).name]
            # mj_step leaves position-dependent quantities from before integration.
            mujoco.mj_forward(m, d)
            actual = d.site_xpos[self.site].copy()
            xy_error = float(np.linalg.norm(actual[:2] - target[:2]))
            com_drift = float(np.linalg.norm(self.assumed_com() - self.com_reference))
            self.records.append((float(d.time), d.qpos.copy(), d.qvel.copy(),
                                 self.command.copy(), d.xpos[self.tool].copy(),
                                 d.ctrl.copy(), name))
            self.approach_trace.append([float(d.time), *waypoint, *actual, speed,
                                        clearance, xy_error, com_drift])
            if xy_error > self.xy_tolerance:
                raise ApproachRejected('actual_descent_not_vertical')
            if com_drift > self.com_drift_tolerance:
                raise ApproachRejected('tool_displaced_before_closure')
            if self.pen > .0035:
                raise ApproachRejected('approach_contact_penetration')
            if z <= target[2] + 1e-6:
                end_hold += dt
                if end_hold >= .3:
                    if np.linalg.norm(actual - target) > .005:
                        raise ApproachRejected('final_grasp_target_not_reached')
                    break
        else:
            raise ApproachRejected('approach_timeout')
        trace = np.asarray(self.approach_trace)
        self.approach_report.update(
            completed=True,
            max_actual_xy_error_m=float(trace[:, 9].max()),
            max_com_drift_m=float(trace[:, 10].max()),
            max_command_speed_m_s=float(trace[:, 7].max()),
            duration_s=float(d.time - start_time))
        self.stages.append({'stage': name, 'time': float(d.time),
                            'tool_position': d.xpos[self.tool].tolist(),
                            'ik_error': max_error})

    def execute(self):
        try:
            result = super().execute()
        except ApproachRejected as exc:
            result = {'success': False, 'reason': str(exc)}
        result['approach'] = self.approach_report
        return result
