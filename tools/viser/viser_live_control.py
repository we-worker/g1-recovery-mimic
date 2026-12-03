"""The live controller shared by the Viser viewer and its single-world check."""
import torch

from partymimic.motion import CONTROL_DT
from partymimic.recovery import RecoveryTransition, limit_action_change


class LiveRecovery:
    def __init__(self, sim, motion, policy, history_size, goal_frames, recovery_policy=None, action_limit=0.0):
        self.sim, self.motion, self.policy = sim, motion, policy
        self.history_size, self.goal_frames = history_size, goal_frames
        self.recovery_policy = policy if recovery_policy is None else recovery_policy
        self.action_limit = action_limit
        self.recovery_switch = RecoveryTransition(sim.mdp.kin, sim.mdp.default_q, sim.spec.tracked_bodies, CONTROL_DT)
        self.env_id = torch.zeros(1, dtype=torch.long, device=sim.device)

    def reset(self, command_start, pose_frame=None):
        spawn = command_start if pose_frame is None else pose_frame
        self.sim.reset(self.env_id, torch.tensor([spawn], device=self.sim.device))
        if pose_frame is not None:
            xy = self.sim.robot.indexing.free_joint_q_adr[:2]
            self.sim.sim.data.qpos[:, xy] = self.motion.root_p[command_start:command_start+1, :2] + self.sim.scene.env_origins[:, :2]
        self.history = None
        self.recovery_switch.reset()
        self.fell = pose_frame is not None
        if self.fell:
            self.begin_fall()
        self.stood = self.resumed = False
        self.blend = self.tracking_steps = 0

    def begin_fall(self):
        self.recovery_switch.reset()
        self.recovery_switch.step(self.sim.observe())
        self.recovery_switch.mode.fill_(1)
        self.fell = True

    def push(self, delta):
        _, _, vel, ang, _, _ = self.sim.state()
        velocity = torch.cat((vel, ang), -1)
        velocity[:, :2] += vel.new_tensor(delta)
        self.sim.robot.write_root_link_velocity_to_sim(velocity, env_ids=self.env_id)

    def step(self, frame):
        sim = self.sim
        sim.f.fill_(frame)
        o = sim.observe()
        mode, fallen, standing = (x.item() for x in self.recovery_switch.step(o))
        if fallen:
            self.fell = True
            self.stood = self.resumed = False
            self.blend = self.tracking_steps = 0
        if standing:
            self.stood, self.blend = True, 10

        if mode or standing:
            o[..., -6:] = 0
        o = o.unsqueeze(1)
        self.history = (o.expand(-1, self.history_size, -1) if self.history is None or standing
                        else torch.cat((self.history[:, 1:], o), dim=1))
        tracking = False
        if mode == 1:
            action = o[:, 0, :sim.J] / sim.alpha
            phase = "等待落稳"
        elif mode == 2:
            action = self.recovery_policy.recover(self.history)
            if self.action_limit > 0:
                action = limit_action_change(action, sim.a_prev, self.action_limit)
            phase = "自主起身"
        else:
            goal = self.motion.goal(sim.f, self.goal_frames)
            action = self.policy(self.history, goal)
            if self.blend:
                action = torch.lerp(action, self.recovery_policy.recover(self.history), self.blend / 10)
                self.blend -= 1
                phase = "已站稳 · 正在接回跟踪"
            else:
                tracking = True
                phase = "全身跟踪" if not self.fell else "已接回全身跟踪" if self.resumed else "已站稳 · 正在接回跟踪"
        out = sim.step_core(action.clamp(-20, 20))
        if tracking and self.stood and not self.resumed:
            good = bool((~out["term"] & (out["terms"]["e_body_pos"] < 0.12**2)).item())
            self.tracking_steps = self.tracking_steps + 1 if good else 0
            self.resumed = self.tracking_steps >= 25
        return phase, sim.state()[0][0, 2].item()
