"""The live controller shared by the Viser viewer and its single-world check."""
import torch

from partymimic.recovery import RecoverySwitch


class LiveRecovery:
    def __init__(self, sim, motion, policy, history_size, goal_frames):
        self.sim, self.motion, self.policy = sim, motion, policy
        self.history_size, self.goal_frames = history_size, goal_frames
        self.recovery_switch = RecoverySwitch(sim.mdp.kin, sim.mdp.default_q, sim.spec.tracked_bodies)
        self.env_id = torch.zeros(1, dtype=torch.long, device=sim.device)

    def reset(self, command_start, pose_frame=None):
        spawn = command_start if pose_frame is None else pose_frame
        self.sim.reset(self.env_id, torch.tensor([spawn], device=self.sim.device))
        if pose_frame is not None:
            xy = self.sim.robot.indexing.free_joint_q_adr[:2]
            self.sim.sim.data.qpos[:, xy] = self.motion.root_p[command_start:command_start+1, :2] + self.sim.scene.env_origins[:, :2]
        self.history = None
        self.recovering = self.fell = pose_frame is not None
        self.stood = self.resumed = False
        self.stable = self.blend = self.tracking_steps = 0

    def push(self, delta):
        _, _, vel, ang, _, _ = self.sim.state()
        velocity = torch.cat((vel, ang), -1)
        velocity[:, :2] += vel.new_tensor(delta)
        self.sim.robot.write_root_link_velocity_to_sim(velocity, env_ids=self.env_id)

    def step(self, frame):
        sim = self.sim
        sim.f.fill_(frame)
        o = sim.observe()
        fallen, steady = torch.stack(self.recovery_switch(o)).flatten().tolist()
        if not self.recovering and fallen:
            self.recovering = self.fell = True
            self.stood = self.resumed = False
            self.stable = self.blend = self.tracking_steps = 0

        standing = False
        if self.recovering:
            self.stable = self.stable + 1 if steady else 0
            if self.stable >= 15:
                self.recovering, self.stood, standing, self.blend = False, True, True, 10

        o = o.unsqueeze(1)
        if self.recovering or standing:
            o[..., -6:] = 0
        self.history = (o.expand(-1, self.history_size, -1) if self.history is None or standing
                        else torch.cat((self.history[:, 1:], o), dim=1))
        tracking = False
        if self.recovering:
            action = self.policy.recover(self.history)
            phase = "自主起身"
        else:
            goal = self.motion.goal(sim.f, self.goal_frames)
            if self.blend:
                weight = o.new_tensor([self.blend / 10])
                action = (self.policy.recover(self.history) if standing
                          else self.policy(self.history, goal, recovery=weight))
                self.blend -= 1
                phase = "已站稳 · 正在接回跟踪"
            else:
                action = self.policy(self.history, goal)
                tracking = True
                phase = "全身跟踪" if not self.fell else "已接回全身跟踪" if self.resumed else "已站稳 · 正在接回跟踪"
        out = sim.step_core(action.clamp(-20, 20))
        if tracking and self.stood and not self.resumed:
            good = bool((~out["term"] & (out["terms"]["e_body_pos"] < 0.12**2)).item())
            self.tracking_steps = self.tracking_steps + 1 if good else 0
            self.resumed = self.tracking_steps >= 25
        return phase, sim.state()[0][0, 2].item()
