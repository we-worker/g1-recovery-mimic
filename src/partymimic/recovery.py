"""Recovery switching and training continuity after a simulated push."""
import torch


class RecoverySwitch:
    """Detect falls and standing on a flat floor using joint and IMU observations."""

    def __init__(self, kin, default_q, tracked_bodies):
        self.kin = kin
        self.default_q = default_q
        self.feet = [i for i, name in enumerate(tracked_bodies) if "_ankle_roll_" in name]
        self.body_frame = torch.eye(3, device=default_q.device)

    def __call__(self, obs):
        j = self.default_q.numel()
        gyro = obs[:, 2 * j : 2 * j + 3]
        up = -obs[:, 2 * j + 3 : 2 * j + 6]
        ankle, _ = self.kin.pose(self.body_frame.expand(len(obs), -1, -1), obs[:, :j] + self.default_q, self.feet)
        height = -(ankle * up[:, None, :]).sum(-1).amin(-1) + 0.04
        fallen = (height < 0.38) & (up[:, 2] < 0.65)
        steady = (height > 0.66) & (up[:, 2] > 0.87) & (gyro.norm(dim=-1) < 1.5)
        return fallen, steady


class RecoveryDrill:
    def __init__(self, motion, n, replay_rate=0.0):
        self.motion = motion
        device = motion.device
        frames = torch.arange(motion.num_frames, device=device)
        step = frames - motion.clip_start[motion.clip_id]
        self.candidates = frames[motion.recovery & (step <= 40) & (step % 10 == 0) & (motion.root_p[:, 2] < 0.42)]
        f = self.candidates
        self.features = self.pose(motion.root_p[f], motion.root_R[f], motion.q[f]).T.contiguous()
        self.norm = self.features.square().sum(0)
        self.push_at = torch.zeros(n, dtype=torch.long, device=device)
        self.push_window = torch.zeros_like(self.push_at)
        self.resume = torch.full_like(self.push_at, -1)
        self.stable = torch.zeros_like(self.push_at)
        self.handoff = torch.zeros(n, dtype=torch.bool, device=device)
        self.replay_rate = replay_rate
        if replay_rate:
            self.saved_state = torch.zeros(n, 13 + 2 * motion.q.shape[-1], device=device)
            self.saved_ref = torch.zeros_like(self.push_at)
            self.saved_command = torch.full_like(self.push_at, -1)
            self.saved_weight = torch.zeros(n, device=device)
            self.replay_events = torch.zeros(3, dtype=torch.long, device=device)
        self.events = torch.zeros(3, dtype=torch.long, device=device)

    @staticmethod
    def pose(p, R, q):
        return torch.cat((2 * p[:, 2:3], R[:, 2], 0.3 * q), -1)

    def reset(self, ids):
        self.push_at[ids] = self.sample_timer(len(ids))
        self.push_window[ids] = 0
        self.resume[ids] = -1
        self.stable[ids] = 0
        self.handoff[ids] = False

    def reset_masked(self, mask):
        draw = self.sample_timer(len(self.push_at))
        self.push_at.copy_(torch.where(mask, draw, self.push_at))
        self.push_window.masked_fill_(mask, 0)
        self.resume.masked_fill_(mask, -1)
        self.stable.masked_fill_(mask, 0)
        self.handoff.masked_fill_(mask, False)

    def replay(self, reset):
        use = reset & (self.saved_command >= 0)
        use &= torch.rand_like(self.saved_weight) < self.replay_rate * self.saved_weight
        self.resume.copy_(torch.where(use, self.saved_command, self.resume))
        self.replay_events[0].add_(use.sum())
        return self.saved_state, self.saved_ref, use

    def sample_timer(self, n):
        timer = torch.randint(65, 145, (n,), device=self.push_at.device)
        return torch.where(torch.rand(n, device=timer.device) < 0.65, timer, -1)

    def advance(self, state, flat_state, f, next_frame, elapsed, term, timeout, valid):
        p, R, v, w, q, _ = state
        motion = self.motion
        recover = motion.recovery[f]
        remaining = motion.clip_end[motion.clip_id[f]] - next_frame
        push = (elapsed + 1 == self.push_at) & ~recover & ~term & ~timeout & (remaining > 85)
        pushed = (self.push_window > 0) & ~recover
        self.push_window.copy_(torch.where(push, 80, (self.push_window - 1).clamp_min(0)))
        term = term & ~pushed
        fall = pushed & valid & ~timeout & (p[:, 2] < 0.38) & (R[:, 2, 2] < 0.65)
        distance = self.norm - 2 * (self.pose(p, R, q) @ self.features)
        match = self.candidates[distance.argmin(-1)]
        if self.replay_rate:
            # Keep the actual post-push pose and velocity. Positive chest-up is supine.
            self.saved_state.copy_(torch.where(fall[:, None], flat_state, self.saved_state))
            self.saved_ref.copy_(torch.where(fall, match, self.saved_ref))
            self.saved_command.copy_(torch.where(fall, next_frame, self.saved_command))
            weight = torch.where(R[:, 2, 0] < -0.5, 0.3, 1.0)
            self.saved_weight.copy_(torch.where(fall, weight, self.saved_weight))
            self.replay_events[1].add_((fall & (R[:, 2, 0] > 0.5)).sum())
            self.replay_events[2].add_((fall & (R[:, 2, 0].abs() <= 0.5)).sum())
        continuing = self.resume >= 0
        live_next = self.resume.clamp(min=0)
        live_end = motion.clip_end[motion.clip_id[live_next]]
        live_next = torch.minimum(live_next + 1, live_end - 1)
        steady = ((p[:, 2] > 0.66) & (R[:, 2, 2] > 0.87)
                  & (v.norm(dim=-1) < 0.65) & (w.norm(dim=-1) < 1.5))
        self.stable.copy_(torch.where(continuing & steady, self.stable + 1, 0))
        handoff = continuing & valid & (self.stable >= 15)
        self.handoff.copy_(handoff)
        self.resume.copy_(torch.where(fall, next_frame, torch.where(continuing & ~handoff, live_next, -1)))
        next_frame = torch.where(fall, match, torch.where(handoff, live_next, next_frame))
        self.events.add_(torch.stack((push.sum(), fall.sum(), handoff.sum())))
        return next_frame, term, timeout & ~handoff, push, fall | handoff
