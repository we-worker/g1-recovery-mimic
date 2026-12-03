"""Training-only AMP for the original fall-replay BPTT objective."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .mdp import unflatten_state


class RecoveryAMP:
    window = 10

    def __init__(self, motion, clips):
        expert = []
        for name in clips:
            clip = motion.names.index(name)
            frames = torch.arange(motion.clip_start[clip], motion.clip_end[clip] + 1, device=motion.device)
            features = self.features(motion.ref_state(frames))
            windows = features.unfold(0, self.window, 1).transpose(-1, -2)
            expert.append(windows[windows[:, -1, 0] < 0.66])
        expert = torch.cat(expert)
        if not len(expert):
            raise ValueError("AMP expert clips contain no low-height windows")
        self.mean = expert.mean((0, 1))
        self.scale = expert.std((0, 1), unbiased=False).clamp_min(0.1)
        self.expert = self.normalize(expert)
        self.discriminator = nn.Sequential(
            nn.Linear(self.expert.shape[-1], 128), nn.SiLU(),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
        ).to(motion.device).requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.discriminator.parameters(), lr=1e-4)
        self.stats = torch.zeros(3, device=motion.device)

    @staticmethod
    def features(state):
        p, R, v, w, q, qd = state
        local = R.transpose(-1, -2)
        local_v = (local @ v.unsqueeze(-1)).squeeze(-1)
        local_w = (local @ w.unsqueeze(-1)).squeeze(-1)
        return torch.cat((p[..., 2:3], R[..., 2, :], local_v, local_w, q, qd), dim=-1)

    def normalize(self, windows):
        return ((windows - self.mean) / self.scale).flatten(-2)

    def fit(self, buffer, recovery):
        batch = buffer.sample_windows(512, self.window, extra=("f",))
        valid = recovery[batch["f"]].all(-1) & batch["mask"][:, -1].bool() & (batch["s"][:, -1, 2] < 0.66)
        count = valid.sum().clamp_min(1)
        negative = self.normalize(self.features(unflatten_state(batch["s"])))
        ids = torch.randint(len(self.expert), (len(negative),), device=negative.device)
        positive = self.expert[ids].requires_grad_(True)
        self.discriminator.requires_grad_(True)
        expert = self.discriminator(positive).squeeze(-1)
        policy = self.discriminator(negative).squeeze(-1)
        gradient, = torch.autograd.grad(expert.sum(), positive, create_graph=True)
        loss = 0.5 * ((expert - 1).square() + (policy + 1).square()) + 5 * gradient.square().sum(-1)
        self.optimizer.zero_grad(set_to_none=True)
        ((loss * valid).sum() / count).backward()
        self.optimizer.step()
        self.discriminator.requires_grad_(False)
        self.stats.copy_(torch.stack((valid.sum(), (expert.detach() * valid).sum() / count,
                                      (policy.detach() * valid).sum() / count)))

    def reward(self, states, recovering):
        features = self.features(states)
        windows = features.unfold(0, self.window, 1).movedim(-1, -2)
        logits = self.discriminator(self.normalize(windows)).squeeze(-1)
        valid = recovering.unfold(0, self.window, 1).all(-1) & (features[self.window - 1:, :, 0] < 0.66)
        style = F.softplus(logits) - math.log1p(math.exp(-1))
        return F.pad(torch.where(valid, style, 0.0), (0, 0, self.window - 1, 0))
