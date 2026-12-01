"""Try the joint policy from lying poses and from a velocity kick while tracking."""
import argparse
import json

import torch

from export_deploy_onnx import load
from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib
from partymimic.recovery import RecoverySwitch
from partymimic.robot import get_robot


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--motion-dir")
    parser.add_argument("--onboard-switch", action="store_true",
                        help="switch modes from joint encoders and IMU instead of simulator root height/speed")
    parser.add_argument("--kick-motions", nargs="+", default=["walk1_subject5"])
    args = parser.parse_args()
    pi, cfg = load(args.checkpoint)
    dev = "cuda:0"
    pi = pi.to(dev)
    robot = get_robot(cfg["robot"])
    kin = Kinematics(robot, dev)
    motion = MotionLib.from_dir(args.motion_dir or cfg["motion_dir"], robot, kin, dev)
    motion.set_interface("joint", robot.tracked_bodies)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim)
    kick_clips = [motion.names.index(name) for name in args.kick_motions]
    getup = [i for i, name in enumerate(motion.names) if name.startswith("getup_")]
    strong = cfg.get("push_recovery", False)
    lo, hi = (3.0, 4.5) if strong else (2.5, 3.5)
    kick_step = 65 if strong else 35
    kicks = torch.tensor([[lo, 0], [-lo, 0], [0, lo], [0, -lo],
                          [hi, 0], [-hi, 0], [0, hi], [0, -hi]], device=dev).repeat(len(kick_clips), 1)
    commands = [kick_clips[0]] * len(getup) + [clip for clip in kick_clips for _ in range(8)]
    starts = motion.clip_start[getup + commands[len(getup):]]
    ids = torch.arange(len(starts), device=dev)
    kicked = ids[len(getup):]
    env = TrackingSim(make_sim(robot), len(starts), robot, motion, mdp, dev, eval_mode=True)
    env.reset(ids, starts)
    first, last = motion.clip_start[commands], motion.clip_end[commands] - 1

    recover = ids < len(getup)
    triggered = recover.clone()
    delivered = torch.zeros_like(recover)
    kick_fell = torch.zeros_like(recover)
    recovered = torch.zeros_like(recover)
    resumed = torch.zeros_like(recover)
    peak_height = torch.zeros_like(env.ep_ret)
    count = torch.zeros_like(ids)
    handoff = torch.zeros_like(ids)
    progress = torch.zeros_like(ids)
    measured_count = torch.zeros_like(ids)
    stood_in_sim = torch.zeros_like(recover)
    if args.onboard_switch:
        recovery_switch = RecoverySwitch(kin, mdp.default_q, robot.tracked_bodies)
    hist = None
    for step in range(600 if strong else 400):
        env.f.copy_(torch.minimum(first + step, last))
        p, R, v, w, _, _ = env.state()
        if step == kick_step:
            eligible = ~triggered[kicked] & (p[kicked, 2] > 0.55) & (R[kicked, 2, 2] > 0.75)
            targets = kicked[eligible]
            delivered[targets] = True
            velocity = torch.cat((v[targets], w[targets]), -1)
            velocity[:, :2] += kicks[eligible]
            env.robot.write_root_link_velocity_to_sim(velocity, env_ids=targets)
        fallen = (p[:, 2] < (0.38 if strong else 0.37)) & (R[:, 2, 2] < 0.65)
        kick_fell |= delivered & fallen
        stable = ((p[:, 2] > 0.66) & (R[:, 2, 2] > 0.87)
                  & (v.norm(dim=-1) < 0.65) & (w.norm(dim=-1) < 1.5))
        o = env.observe()
        if args.onboard_switch:
            enter, steady = recovery_switch(o)
        else:
            enter, steady = fallen, stable
        recover |= enter
        triggered |= enter
        peak_height = torch.maximum(peak_height, torch.where(recover, p[:, 2], 0.0))
        monitored = (ids < len(getup)) | kick_fell
        measured_count = torch.where(monitored & stable, measured_count + 1, 0)
        stood_in_sim |= measured_count >= 15
        count = torch.where(recover & steady, count + 1, 0)
        standing = count >= 15
        recover &= ~standing
        recovered |= standing

        if strong:
            o[:, -6:] = o[:, -6:].masked_fill((recover | standing).unsqueeze(-1), 0.0)
        o = o.unsqueeze(1)
        hist = o.expand(-1, cfg["hist"], -1) if hist is None else torch.cat((hist[:, 1:], o), 1)
        if strong:
            hist = torch.where(standing[:, None, None], o.expand_as(hist), hist)
        handoff = torch.where(recover | standing, 0, handoff + 1)
        weight = (1 - handoff / 10).clamp(0, 1)
        weight = torch.where(recover, 1.0, torch.where(recovered, weight, 0.0))
        a = torch.empty_like(env.a_prev)
        pure_recovery = weight == 1
        if pure_recovery.any():
            a[pure_recovery] = pi.recover(hist[pure_recovery])
        track = weight == 0
        if track.any():
            a[track] = pi(hist[track], motion.goal(env.f[track], cfg["goal_frames"]))
        mix = ~(pure_recovery | track)
        if mix.any():
            a[mix] = pi(hist[mix], motion.goal(env.f[mix], cfg["goal_frames"]), recovery=weight[mix])
        out = env.step_core(a.clamp(-20, 20))
        tracking = (weight == 0) & ~out["term"] & (out["terms"]["e_body_pos"] < 0.12**2)
        progress = torch.where(recovered & tracking, progress + 1, 0)
        resumed |= progress >= 25

    if args.onboard_switch:
        recovered &= stood_in_sim
        resumed &= stood_in_sim
    for side in ("prone", "supine"):
        indices = [j for j, i in enumerate(getup) if f"_{side}_" in motion.names[i]]
        heights = peak_height[indices]
        print(json.dumps({"case": side, "total": len(indices), "stood": int(recovered[indices].sum()),
                          "resumed": int(resumed[indices].sum()),
                          "median_peak_height_m": round(float(heights.median()), 3) if len(heights) else None}))
    for i, name in enumerate(args.kick_motions):
        targets = kicked[i * 8 : i * 8 + 8]
        fell = kick_fell[targets]
        print(json.dumps({"case": "kick", "motion": name, "total": 8, "pushed": int(delivered[targets].sum()),
                          "fell": int(fell.sum()), "entered_recovery": int((fell & triggered[targets]).sum()),
                          "stood": int((fell & recovered[targets]).sum()),
                          "resumed": int((fell & resumed[targets]).sum())}))


if __name__ == "__main__":
    main()
