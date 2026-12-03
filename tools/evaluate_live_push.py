"""Run held-out commands from tracking through push, settlement, and live-frame handoff."""

import argparse
import json
from pathlib import Path

import torch

from partymimic import networks
from recovery_quality import (
    CONTROL_DT, DEVICE, Kinematics, MDP, MotionLib, TrackingSim, XiLayout,
    FootSupport, get_robot, load, make_sim, obs_history, transition,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument('--motion-dir', type=Path, required=True)
    parser.add_argument('--kicks', type=Path, default=Path(__file__).resolve().parents[1] / 'repro/kick_cases.json')
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    networks.AMP_DTYPE = None
    policy, cfg = load(args.checkpoint)
    policy = policy.to(DEVICE)
    tracker = policy
    robot = get_robot(cfg["robot"])
    kin = Kinematics(robot, DEVICE)
    motion = MotionLib.from_dir(args.motion_dir, robot, kin, DEVICE)
    motion.set_interface(cfg["interface"], robot.tracked_bodies, cfg["obs_err"])
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=DEVICE),
              XiLayout(robot, DEVICE).dim, robot.sensing)
    names = ["walk1_subject5", "run2_subject4", "dance2_subject3"]
    kicks = torch.tensor(json.loads(args.kicks.read_text()), device=DEVICE)
    commands = torch.tensor([motion.names.index(name) for name in names], device=DEVICE).repeat_interleave(len(kicks))
    kicks = kicks.repeat(len(names), 1)
    n = len(kicks)
    ids = torch.arange(n, device=DEVICE)
    first, last = motion.clip_start[commands], motion.clip_end[commands] - 1
    env = TrackingSim(make_sim(robot), n, robot, motion, mdp, DEVICE, eval_mode=True)
    env.reset(ids, first)
    support = FootSupport(env)
    knees = [robot.joint_names.index(f"{side}_knee_joint") for side in ("left", "right")]
    support_count = torch.zeros(n, 2, dtype=torch.long, device=DEVICE)
    support_seen = torch.zeros_like(support_count, dtype=torch.bool)
    knee_peak = torch.zeros(n, 2, device=DEVICE)
    reached = torch.zeros(n, dtype=torch.bool, device=DEVICE)
    facing = torch.zeros(n, device=DEVICE)
    first_height = torch.zeros_like(facing)
    half_second_rise = torch.zeros_like(facing)
    first_q = torch.zeros(n, robot.num_joints, device=DEVICE)
    half_second_joint_change = torch.zeros_like(facing)
    stable_steps = torch.zeros_like(ids)
    stable_once = torch.zeros_like(reached)
    switch = transition(env)
    history = env.observe()[:, None].expand(-1, cfg["hist"], -1)
    delivered = torch.zeros(n, dtype=torch.bool, device=DEVICE)
    fall_step, recovery_step, stand_step, resume_step = [torch.full_like(ids, -1) for _ in range(4)]
    resume_before_end = torch.zeros_like(delivered)
    blend_steps, good_steps = torch.zeros_like(ids), torch.zeros_like(ids)
    times = set(kicks[:, 0].int().tolist())
    for step in range(max(times) + 400):
        frame = torch.minimum(first + step, last)
        env.f.copy_(frame)
        if step in times:
            p, R, v, w, _, _ = env.state()
            eligible = (kicks[:, 0] == step) & (p[:, 2] > 0.55) & (R[:, 2, 2] > 0.75) & (frame < last)
            velocity = torch.cat((v[eligible], w[eligible]), dim=-1)
            velocity[:, :2] += kicks[eligible, 1:3]
            velocity[:, 5] += kicks[eligible, 3]
            env.robot.write_root_link_velocity_to_sim(velocity, env_ids=ids[eligible])
            delivered |= eligible
        obs = env.observe()
        mode, fall, stood = switch.step(obs)
        fall_step = torch.where(delivered & fall & (fall_step < 0), step, fall_step)
        start = (mode == 2) & (fall_step >= 0) & (recovery_step < 0)
        recovery_step = torch.where(start, step, recovery_step)
        p, R, v, w, q, qd = env.state()
        facing = torch.where(start, R[:, 2, 0], facing)
        first_height = torch.where(start, p[:, 2], first_height)
        first_q = torch.where(start[:, None], q, first_q)
        at_24 = (recovery_step >= 0) & (step - recovery_step == 24)
        half_second_rise = torch.where(at_24, p[:, 2] - first_height, half_second_rise)
        half_second_joint_change = torch.where(at_24, (q - first_q).square().mean(-1).sqrt(), half_second_joint_change)
        loaded = support() >= support.threshold
        active = (mode == 2) & (recovery_step >= 0) & (stand_step < 0)
        support_count = torch.where(active[:, None] & loaded, support_count + 1, 0)
        support_seen |= support_count >= 3
        reached |= support_seen.any(dim=-1)
        unloaded = active[:, None] & ~support_seen & ~loaded
        knee_peak = torch.maximum(knee_peak, torch.where(unloaded, (-qd[:, knees]).clamp_min(0), 0))
        stable = ((recovery_step >= 0) & (p[:, 2] > .66) & (R[:, 2, 2] > .87)
                  & (v.norm(dim=-1) < .65) & (w.norm(dim=-1) < 1.5))
        stable_steps = torch.where(stable, stable_steps + 1, 0)
        stable_once |= stable_steps >= 15
        stand_step = torch.where(stood & (recovery_step >= 0) & (stand_step < 0), step, stand_step)
        blend_steps = torch.where(fall, 0, blend_steps)
        blend_steps = torch.where(stood, 10, blend_steps)
        blend_steps = torch.where(mode == 0, blend_steps, 0)
        obs[(mode != 0) | stood, -6:] = 0
        history = obs_history(history, obs)
        history = torch.where(stood[:, None, None], obs[:, None], history)
        mimic_action = tracker(history, motion.goal(frame, cfg["goal_frames"]))
        recovery_action = policy.recover(history)
        recovery_blend = torch.maximum((mode == 2).float(), blend_steps / 10)
        action = torch.lerp(mimic_action, recovery_action, recovery_blend[:, None])
        action = torch.where((mode == 1)[:, None], obs[:, :robot.num_joints] / env.alpha, action)
        previous_action = env.a_prev
        action = action.clamp(-20, 20)
        env.step_core(action)
        state = env.state()
        next_frame = torch.minimum(frame + 1, last)
        _, terms = mdp.reward(state, next_frame, action, previous_action, terms=True)
        good = ((stand_step >= 0) & (mode == 0) & (blend_steps == 0) & ~mdp.termination(state, next_frame)
                & (terms["e_body_pos"] < .12**2))
        good_steps = torch.where(good & ~fall, good_steps + 1, 0)
        blend_steps = (blend_steps - 1).clamp_min(0)
        resumed = (good_steps == 25) & (resume_step < 0)
        resume_step = torch.where(resumed, step, resume_step)
        resume_before_end |= resumed & (next_frame < last)

    fallen, settled = fall_step >= 0, recovery_step >= 0
    groups = {"prone": settled & (facing < -.45), "supine": settled & (facing > .45),
              "side_or_crouch": settled & (facing.abs() <= .45), "all": settled}
    def median(data, mask):
        return round(float(data[mask].median()), 3) if mask.any() else None
    for name, mask in groups.items():
        print(json.dumps({"pose": name, "settled": int(mask.sum()),
                          "foot_support": int((mask & reached).sum()),
                          "stable_physics": int((mask & stable_once).sum()),
                          "switched_to_mimic": int((mask & (stand_step >= 0)).sum()),
                          "resumed": int((mask & (resume_step >= 0)).sum()),
                          "resumed_while_playing": int((mask & resume_before_end).sum()),
                          "median_knee_extension_unloaded_rad_s": median(knee_peak.amax(-1), mask),
                          "median_first_0_48s_pelvis_rise_m": median(half_second_rise, mask),
                          "median_first_0_48s_joint_change_rad": median(half_second_joint_change, mask)}), flush=True)
    print(json.dumps({"checkpoint": str(args.checkpoint), "attempts": n,
                      "pushed": int(delivered.sum()), "fallen": int(fallen.sum()),
                      "settled": int(settled.sum()), "stood": int((stand_step >= 0).sum()),
                      "resumed": int((resume_step >= 0).sum()), "resumed_while_playing": int(resume_before_end.sum()),
                      "median_settle_s": (median((recovery_step - fall_step) * CONTROL_DT, settled)),
                      "resumed_cases": ids[resume_step >= 0].tolist(),
                      "live_cases": ids[resume_before_end].tolist()}), flush=True)


if __name__ == "__main__":
    main()
