"""Compare get-up actions after identical settled falls or collect successful demonstrations."""

import argparse
import json
from pathlib import Path

import mujoco_warp as mjw
import torch
import warp as wp

from export_deploy_onnx import load
from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import CONTROL_DT, MotionLib
from partymimic.recovery import RecoveryTransition, limit_action_change
from partymimic.robot import get_robot


DEVICE = "cuda:0"
PHYSICS = ("qpos", "qvel", "qacc_warmstart", "act", "time")


class FootSupport:
    """Vertical ground force on each G1 foot, measured in simulation."""

    def __init__(self, env):
        self.env = env
        device = env.device
        model, data = env.sim.mj_model, env.sim.wp_data
        self.foot_bodies = torch.tensor([model.body(f"robot/{side}_ankle_roll_link").id
                                         for side in ("left", "right")], device=device)
        self.ground_geom = model.geom("terrain").id
        self.geom_bodies = torch.as_tensor(model.geom_bodyid.copy(), device=device)
        self.threshold = .12 * float(model.body_mass.sum()) * abs(float(model.opt.gravity[2]))
        self.indices = torch.arange(data.contact.geom.shape[0], dtype=torch.int32, device=device)
        self.wp_indices = wp.from_torch(self.indices)
        self.force = wp.zeros(len(self.indices), dtype=wp.spatial_vector, device=device)
        self.force_z = wp.to_torch(self.force)[:, 2]
        self.geom = wp.to_torch(data.contact.geom)
        self.world = wp.to_torch(data.contact.worldid)
        self.count = wp.to_torch(data.nacon)
        self.stream = wp.stream_from_torch(torch.cuda.current_stream(device))

    def __call__(self):
        env = self.env
        with wp.ScopedStream(self.stream):
            mjw.contact_force(env.sim.wp_model, env.sim.wp_data, self.wp_indices, True, self.force)
        valid = self.indices < self.count[0]
        geom_a, geom_b = self.geom.unbind(-1)
        body_a, body_b = self.geom_bodies[self.geom.clamp_min(0).long()].unbind(-1)
        a_ground, b_ground = geom_a == self.ground_geom, geom_b == self.ground_geom
        foot = torch.where(a_ground, body_b, body_a)
        force_z = torch.where(a_ground, self.force_z, -self.force_z).clamp_min(0)
        matches = (valid & (a_ground | b_ground))[:, None] & (foot[:, None] == self.foot_bodies)
        by_foot = torch.where(matches, force_z[:, None], 0)
        world = torch.where(valid, self.world, 0).long()
        return torch.zeros((env.N, 2), device=env.device).index_add_(0, world, by_foot)


def obs_history(history, obs):
    return torch.cat((history[:, 1:], obs[:, None]), dim=1)


def transition(env):
    return RecoveryTransition(env.mdp.kin, env.mdp.default_q, env.spec.tracked_bodies, CONTROL_DT)


def capture(robot, motion, mdp, tracker, cfg, commands, kicks):
    env = TrackingSim(make_sim(robot), len(commands), robot, motion, mdp, DEVICE, eval_mode=True)
    ids = torch.arange(len(commands), device=DEVICE)
    first, last = motion.clip_start[commands], motion.clip_end[commands] - 1
    env.reset(ids, first)
    switch = transition(env)
    history = env.observe()[:, None].expand(-1, cfg["hist"], -1)
    delivered = torch.zeros_like(ids, dtype=torch.bool)
    captured = torch.zeros_like(delivered)
    fell = torch.zeros_like(delivered)
    start = torch.full_like(ids, -1)
    first_fall = torch.full_like(ids, -1)
    snapshots = {key: torch.zeros_like(getattr(env.sim.data, key)) for key in PHYSICS}
    a_prev = torch.zeros_like(env.a_prev)
    saved_history = torch.zeros_like(history)
    times = set(kicks[:, 0].int().tolist())
    for step in range(max(times) + 200):
        env.f.copy_(torch.minimum(first + step, last))
        if step in times:
            p, R, v, w, _, _ = env.state()
            eligible = (kicks[:, 0] == step) & (p[:, 2] > 0.55) & (R[:, 2, 2] > 0.75)
            velocity = torch.cat((v[eligible], w[eligible]), dim=-1)
            velocity[:, :2] += kicks[eligible, 1:3]
            velocity[:, 5] += kicks[eligible, 3]
            env.robot.write_root_link_velocity_to_sim(velocity, env_ids=ids[eligible])
            delivered |= eligible
        o = env.observe()
        mode, fall, _ = switch.step(o)
        new_fall = fall & delivered & ~fell
        first_fall = torch.where(new_fall, step, first_fall)
        fell |= new_fall
        ready = (mode == 2) & fell & ~captured
        o[mode != 0, -6:] = 0
        history = obs_history(history, o)
        for key in PHYSICS:
            snapshots[key][ready] = getattr(env.sim.data, key)[ready]
        a_prev[ready] = env.a_prev[ready]
        saved_history[ready] = history[ready]
        start[ready] = step
        captured |= ready
        holding = o[:, :robot.num_joints] / env.alpha
        a = tracker(history, motion.goal(env.f, cfg["goal_frames"]))
        a = torch.where((mode != 0)[:, None], holding, a)
        env.step_core(a.clamp(-20, 20))
    picked = ids[captured]
    print(json.dumps({"pushed": int(delivered.sum()), "fall_detected": int(fell.sum()), "settled": len(picked),
                      "median_settle_s": round(float((start[captured] - first_fall[captured]).median()) * CONTROL_DT, 2)}),
          flush=True)
    return {**{key: data[captured] for key, data in snapshots.items()},
            "first": first[captured], "last": last[captured], "at": start[captured],
            "a_prev": a_prev[captured], "history": saved_history[captured], "case": picked}


def run_pair(pack, robot, motion, mdp, old, tracker, candidate, cfg, demos, limits, power_limit):
    n = len(pack["first"])
    ids = torch.arange(2 * n, device=DEVICE)
    older = ids < n
    def twice(key):
        return torch.cat((pack[key], pack[key]), dim=0)

    first, last, at = [twice(key) for key in ("first", "last", "at")]
    env = TrackingSim(make_sim(robot), len(ids), robot, motion, mdp, DEVICE, eval_mode=True)
    env.set_recovery_power_limit(power_limit)
    env.reset(ids, torch.minimum(first + at, last))
    for key in PHYSICS:
        getattr(env.sim.data, key).copy_(twice(key))
    env.refresh()
    env.sim.data.qacc_warmstart.copy_(twice("qacc_warmstart"))
    env.a_prev.copy_(twice("a_prev"))
    history = twice("history")
    switch = transition(env)
    switch.step(env.observe())
    switch.mode.fill_(2)
    stand_step = torch.full_like(ids, -1)
    stable_count = torch.zeros_like(ids)
    track_count = torch.zeros_like(ids)
    stood = torch.zeros_like(older)
    resumed = torch.zeros_like(older)
    early_accel = torch.zeros_like(ids, dtype=torch.float32)
    peak_rise = torch.zeros_like(early_accel)
    peak_power = torch.zeros_like(early_accel)
    if demos:
        recorded_obs = torch.empty((180, *history.shape), device=DEVICE)
        recorded_a = torch.empty((180, *env.a_prev.shape), device=DEVICE)
    for step in range(400):
        env.f.copy_(torch.minimum(first + at + step, last))
        pos, rotation, v, w, _, qd = env.state()
        o = env.observe()
        _, _, gate_stood = switch.step(o)
        # Once the phase completes, evaluate handoff to the common tracker.
        gate_stood &= stand_step < 0
        stand_step = torch.where(gate_stood, step, stand_step)
        tracking = stand_step >= 0
        stable = ((pos[:, 2] > 0.66) & (rotation[:, 2, 2] > 0.87)
                  & (v.norm(dim=-1) < 0.65) & (w.norm(dim=-1) < 1.5))
        stable_count = torch.where(stable, stable_count + 1, 0)
        stood |= stable_count >= 15
        o[~tracking | gate_stood, -6:] = 0
        if step:
            history = obs_history(history, o)
            history = torch.where(gate_stood[:, None, None], o[:, None], history)
        blend = ((step - stand_step) / 10).clamp(0, 1) * tracking
        a = tracker(history, motion.goal(env.f, cfg["goal_frames"]))
        active = blend < 1
        for policy, group, limit in ((old, older, limits[0]), (candidate, ~older, limits[1])):
            mask = active & group
            if mask.any():
                recovery_action = policy.recover(history[mask])
                if limit > 0:
                    limited = limit_action_change(recovery_action, env.a_prev[mask], limit)
                    recovery_action = torch.where(tracking[mask, None], recovery_action, limited)
                a[mask] = torch.lerp(recovery_action, a[mask], blend[mask, None])
        peak_rise = torch.maximum(peak_rise, torch.where(~tracking, v[:, 2], 0))
        a = a.clamp(-20, 20)
        if demos and step < len(recorded_obs):
            recorded_obs[step] = history
            recorded_a[step] = a
        out = env.step_core(a, recovery_mask=~older & ~tracking, measure_power=True)
        peak_power = torch.maximum(peak_power, torch.where(~tracking, out["peak_power"], 0))
        if step < 15:
            next_qd = env.state()[-1]
            early_accel += ((next_qd - qd) / CONTROL_DT).square().mean(-1)
        good = (blend == 1) & ~out["term"] & (out["terms"]["e_body_pos"] < 0.12**2)
        track_count = torch.where(good, track_count + 1, 0)
        resumed |= (track_count >= 25) & stood
    quality = (early_accel / 15).sqrt()
    common = resumed[:n] & resumed[n:]
    count = int(common.sum())
    for label, mask, limit in (("older", older, limits[0]), ("candidate", ~older, limits[1])):
        print(json.dumps({"controller": label, "limit": limit, "total": n, "stood": int((stood & mask).sum()),
                          "resumed": int((resumed & mask).sum()), "paired_successes": count,
                          "peak_positive_watts": round(float(peak_power[mask][common].median())) if count else None,
                          "early_joint_accel_rms": round(float(quality[mask][common].median()), 2) if count else None,
                          "peak_upward_mps": round(float(peak_rise[mask][common].median()), 2) if count else None,
                          "time_to_stand_s": round(float(stand_step[mask][common].median()) * CONTROL_DT, 2) if count else None}),
              flush=True)
    if not demos:
        return
    # Each fall is its own comparison. Prefer the smoother successful rollout, or retain the sole success.
    pick_old = resumed[:n] & (~resumed[n:] | (quality[:n] <= quality[n:]))
    selector = ids[:n] + n * ~pick_old
    selector = selector[resumed[selector]]
    keep = torch.arange(len(recorded_obs), device=DEVICE)[:, None] < stand_step[selector]
    torch.save({"history": recorded_obs[:, selector][keep].cpu(), "action": recorded_a[:, selector][keep].cpu()}, demos)
    print(json.dumps({"selected": len(selector), "from_older": int(pick_old.sum()), "training_frames": int(keep.sum())}),
          flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", required=True)
    parser.add_argument("--tracker", required=True)
    parser.add_argument("--candidate")
    parser.add_argument("--motion-dir", required=True)
    parser.add_argument("--kicks", type=Path, required=True)
    parser.add_argument("--motions", nargs="+", required=True)
    parser.add_argument("--demos", type=Path)
    parser.add_argument("--fall-snapshots", type=Path)
    parser.add_argument("--action-limits", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--candidate-power-limit", type=float, default=0.0)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    old, _ = load(args.old)
    tracker, cfg = load(args.tracker)
    candidate = load(args.candidate)[0] if args.candidate else tracker
    old, tracker, candidate = (pi.to(DEVICE) for pi in (old, tracker, candidate))
    robot = get_robot(cfg["robot"])
    kin = Kinematics(robot, DEVICE)
    motion = MotionLib.from_dir(args.motion_dir, robot, kin, DEVICE)
    motion.set_interface(cfg["interface"], robot.tracked_bodies, cfg["obs_err"])
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=DEVICE),
              XiLayout(robot, DEVICE).dim, robot.sensing)
    cases = torch.tensor(json.loads(args.kicks.read_text()), device=DEVICE)
    commands = torch.tensor([motion.names.index(name) for name in args.motions], device=DEVICE).repeat_interleave(len(cases))
    if args.fall_snapshots and args.fall_snapshots.exists():
        pack = torch.load(args.fall_snapshots, map_location=DEVICE, weights_only=True)
    else:
        pack = capture(robot, motion, mdp, tracker, cfg, commands, cases.repeat(len(args.motions), 1))
        if args.fall_snapshots:
            torch.save(pack, args.fall_snapshots)
    run_pair(pack, robot, motion, mdp, old, tracker, candidate, cfg, args.demos, args.action_limits, args.candidate_power_limit)


if __name__ == "__main__":
    main()
