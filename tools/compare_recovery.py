"""Compare recovery policies from identical held-out falls without runtime limits."""
import argparse
import json
from pathlib import Path

import torch

from partymimic import networks

from partymimic.mdp import CONTACT_Z
from recovery_quality import (
    CONTROL_DT, DEVICE, MDP, MotionLib, PHYSICS, TrackingSim, XiLayout,
    FootSupport, Kinematics, get_robot, load, make_sim, obs_history, transition,
)

SIDES = ('left', 'right')
LEG_NAMES = [[f'{side}_{joint}_joint' for joint in ('hip_pitch', 'knee', 'ankle_pitch')] for side in SIDES]


@torch.inference_mode()
def evaluate(checkpoints, trace_path, tracker_path, fall_snapshots, motion_dir):
    networks.AMP_DTYPE = None
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    tracker, cfg = load(tracker_path)
    tracker = tracker.to(DEVICE)
    recovery_policies = [load(path)[0].to(DEVICE) for path in checkpoints.values()]
    pack = torch.load(fall_snapshots, map_location=DEVICE, weights_only=True)
    robot = get_robot(cfg['robot'])
    kin = Kinematics(robot, DEVICE)
    motion = MotionLib.from_dir(motion_dir, robot, kin, DEVICE)
    motion.set_interface(cfg['interface'], robot.tracked_bodies, cfg['obs_err'])
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=DEVICE), XiLayout(robot, DEVICE).dim, robot.sensing)
    n, groups = len(pack['first']), len(checkpoints)
    ids = torch.arange(n * groups, device=DEVICE)
    legs = torch.tensor([[robot.joint_names.index(name) for name in side] for side in LEG_NAMES], device=DEVICE)
    first, last, at = [pack[key].repeat(groups) for key in ('first', 'last', 'at')]
    env = TrackingSim(make_sim(robot), len(ids), robot, motion, mdp, DEVICE, eval_mode=True)
    support = FootSupport(env)
    hands = FootSupport(env)
    hands.foot_bodies = torch.tensor([env.sim.mj_model.body(f'robot/{side}_wrist_yaw_link').id
                                     for side in SIDES], device=DEVICE)
    torso = env.sim.mj_model.body('robot/torso_link').id
    pose_trace = []
    print(json.dumps({'cases': n, 'foot_threshold_n': support.threshold}), flush=True)
    env.reset(ids, torch.minimum(first + at, last))
    for key in PHYSICS:
        initial = pack[key]
        getattr(env.sim.data, key).copy_(initial.repeat((groups,) + (1,) * (initial.ndim - 1)))
    env.refresh()
    env.sim.data.qacc_warmstart.copy_(pack['qacc_warmstart'].repeat(groups, 1))
    env.a_prev.copy_(pack['a_prev'].repeat(groups, 1))
    history = pack['history'].repeat(groups, 1, 1)
    shape_legs = (len(ids), 2)
    foot_step = torch.full(shape_legs, 400, dtype=torch.long, device=DEVICE)
    support_count = torch.zeros_like(foot_step)
    stand_step = torch.full_like(ids, -1)
    stable_count, track_count = torch.zeros_like(ids), torch.zeros_like(ids)
    stood, resumed = torch.zeros_like(ids, dtype=torch.bool), torch.zeros_like(ids, dtype=torch.bool)
    active_resume = torch.zeros_like(resumed)
    switch = transition(env)
    switch.step(env.observe())
    switch.mode.fill_(2)
    trace = []
    dt = CONTROL_DT
    for step in range(400):
        env.f.copy_(torch.minimum(first + at + step, last))
        pos, rotation, v, w, _, qd = env.state()
        foot_force = support()
        hand_force = hands()
        chest_facing = env.sim.data.xmat[:, torso].reshape(-1, 3, 3)[:, 2, 0]
        pose_trace.append(torch.cat((pos[:, 2:3], chest_facing[:, None], hand_force), dim=1))
        ankle_height = env.sim.data.xpos[:, support.foot_bodies, 2]
        loaded = foot_force >= support.threshold
        support_count = torch.where(loaded, support_count + 1, 0)
        foot_step = torch.where(support_count == 3, foot_step.clamp_max(step - 2), foot_step)
        o = env.observe()
        _, _, gate_stood = switch.step(o)
        gate_stood &= stand_step < 0
        stand_step = torch.where(gate_stood, step, stand_step)
        tracking = stand_step >= 0
        stable = ((pos[:, 2] > .66) & (rotation[:, 2, 2] > .87)
                  & (v.norm(dim=-1) < .65) & (w.norm(dim=-1) < 1.5))
        stable_count = torch.where(stable, stable_count + 1, 0)
        stood |= stable_count >= 15
        o[~tracking | gate_stood, -6:] = 0
        if step:
            history = obs_history(history, o)
            history = torch.where(gate_stood[:, None, None], o[:, None], history)
        blend = ((step - stand_step) / 10).clamp(0, 1) * tracking
        recovery_action = torch.cat([policy.recover(h) for policy, h in zip(recovery_policies, history.split(n))])
        mimic_action = tracker(history, motion.goal(env.f, cfg['goal_frames']))
        action = torch.lerp(recovery_action, mimic_action, blend[:, None]).clamp(-20, 20)
        out = env.step_core(action, measure_power=True)
        next_qd = env.state()[-1][:, legs]
        trace.append((qd[:, legs], (next_qd - qd[:, legs]) / dt, foot_force, out['peak_power'], ankle_height, v[:, 2]))
        good = (blend == 1) & ~out['term'] & (out['terms']['e_body_pos'] < .12**2)
        track_count = torch.where(good, track_count + 1, 0)
        matched = (track_count >= 25) & stood
        active_resume |= matched & (env.f < last)
        resumed |= matched
    qd, qdd, forces, power_trace, ankle_height, rise_speed = (torch.stack(x) for x in zip(*trace))
    height, facing, left_hand, right_hand = torch.stack(pose_trace).unbind(-1)
    b = 400
    before_load = torch.arange(b, device=DEVICE)[:, None, None] < foot_step.clamp_max(torch.where(stand_step < 0, b, stand_step)[:, None])
    before_stand = torch.arange(b, device=DEVICE)[:, None] < torch.where(stand_step < 0, b, stand_step)[None]
    metrics = {
        'pelvis_rise_m_s': rise_speed.masked_fill(~before_stand, 0).amax(dim=0),
        'knee_extension_rad_s': (-qd[..., 1]).clamp_min(0).masked_fill(~before_load, 0).amax(dim=(0, 2)),
        'pitch_speed_rad_s': qd.abs().masked_fill(~before_load[..., None], 0).amax(dim=(0, 2, 3)),
        'pitch_accel_rad_s2': qdd.abs().masked_fill(~before_load[..., None], 0).amax(dim=(0, 2, 3)),
        'peak_total_positive_watts': power_trace.masked_fill(~before_load.any(dim=-1), 0).amax(dim=0),
    }
    print(json.dumps({'baseline_feet_reached_support': int((foot_step[:n] < b).sum()), 'baseline_median_first_support_s': round(float(foot_step[:n].min(dim=-1).values.median()) * dt, 2)}), flush=True)
    fast_unloaded = before_load[:, :n] & (forces[:, :n] < support.threshold) & (qd[:, :n, :, 1] < -6)
    proxy_weight = torch.sigmoid((ankle_height[:, :n] - CONTACT_Z) / .005)
    print(json.dumps({'baseline_fast_unloaded_samples': int(fast_unloaded.sum()),
                      'baseline_fast_unloaded_proxy_median': float(proxy_weight[fast_unloaded].median())}), flush=True)
    time = torch.arange(b, device=DEVICE)[:, None]
    first_rise = torch.where(height >= height[0] + 0.2, time, b).amin(0)
    pre_rise = (time < first_rise) & before_stand
    initial_nonprone = facing[0] >= -.45
    became_prone = ((facing < -.45) & pre_rise).sum(0) >= 3
    hand_support = ((torch.maximum(left_hand, right_hand) >= support.threshold / 2) & pre_rise)
    hand_supported = hand_support.unfold(0, 3, 1).all(-1).any(0)
    foot_before_rise = foot_step.min(-1).values < first_rise

    def median(values, mask):
        return round(float(values[mask].median()), 3) if mask.any() else None

    for i, name in enumerate(checkpoints):
        group = slice(i*n, (i+1)*n)
        common = resumed[:n] & resumed[group]
        result = {'variant': name, 'stood': int(stood[group].sum()), 'resumed': int(resumed[group].sum()),
                  'paired_successes': int(common.sum()), 'lost': pack['case'][resumed[:n] & ~resumed[group]].tolist(),
                  'gained': pack['case'][~resumed[:n] & resumed[group]].tolist()}
        for key, values in metrics.items():
            result[key] = [median(values[:n], common), median(values[group], common)]
        success = stood[group]
        recovery_stats = {
            'lifted_20cm': int((first_rise[group] < b).sum()),
            'initially_nonprone': int(initial_nonprone[group].sum()),
            'turned_prone_before_lift': int((initial_nonprone[group] & became_prone[group] & (first_rise[group] < b)).sum()),
            'hand_support_before_lift': int((hand_supported[group] & (first_rise[group] < b)).sum()),
            'foot_support_before_lift': int((foot_before_rise[group] & (first_rise[group] < b)).sum()),
            'peak_rise_stood_m_s': median(metrics['pelvis_rise_m_s'][group], success),
            'peak_rise_resumed_m_s': median(metrics['pelvis_rise_m_s'][group], resumed[group]),
            'stood_nonprone_initially': int((success & initial_nonprone[group]).sum()),
            'stood_nonprone_turned_before_rise': int((success & initial_nonprone[group] & became_prone[group]).sum()),
            'stood_hand_support_before_rise': int((success & hand_supported[group]).sum()),
            'stood_foot_support_before_rise': int((success & foot_before_rise[group]).sum()),
            'resumed_while_playing': int(active_resume[group].sum()),
        }
        result.update(recovery_stats)
        result['stand_seconds'] = [median(stand_step[g] * dt, common) for g in (slice(0, n), group)]
        both_airborne = (before_load[:, :n] & before_load[:, group]).all(dim=-1)
        both_airborne &= ((forces[:, :n] < support.threshold) & (forces[:, group] < support.threshold)).all(dim=-1)
        same_window_cases = common & both_airborne.any(dim=0)
        peaks = [(-qd[:, g, :, 1]).clamp_min(0).masked_fill(~both_airborne[..., None], 0).amax(dim=(0, 2))
                 for g in (slice(0, n), group)]
        result['same_window_both_unloaded_n'] = int(same_window_cases.sum())
        result['same_window_knee_extension_rad_s'] = [median(p, same_window_cases) for p in peaks]
        print(json.dumps(result), flush=True)
    torch.save({k: v.cpu() for k, v in {'velocity': qd, 'accel': qdd, 'force': forces, 'power': power_trace,
                                       'foot_step': foot_step, 'stand_step': stand_step, 'resumed': resumed, 'stood': stood,
                                       'pose': torch.stack(pose_trace), 'pelvis_rise_speed': rise_speed,
                                       'case': pack['case']}.items()}, trace_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracker', type=Path, required=True)
    parser.add_argument('--fall-snapshots', type=Path, required=True)
    parser.add_argument('--motion-dir', type=Path, required=True)
    parser.add_argument('--trace-output', type=Path, required=True)
    parser.add_argument('--policy', nargs=2, action='append', required=True, metavar=('NAME', 'CHECKPOINT'),
                        help='first policy is the comparison baseline')
    args = parser.parse_args()
    checkpoints = {name: Path(path) for name, path in args.policy}
    evaluate(checkpoints, args.trace_output, args.tracker, args.fall_snapshots, args.motion_dir)


if __name__ == '__main__':
    main()
