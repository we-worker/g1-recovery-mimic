"""Run a saved PartyMimic G1 policy in a local Viser browser viewer."""

import argparse
import copy
import json
from pathlib import Path
from threading import Event
import time

import mujoco
from mjviser.conversions import merge_geoms
import numpy as np
import torch
import viser

from partymimic.dr import XiLayout
from partymimic.env import DECIMATION, TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import CONTROL_DT, MotionLib
from partymimic import networks
from partymimic.networks import Policy, policy_kwargs
from partymimic.robot import get_robot
from partymimic.rotations import mat_to_quat
from viser_live_control import LiveRecovery


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--recovery-checkpoint", type=Path)
    parser.add_argument("--motion-dir", type=Path, required=True)
    parser.add_argument("--recovery-action-limit", type=float, default=0.0)
    parser.add_argument("--review-recovery", action="store_true",
                        help="show get-up reference clips in the dropdown for motion review")
    parser.add_argument("--port", type=int, default=8082)
    cli = parser.parse_args()
    device = "cuda:0"

    ckpt = torch.load(cli.checkpoint, map_location="cpu", weights_only=True)
    args = ckpt["args"]
    torch.manual_seed(args["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    networks.AMP_DTYPE = None
    robot = get_robot(args["robot"])
    kin = Kinematics(robot, device)
    motion = MotionLib.from_dir(str(cli.motion_dir), robot, kin, device)
    motion.set_interface(args["interface"], robot.tracked_bodies, args["obs_err"])
    default_pose = torch.tensor(robot.default_joint_pos_list(), device=device)
    mdp = MDP(kin, motion, default_pose, XiLayout(robot, device).dim, robot.sensing)
    sim = TrackingSim(make_sim(robot), 1, robot, motion, mdp, device, eval_mode=True)
    history_size, goal_frames = args["hist"], args["goal_frames"]
    policy = Policy(
        mdp.obs_dim,
        motion.goal_dim(goal_frames),
        robot.num_joints,
        hist=history_size,
        enc_hidden=tuple(map(int, args["enc_hidden"].split(","))),
        dec_hidden=tuple(map(int, args["dec_hidden"].split(","))),
        **policy_kwargs(args, robot),
    ).to(device)
    policy.load_state_dict(ckpt["pi"])
    policy.eval()
    recovery_policy = policy
    if cli.recovery_checkpoint:
        recovery_policy = copy.deepcopy(policy)
        recovery_ckpt = torch.load(cli.recovery_checkpoint, map_location="cpu", weights_only=True)
        recovery_policy.load_state_dict(recovery_ckpt["pi"])
    print(f"Loaded mimic {cli.checkpoint} and recovery {cli.recovery_checkpoint or cli.checkpoint}"
          f" with limit {cli.recovery_action_limit} and {len(motion.names)} clips.", flush=True)

    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    assert model.nq == 7 + robot.num_joints
    # Only the G1 visual meshes belong in the viewer; collision shapes stay in physics.
    visual_geoms = (model.geom_group == 2) & (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
    data = mujoco.MjData(model)
    reference_data = mujoco.MjData(model)
    drop_model = copy.copy(sim.sim.mj_model)
    drop_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
    drop_data = mujoco.MjData(drop_model)
    drop_active = False
    default_joints = default_pose.cpu().numpy()
    joint_lo, joint_hi = kin.q_lo.cpu().numpy(), kin.q_hi.cpu().numpy()
    ref_pos = motion.root_p.cpu().numpy()
    ref_quat = mat_to_quat(motion.root_R).cpu().numpy()
    ref_joint = motion.q.cpu().numpy()
    clip_ids = {name: idx for idx, name in enumerate(motion.names)}
    starts = motion.clip_start.cpu().numpy()
    ends = motion.clip_end.cpu().numpy()
    controller = LiveRecovery(sim, motion, policy, history_size, goal_frames, recovery_policy,
                              action_limit=cli.recovery_action_limit)
    presets = json.loads(Path(__file__).with_name("viser_live_cases.json").read_text())
    rng = np.random.default_rng()

    server = viser.ViserServer(host="127.0.0.1", port=cli.port, label="PartyMimic · 联合模型")
    server.initial_camera.position = (3.1, -2.7, 1.9)
    server.initial_camera.look_at = (0.0, 0.0, 0.85)
    server.initial_camera.up = (0.0, 0.0, 1.0)
    server.scene.configure_environment_map(environment_intensity=0.8)
    server.scene.add_grid(
        "/ground", infinite_grid=True, fade_distance=18.0, plane_opacity=1.0
    )
    reference_root = server.scene.add_frame("/reference", show_axes=False)
    policy_meshes = {}
    reference_meshes = {}
    for body in np.unique(model.geom_bodyid[visual_geoms]):
        geom_ids = np.flatnonzero(visual_geoms & (model.geom_bodyid == body)).tolist()
        mesh = merge_geoms(model, geom_ids)
        name = model.body(int(body)).name
        policy_meshes[body] = server.scene.add_mesh_trimesh(f"/policy/{name}", mesh)
        reference_meshes[body] = server.scene.add_mesh_simple(
            f"/reference/{name}",
            mesh.vertices,
            mesh.faces,
            color=(65, 145, 255),
            opacity=0.28,
            cast_shadow=False,
            receive_shadow=False,
        )
    options = tuple(name for name in motion.names if name.startswith("getup_")) if cli.review_recovery else tuple(
        name for name in motion.names if not name.startswith("getup_")
    )
    if not options:
        raise RuntimeError("the selected motion directory has no clips for this viewer mode")
    clip_menu = server.gui.add_dropdown("参考动作", options=options, initial_value=options[0])
    playing = server.gui.add_checkbox("播放", initial_value=True)
    speed = server.gui.add_dropdown("播放速度", options=("0.25×", "0.5×", "1×"), initial_value="1×")
    reset_button = server.gui.add_button("从头开始")
    push_button = server.gui.add_button("推击")
    random_button = server.gui.add_button("随机姿态从 10 米落下")
    preset_button = server.gui.add_button("复现推倒起身") if presets["push"] and not cli.review_recovery else None
    status = server.gui.add_text("状态", initial_value="就绪", disabled=True)
    show_reference = server.gui.add_checkbox("显示半透明参考动作", initial_value=True)
    use_global_ref = server.gui.add_checkbox("保留参考全局位移", initial_value=False)
    follow_camera = server.gui.add_checkbox("相机跟随 G1", initial_value=True)

    reset_requested = Event()
    push_requested = Event()
    random_requested = Event()
    preset_requested = Event()
    previous_camera_offset = np.zeros(3)
    camera_was_following = follow_camera.value

    @server.on_client_connect
    def place_camera(client):
        if follow_camera.value:
            client.camera.position = client.camera.position + previous_camera_offset

    @reset_button.on_click
    def request_reset(_event):
        reset_requested.set()

    @push_button.on_click
    def request_push(_event):
        push_requested.set()

    @random_button.on_click
    def request_random(_event):
        random_requested.set()

    if preset_button is not None:
        @preset_button.on_click
        def request_preset(_event):
            preset_requested.set()

    def draw(frame, origin_xy):
        nonlocal previous_camera_offset, camera_was_following
        if drop_active:
            data.qpos[:] = drop_data.qpos
        else:
            position, rotation, _, _, joints, _ = sim.state()
            data.qpos[:] = torch.cat((position, mat_to_quat(rotation), joints), dim=-1)[0].cpu().numpy()
        # Fix the world origin once per clip, retaining every frame's displacement.
        data.qpos[:2] -= origin_xy
        mujoco.mj_kinematics(model, data)

        with server.atomic():
            for body, handle in policy_meshes.items():
                handle.position = data.xpos[body]
                handle.wxyz = data.xquat[body]
            reference_root.visible = show_reference.value
            if show_reference.value:
                reference_data.qpos[:] = np.concatenate((ref_pos[frame], ref_quat[frame], ref_joint[frame]))
                if use_global_ref.value:
                    reference_data.qpos[:2] -= origin_xy
                else:
                    reference_data.qpos[:2] = data.qpos[:2]
                mujoco.mj_kinematics(model, reference_data)
                for body, handle in reference_meshes.items():
                    handle.position = reference_data.xpos[body]
                    handle.wxyz = reference_data.xquat[body]

        camera_offset = np.array([*data.qpos[:2], max(0.0, data.qpos[2] - 0.85)])
        if follow_camera.value:
            for client in server.get_clients().values():
                if camera_was_following:
                    shift = camera_offset - previous_camera_offset
                else:
                    shift = camera_offset - client.camera.look_at + np.array([0.0, 0.0, 0.85])
                with client.atomic():
                    client.camera.position = client.camera.position + shift
        previous_camera_offset = camera_offset
        camera_was_following = follow_camera.value

    active = None
    display_options = None
    ticks = 0
    scheduled = None
    try:
        while True:
            tick = time.monotonic()
            preset = preset_requested.is_set()
            if preset:
                preset_requested.clear()
                clip_menu.value = presets["push"]["motion"]
            selected = clip_menu.value
            start, end = int(starts[clip_ids[selected]]), int(ends[clip_ids[selected]])
            randomize_pose = random_requested.is_set() and not preset
            if selected != active or reset_requested.is_set() or randomize_pose or preset:
                reset_requested.clear()
                random_requested.clear()
                controller.reset(start)
                drop_active = randomize_pose
                if drop_active:
                    mujoco.mj_resetData(drop_model, drop_data)
                    quat = rng.normal(size=4)
                    drop_data.qpos[:7] = (*ref_pos[start, :2], 10.0, *(quat / np.linalg.norm(quat)))
                    drop_data.qpos[7:] = np.clip(
                        default_joints + rng.uniform(-0.65, 0.65, len(default_joints)), joint_lo, joint_hi
                    )
                    status.value = "随机姿态自由落下 · 10 米"
                    print(f"random drop: {selected} z=10.00 quat={drop_data.qpos[3:7].round(3).tolist()}", flush=True)
                active = selected
                current_frame = start
                origin_xy = ref_pos[start, :2]
                scheduled = presets["push"] if preset else None
                playing.value = True
                display_options = None

            options = (show_reference.value, use_global_ref.value, follow_camera.value)
            if options != display_options:
                draw(current_frame, origin_xy)
                display_options = options

            if push_requested.is_set():
                push_requested.clear()
                angle = rng.uniform(0, 2 * np.pi)
                delta = 4.5 * np.array([np.cos(angle), np.sin(angle)])
                if drop_active:
                    drop_data.qvel[:2] += delta
                else:
                    controller.push(delta)
                playing.value = True
                print(f"manual push: {active} frame={current_frame-start} delta={delta.round(3).tolist()}", flush=True)

            if not (playing.value and server.get_clients()):
                time.sleep(0.04)
                continue

            if scheduled is not None and current_frame - start == scheduled["step"]:
                controller.push(scheduled["delta"])
                print(f"preset push: {active} at {(current_frame-start)*CONTROL_DT:.2f}s", flush=True)
                scheduled = None
            old_fell, old_stood, old_resumed = controller.fell, controller.stood, controller.resumed
            if drop_active:
                mujoco.mj_step(drop_model, drop_data, nstep=DECIMATION)
                phase = "随机姿态自由落下"
                if drop_data.time >= 2.4:
                    sim.sim.data.qpos.copy_(torch.as_tensor(drop_data.qpos, device=device))
                    sim.sim.data.qvel.copy_(torch.as_tensor(drop_data.qvel, device=device))
                    drop_active = False
                    controller.begin_fall()
                    phase = "等待落稳"
                    w, x, y, z = drop_data.qpos[3:7]
                    chest_up = 2 * (x * z - w * y)
                    print(f"drop handoff: {active} z={drop_data.qpos[2]:.3f} chest_up={chest_up:+.3f}", flush=True)
            else:
                phase, _ = controller.step(min(current_frame, end - 1))
            if controller.fell and not old_fell:
                print(f"fall detected: {active} at {(current_frame-start)*CONTROL_DT:.2f}s", flush=True)
            if controller.stood and not old_stood:
                print(f"stood: {active} at {(current_frame-start)*CONTROL_DT:.2f}s", flush=True)
            if controller.resumed and not old_resumed:
                print(f"tracking reacquired: {active} at {(current_frame-start)*CONTROL_DT:.2f}s", flush=True)
            current_frame = min(current_frame + 1, end - 1)
            draw(current_frame, origin_xy)
            if ticks % 5 == 0 or controller.resumed != old_resumed:
                status.value = f"{phase} · {(current_frame-start)*CONTROL_DT:.1f} 秒"
            ticks += 1
            rate = float(speed.value.removesuffix("×"))
            time.sleep(max(0.0, CONTROL_DT / rate - (time.monotonic() - tick)))
    finally:
        server.stop()


if __name__ == "__main__":
    main()
