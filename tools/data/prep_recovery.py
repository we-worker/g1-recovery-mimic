"""Build a mixed G1 tracking and recovery library from retargeted LAFAN1."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from mjlab.scene import Scene

from partymimic.env import make_scene_cfg
from partymimic.robot import get_robot


def getups(root_pos, root_quat, fps):
    z = root_pos[:, 2]
    w, x, y, qz = root_quat.T
    forward_z = 2 * (x * qz - w * y)
    upright = 1 - 2 * (x * x + y * y)
    ground = (z < 0.25) & (np.abs(forward_z) > 0.55)
    standing = (z > 0.70) & (upright > 0.85)
    hold = round(0.35 * fps)
    start = None
    for i in range(len(z) - hold):
        if ground[i]:
            if start is None or i - start > 5 * fps:
                start = i
        elif start is not None and standing[i : i + hold].all():
            if 0.65 * fps <= i - start <= 5 * fps:
                side = "supine" if forward_z[start] > 0 else "prone"
                yield slice(start, i + hold), side
            start = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = Scene(make_scene_cfg(get_robot("g1mj"), 1), device="cpu").compile()
    data = mujoco.MjData(model)
    floor = model.geom("terrain").id
    counts = {"prone": 0, "supine": 0}
    for source in sorted(args.source.glob("*.npz")):
        if not source.stem.startswith("fallAndGetUp"):
            dest = args.output / source.name
            if not dest.exists():
                dest.symlink_to(source.resolve())
            continue
        with np.load(source) as clip:
            fps = float(clip["fps"].reshape(-1)[0])
            p, q, joints = clip["body_pos_w"], clip["body_quat_w"], clip["joint_pos"]
            for frames, side in getups(p[:, 0], q[:, 0], fps):
                name = f"getup_{side}_{source.stem}_{frames.start:05d}.npz"
                pos = p[frames].copy()
                for i, row in enumerate(np.c_[pos[:, 0], q[frames, 0], joints[frames]]):
                    data.qpos[:] = row
                    mujoco.mj_forward(model, data)
                    depth = max((max(0.0, -c.dist) for c in data.contact if floor in (c.geom1, c.geom2)), default=0.0)
                    pos[i, :, 2] += depth
                np.savez(args.output / name, fps=clip["fps"], joint_pos=joints[frames],
                         body_pos_w=pos, body_quat_w=q[frames])
                counts[side] += 1
    print(counts)


if __name__ == "__main__":
    main()
