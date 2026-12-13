"""Pose search for rim grasps on a separate MuJoCo state."""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class RimPose:
    score: float
    error: float
    wrist: np.ndarray
    contact: np.ndarray
    radial: np.ndarray
    tilt: float
    bearing_offset: float


def rank_rim_poses(
    model, data, joint_names, site, base_body, center, bounds, wrist_down, *, ignored_contact_geoms=None
):
    """Rank poses by joint-limited IK error and estimated travel from the current posture."""
    shadow = mujoco.MjData(model)
    joint_ids = np.array([model.joint(name).id for name in joint_names])
    q_ids = model.jnt_qposadr[joint_ids]
    v_ids = model.jnt_dofadr[joint_ids]
    limits = model.jnt_range[joint_ids]
    pos_jac, rot_jac = (np.zeros((3, model.nv)) for _ in range(2))
    regularizer = .002 * np.eye(6)
    initial = data.qpos[q_ids].copy()
    shadow.qpos[:] = data.qpos
    base = data.xpos[base_body]
    up = np.array([0., 0., 1.])
    lower, upper = bounds
    bearing = np.arctan2(base[1] - center[1], base[0] - center[0])
    radius = np.clip((upper[:2] - lower[:2]).min() * .44, .034, .055)

    def pose_error(target, wrist):
        for _ in range(35):
            mujoco.mj_kinematics(model, shadow)
            mujoco.mj_comPos(model, shadow)
            position = target - shadow.site_xpos[site]
            orientation = Rotation.from_matrix(wrist @ shadow.site_xmat[site].reshape(3, 3).T).as_rotvec()
            if np.linalg.norm(position) < .009 and np.linalg.norm(orientation) < .09:
                break
            mujoco.mj_jacSite(model, shadow, pos_jac, rot_jac, site)
            jac = np.vstack((pos_jac[:, v_ids], .14 * rot_jac[:, v_ids]))
            residual = np.r_[position, .14 * orientation]
            step = jac.T @ np.linalg.solve(jac @ jac.T + regularizer, residual)
            shadow.qpos[q_ids] = np.clip(
                shadow.qpos[q_ids] + np.clip(step, -.24, .24), limits[:, 0] + .025, limits[:, 1] - .025,
            )
        return np.linalg.norm(position) + .08 * np.linalg.norm(orientation)

    offsets = (0., .55, -.55, 1., -1.)
    robot_geom = None
    if ignored_contact_geoms is not None:
        robot_bodies = [
            i for i in range(model.nbody)
            if model.body(i).name.startswith(("robot0_link", "gripper0_"))
        ]
        robot_geom = np.isin(model.geom_bodyid, robot_bodies)
        offsets += (1.45, -1.45)

    candidates = []
    for offset in offsets:
        angle = bearing + offset
        radial = np.array([np.cos(angle), np.sin(angle), 0.])
        yaw = angle % np.pi - np.pi / 2
        down = Rotation.from_rotvec(up * yaw).as_matrix() @ wrist_down
        contact = center + radius * radial
        contact[2] = upper[2] - .010
        for tilt in (0., 22., 38., 54.):
            wrist = Rotation.from_rotvec(np.cross(up, radial) * np.deg2rad(tilt)).as_matrix() @ down
            shadow.qpos[q_ids] = initial
            error = pose_error(contact, wrist)
            score = error + .009 * np.linalg.norm(shadow.qpos[q_ids] - initial) + .003 * abs(offset)
            if robot_geom is not None and error <= .055:
                mujoco.mj_kinematics(model, shadow)
                mujoco.mj_collision(model, shadow)
                for collision in shadow.contact:
                    first, second = map(int, collision.geom)
                    if robot_geom[first] == robot_geom[second]:
                        continue
                    obstacle = second if robot_geom[first] else first
                    if obstacle not in ignored_contact_geoms and collision.dist < -.0005:
                        score += .08 + 3 * min(.04, -collision.dist)
            candidates.append(RimPose(score, error, wrist, contact, radial, tilt, offset))
    return sorted(candidates, key=lambda pose: pose.score)
