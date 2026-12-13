"""Collision and gripper geometry checks for LIBERO expert grasps."""

from itertools import product

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def rank_parallel_jaw_grasps(
    model, data, joint_names, finger_joints, pad_geoms, site, target_geoms, points, tabletop_rotation,
    *, tilt=None,
):
    """Rank top-down grasps by IK reach, obstacle clearance and paired pad contact.

    The candidate pose and each jaw opening are evaluated in independent MuJoCo
    data. Only the real controller can confirm that a grasp survives lifting.
    """
    shadow = mujoco.MjData(model)
    shadow.qpos[:] = data.qpos
    joint_ids = np.array([model.joint(name).id for name in joint_names])
    q_indices = model.jnt_qposadr[joint_ids]
    v_indices = model.jnt_dofadr[joint_ids]
    lower, upper = model.jnt_range[joint_ids].T
    fingers = np.array([model.joint(name).qposadr[0] for name in finger_joints])
    pads = [model.geom(name).id for name in pad_geoms]
    robot_bodies = [
        body for body in range(model.nbody)
        if model.body(body).name.startswith(("robot0_link", "gripper0_"))
    ]
    robot_geoms = np.isin(model.geom_bodyid, robot_bodies)
    target_ids = tuple(sorted(model.geom(name).id for name in target_geoms))
    target_set = set(target_ids)
    initial_joints = data.qpos[q_indices].copy()
    position_jac, rotation_jac = (np.zeros((3, model.nv)) for _ in range(2))
    regularizer = .0015 * np.eye(6)
    closest_points = np.zeros(6)

    def solve_pose(point, wrist):
        for _ in range(40):
            mujoco.mj_kinematics(model, shadow)
            mujoco.mj_comPos(model, shadow)
            error = point - shadow.site_xpos[site]
            actual_wrist = shadow.site_xmat[site].reshape(3, 3)
            angle = Rotation.from_matrix(wrist @ actual_wrist.T).as_rotvec()
            if np.linalg.norm(error) < .003 and np.linalg.norm(angle) < .045:
                break
            mujoco.mj_jacSite(model, shadow, position_jac, rotation_jac, site)
            jacobian = np.vstack((position_jac[:, v_indices], .14 * rotation_jac[:, v_indices]))
            residual = np.r_[error, .14 * angle]
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + regularizer, residual)
            shadow.qpos[q_indices] = np.clip(
                shadow.qpos[q_indices] + np.clip(step, -.23, .23), lower + .01, upper - .01,
            )
        return np.linalg.norm(error) + .10 * np.linalg.norm(angle)

    def clear_of_obstacles():
        mujoco.mj_kinematics(model, shadow)
        mujoco.mj_collision(model, shadow)
        for contact in shadow.contact:
            first, second = map(int, contact.geom)
            if robot_geoms[first] == robot_geoms[second]:
                continue
            obstacle = second if robot_geoms[first] else first
            if contact.dist < -.0025 and obstacle not in target_set:
                return False
        return True

    def pad_contact_error():
        # Look for a common opening where both pads meet the target. Penalize
        # a grasp that requires one pad to penetrate before the other touches.
        best = np.inf
        for width in (.008, .013, .018, .023, .028, .033):
            shadow.qpos[fingers] = [width, -width]
            mujoco.mj_kinematics(model, shadow)
            distances = [
                min(mujoco.mj_geomDistance(model, shadow, pad, geom, .035, closest_points) for geom in target_ids)
                for pad in pads
            ]
            nearer, farther = sorted(distances)
            error = abs(farther) + .3 * abs(nearer) + 1.4 * max(0., -nearer - .005)
            best = min(best, error)
        return best

    up = np.array([0., 0., 1.])
    angles = np.linspace(-np.pi, np.pi, 12, endpoint=False)
    candidates = []
    if tilt is None:
        terminal_tolerance, approach_tolerance, contact_tolerance = .0075, .018, .007
    else:
        terminal_tolerance, approach_tolerance, contact_tolerance = .015, .025, .012
    for point, yaw in product(points, angles):
        wrist = Rotation.from_rotvec(yaw * up).as_matrix() @ tabletop_rotation
        if tilt is None:
            hover = point - .090 * wrist[:, 2]
        else:
            wrist = tilt @ wrist
            hover = point - .085 * wrist[:, 2] + .040 * up
        shadow.qpos[q_indices] = initial_joints
        shadow.qpos[fingers] = [.039, -.039]
        terminal_error = solve_pose(point, wrist)
        if terminal_error > terminal_tolerance or not clear_of_obstacles():
            continue
        contact_error = pad_contact_error()
        if contact_error > contact_tolerance:
            continue
        shadow.qpos[fingers] = [.039, -.039]
        approach_error = solve_pose(hover, wrist)
        if approach_error > approach_tolerance or not clear_of_obstacles():
            continue
        travel = np.linalg.norm(shadow.qpos[q_indices] - initial_joints)
        score = contact_error + terminal_error + .35 * approach_error + .001 * travel
        candidates.append((score, point, hover, wrist))
    return sorted(candidates, key=lambda pose: pose[0])
