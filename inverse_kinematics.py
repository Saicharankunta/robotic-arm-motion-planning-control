"""
inverse_kinematics.py - Module 3: Numerical Inverse Kinematics

Pose error  e = [p_target - p ; theta*u]   with R_err = R_target R^T,
            theta = arccos((tr(R_err) - 1)/2), u = rotation axis of R_err.
Update      pseudoinverse:  dq = J^+ e
            DLS:            dq = J^T (J J^T + lambda^2 I)^-1 e
Joints are clamped to their limits after every step.
"""

import numpy as np

from config import IRB120_PARAMS, Q_HOME, R_TOOL_DOWN
from forward_kinematics import forward_kinematics, compute_geometric_jacobian


def compute_pose_error(pos_target, R_target, pos_curr, R_curr):
    R_err = R_target @ R_curr.T
    theta = np.arccos(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0))
    if abs(theta) < 1e-6:
        e_rot = np.zeros(3)
    else:
        axis = np.array([R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]])
        e_rot = theta / (2.0 * np.sin(theta)) * axis
    return np.concatenate([pos_target - pos_curr, e_rot])


def inverse_kinematics(pos_target, R_target, q_init, method='dls', lamb=0.1,
                       tol=1e-4, max_iters=150, params=IRB120_PARAMS):
    """Returns (q, error history, converged, iterations)."""
    q = np.array(q_init, dtype=float)
    lim = params['joint_limits']
    q_min = np.array([l['min'] for l in lim])
    q_max = np.array([l['max'] for l in lim])
    history = []
    for i in range(max_iters):
        _, p, R, _ = forward_kinematics(q, params)
        e = compute_pose_error(pos_target, R_target, p, R)
        history.append(np.linalg.norm(e))
        if history[-1] < tol:
            return q, history, True, i
        J = compute_geometric_jacobian(q, params)
        if method == 'pseudoinverse':
            dq = np.linalg.pinv(J) @ e
        elif method == 'dls':
            dq = J.T @ np.linalg.solve(J @ J.T + lamb ** 2 * np.eye(6), e)
        else:
            raise ValueError("method must be 'pseudoinverse' or 'dls'")
        q = np.clip(q + dq, q_min, q_max)
    return q, history, False, max_iters


def solve_ik_robust(pos_target, R_target=R_TOOL_DOWN, q_seed=None, n_restarts=12, seed=0,
                    method='dls', tol=1e-4, max_iters=300, params=IRB120_PARAMS):
    """IK from the seed; if it fails, retry from a few random initial guesses."""
    rng = np.random.default_rng(seed)
    lim = params['joint_limits']
    q_seed = Q_HOME if q_seed is None else np.asarray(q_seed, dtype=float)
    guesses = [q_seed, np.array([0.0, 0.3, 0.3, 0.0, 0.9, 0.0])]
    guesses += [np.array([rng.uniform(0.6 * l['min'], 0.6 * l['max']) for l in lim]) for _ in range(n_restarts)]
    best = None
    for g in guesses:
        q, hist, ok, it = inverse_kinematics(pos_target, R_target, g, method, tol=tol, max_iters=max_iters, params=params)
        cost = (0 if ok else 1e3) + hist[-1] + 0.01 * np.linalg.norm(q - q_seed)
        if best is None or cost < best[0]:
            best = (cost, q, hist, ok, it)
        if ok:
            break
    return best[1:]
