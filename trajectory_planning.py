"""
trajectory_planning.py - Module 6: Trajectory Generation

1. Quintic polynomial (q, qdot, qddot specified at both ends)
2. Trapezoidal velocity profile (linear segment with parabolic blends)
3. Piecewise quintic through several waypoints
4. Cartesian straight line + SLERP orientation, solved with numerical IK
"""

import numpy as np

from config import N_JOINTS
from inverse_kinematics import inverse_kinematics


def plan_quintic_segment(q0, qf, v0, vf, a0, af, tf):
    """Coefficients c0..c5 of q(t) = c0 + c1 t + ... + c5 t^5."""
    M = np.array([[1, 0, 0, 0, 0, 0],
                  [0, 1, 0, 0, 0, 0],
                  [0, 0, 2, 0, 0, 0],
                  [1, tf, tf**2, tf**3, tf**4, tf**5],
                  [0, 1, 2*tf, 3*tf**2, 4*tf**3, 5*tf**4],
                  [0, 0, 2, 6*tf, 12*tf**2, 20*tf**3]], dtype=float)
    return np.linalg.solve(M, [q0, v0, a0, qf, vf, af])


def _eval_quintic(c, t):
    q = c[0] + c[1]*t + c[2]*t**2 + c[3]*t**3 + c[4]*t**4 + c[5]*t**5
    qd = c[1] + 2*c[2]*t + 3*c[3]*t**2 + 4*c[4]*t**3 + 5*c[5]*t**4
    qdd = 2*c[2] + 6*c[3]*t + 12*c[4]*t**2 + 20*c[5]*t**3
    return q, qd, qdd


def generate_quintic_trajectory(q_start, q_goal, duration, freq):
    t = np.linspace(0, duration, int(duration * freq) + 1)
    q, qd, qdd = (np.zeros((len(t), N_JOINTS)) for _ in range(3))
    for j in range(N_JOINTS):
        c = plan_quintic_segment(q_start[j], q_goal[j], 0, 0, 0, 0, duration)
        q[:, j], qd[:, j], qdd[:, j] = _eval_quintic(c, t)
    return t, q, qd, qdd


def generate_trapezoidal_trajectory(q_start, q_goal, duration, freq, alpha=0.25):
    t = np.linspace(0, duration, int(duration * freq) + 1)
    q, qd, qdd = (np.zeros((len(t), N_JOINTS)) for _ in range(3))
    tb = alpha * duration
    for j in range(N_JOINTS):
        diff = q_goal[j] - q_start[j]
        if abs(diff) < 1e-9:
            q[:, j] = q_start[j]
            continue
        acc = diff / (tb * (duration - tb))
        for i, tc in enumerate(t):
            if tc <= tb:
                q[i, j], qd[i, j], qdd[i, j] = q_start[j] + 0.5 * acc * tc**2, acc * tc, acc
            elif tc <= duration - tb:
                q[i, j], qd[i, j] = q_start[j] + acc * tb * (tc - 0.5 * tb), acc * tb
            else:
                q[i, j], qd[i, j], qdd[i, j] = q_goal[j] - 0.5 * acc * (duration - tc)**2, acc * (duration - tc), -acc
    return t, q, qd, qdd


def generate_piecewise_quintic(waypoints, durations, freq):
    """Zero velocity/acceleration at both ends; interior velocities from finite differences."""
    wp = [np.asarray(w, dtype=float) for w in waypoints]
    n = len(wp)
    v, a = np.zeros((n, N_JOINTS)), np.zeros((n, N_JOINTS))
    for i in range(1, n - 1):
        s1 = (wp[i] - wp[i - 1]) / durations[i - 1]
        s2 = (wp[i + 1] - wp[i]) / durations[i]
        v[i] = 0.5 * (s1 + s2)
        a[i] = (v[i] - s1) / (0.5 * (durations[i - 1] + durations[i]))

    T, Q, QD, QDD, offset = [], [], [], [], 0.0
    for i in range(n - 1):
        tf = durations[i]
        t = np.linspace(0, tf, max(int(round(tf * freq)), 1) + 1)
        q, qd, qdd = (np.zeros((len(t), N_JOINTS)) for _ in range(3))
        for j in range(N_JOINTS):
            c = plan_quintic_segment(wp[i][j], wp[i + 1][j], v[i, j], v[i + 1, j], a[i, j], a[i + 1, j], tf)
            q[:, j], qd[:, j], qdd[:, j] = _eval_quintic(c, t)
        s = 0 if i == 0 else 1                      # do not repeat the shared waypoint
        T.append(t[s:] + offset); Q.append(q[s:]); QD.append(qd[s:]); QDD.append(qdd[s:])
        offset += tf
    return np.concatenate(T), np.vstack(Q), np.vstack(QD), np.vstack(QDD)


def slerp_orientation(R_start, R_goal, fraction):
    R_diff = R_start.T @ R_goal
    theta = np.arccos(np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0))
    if abs(theta) < 1e-6:
        return R_start.copy()
    axis = np.array([R_diff[2, 1] - R_diff[1, 2], R_diff[0, 2] - R_diff[2, 0],
                     R_diff[1, 0] - R_diff[0, 1]]) / (2.0 * np.sin(theta))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    th = theta * fraction
    return R_start @ (np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K))


def generate_cartesian_trajectory(pos_start, R_start, pos_goal, R_goal, duration, freq, q_init):
    t = np.linspace(0, duration, int(duration * freq) + 1)
    q = np.zeros((len(t), N_JOINTS))
    q_cur = np.array(q_init, dtype=float)
    for i, tc in enumerate(t):
        s = tc / duration
        q_cur, _, _, _ = inverse_kinematics(pos_start + s * (pos_goal - pos_start),
                                            slerp_orientation(R_start, R_goal, s),
                                            q_cur, method='dls', lamb=0.08, max_iters=100)
        q[i] = q_cur
    dt = t[1] - t[0]
    qd = np.gradient(q, axis=0) / dt
    return t, q, qd, np.gradient(qd, axis=0) / dt
