"""
control.py - Module 8: Feedback Control (computed torque)

    e   = q_d - q,   edot = qdot_d - qdot
    tau = M(q) (qddot_d + Kp e + Kd edot) + C(q,qdot) qdot + G(q),   |tau_i| <= tau_i,max

P controller (no derivative term):
    tau = M(q) (qddot_d + Kp e) + C(q,qdot) qdot + G(q)      ->   e'' + Kp e = 0
With nothing to remove energy the error only oscillates (zeta = 0).

PD closed loop:  e'' + Kd e' + Kp e = 0. Gains are chosen from a 2nd-order
design  Kp = wn^2, Kd = 2 zeta wn  with zeta = 1 (critically damped, no overshoot)
and wn = 15 rad/s (~0.27 s settling, much faster than the 1-3 s trajectory
segments, while wn*dt = 0.15 keeps the 100 Hz integration stable).

The robot is simulated with forward dynamics, integrated with semi-implicit Euler.
"""

import numpy as np

from config import IRB120_PARAMS, N_JOINTS
from dynamics import mass_matrix, bias_forces

TORQUE_LIMITS = np.array(IRB120_PARAMS['torque_limits'])


def critically_damped_gains(wn=15.0, zeta=1.0):
    return wn ** 2, 2.0 * zeta * wn


def computed_torque(q, qdot, q_ref, qd_ref, qdd_ref, kp, kd, load, M, h):
    v = qdd_ref + kp * (q_ref - q) + kd * (qd_ref - qdot)
    return np.clip(M @ v + h, -TORQUE_LIMITS, TORQUE_LIMITS)


def p_torque(q, q_ref, qdd_ref, kp, M, h):
    return np.clip(M @ (qdd_ref + kp * (q_ref - q)) + h, -TORQUE_LIMITS, TORQUE_LIMITS)


def simulate_closed_loop(t, q_d, qd_d, qdd_d, load, q0, kp, kd, controller='pd'):
    """
    controller          : 'pd' (computed torque with Kp, Kd) or 'p' (Kp only, Kd ignored)
    t, q_d, qd_d, qdd_d : reference trajectory (N samples)
    load                : payload mass at every sample (N,)
    Returns actual joint positions, velocities and applied torques (N, 6).
    """
    n = len(t)
    q_sim, qd_sim, tau_sim = (np.zeros((n, N_JOINTS)) for _ in range(3))
    q, qd = np.array(q0, dtype=float), np.zeros(N_JOINTS)
    for k in range(n):
        M, h = mass_matrix(q, load[k]), bias_forces(q, qd, load[k])
        if controller == 'p':
            tau = p_torque(q, q_d[k], qdd_d[k], kp, M, h)
        else:
            tau = computed_torque(q, qd, q_d[k], qd_d[k], qdd_d[k], kp, kd, load[k], M, h)
        q_sim[k], qd_sim[k], tau_sim[k] = q, qd, tau
        if k < n - 1:
            dt = t[k + 1] - t[k]
            qd = qd + np.linalg.solve(M, tau - h) * dt
            q = q + qd * dt
    return q_sim, qd_sim, tau_sim
