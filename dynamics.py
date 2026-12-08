"""
dynamics.py - Module 5: Newton-Euler Inverse Dynamics & Forward Dynamics

Equation of motion:   M(q) qddot + C(q,qdot) qdot + G(q) = tau

Every link is a POINT MASS m_i at its centre of mass r_i (no inertia tensor),
the payload is added to link 6. All vectors of link i are in its DH frame i.
R_i, P_i : rotation / origin of frame i seen from frame i-1
z_i      : joint axis seen in frame i  = R_i^T [0,0,1]
p*_i     : P_i expressed in frame i    = R_i^T P_i

Forward recursion (base -> tip), base acceleration a_0 = -g:
    w_i    = R_i^T w_{i-1} + qdot_i z_i
    wdot_i = R_i^T wdot_{i-1} + qddot_i z_i + (R_i^T w_{i-1}) x (qdot_i z_i)
    a_i    = R_i^T a_{i-1} + wdot_i x p*_i + w_i x (w_i x p*_i)
    a_ci   = a_i + wdot_i x r_i + w_i x (w_i x r_i)
Backward recursion (tip -> base):
    f_i  = R_{i+1} f_{i+1} + m_i a_ci
    n_i  = R_{i+1} n_{i+1} + P_{i+1} x (R_{i+1} f_{i+1}) + r_i x m_i a_ci
    tau_i = (n_i + p*_i x f_i) . z_i

Note (correction w.r.t. the notebook): the joint axis is R_i^T z0 in frame i and
the torque is the moment projected on THAT axis. The notebook used z0 in every
frame, which gave every joint the torque of its neighbour.

M(q) column j = NewtonEuler(q, 0, e_j, g = 0);   C qdot + G = NewtonEuler(q, qdot, 0).
Forward dynamics:  qddot = M^-1 (tau - C qdot - G).
"""

import numpy as np

from config import IRB120_PARAMS, N_JOINTS, GRAVITY, ARMATURE
from forward_kinematics import dh_transform


def link_model(load=0.0):
    """Link masses and COMs; the payload is lumped into link 6."""
    masses = list(IRB120_PARAMS['masses'])
    coms = [c.copy() for c in IRB120_PARAMS['com_vectors']]
    if load > 0.0:
        m_tot = masses[5] + load
        coms[5] = (masses[5] * coms[5] + load * IRB120_PARAMS['payload_com']) / m_tot
        masses[5] = m_tot
    return masses, coms


def newton_euler(q, qdot, qddot, load=0.0, g=GRAVITY):
    """Joint torques needed for the motion (q, qdot, qddot)."""
    masses, coms = link_model(load)
    dh = IRB120_PARAMS['dh_params']

    R, P = [], []
    for i in range(N_JOINTS):
        A = dh_transform(dh[i]['a'], dh[i]['alpha'], dh[i]['d'], q[i] + dh[i]['theta_offset'])
        R.append(A[:3, :3])
        P.append(A[:3, 3])

    z0 = np.array([0.0, 0.0, 1.0])
    w, wd, a = np.zeros(3), np.zeros(3), -np.asarray(g, dtype=float)
    Z, PS, AC = [], [], []
    for i in range(N_JOINTS):                                   # forward recursion
        Rt = R[i].T
        z = Rt @ z0
        ps = Rt @ P[i]
        w_prev = Rt @ w
        w = w_prev + qdot[i] * z
        wd = Rt @ wd + qddot[i] * z + np.cross(w_prev, qdot[i] * z)
        a = Rt @ a + np.cross(wd, ps) + np.cross(w, np.cross(w, ps))
        AC.append(a + np.cross(wd, coms[i]) + np.cross(w, np.cross(w, coms[i])))
        Z.append(z)
        PS.append(ps)

    tau = np.zeros(N_JOINTS)
    f_next, n_next = np.zeros(3), np.zeros(3)
    for i in reversed(range(N_JOINTS)):                         # backward recursion
        R_next, P_next = (R[i + 1], P[i + 1]) if i < N_JOINTS - 1 else (np.eye(3), np.zeros(3))
        F = masses[i] * AC[i]
        f_ext = R_next @ f_next
        f = f_ext + F
        n = R_next @ n_next + np.cross(P_next, f_ext) + np.cross(coms[i], F)
        tau[i] = (n + np.cross(PS[i], f)) @ Z[i]
        f_next, n_next = f, n
    return tau


def mass_matrix(q, load=0.0):
    M = np.zeros((N_JOINTS, N_JOINTS))
    for j in range(N_JOINTS):
        e = np.zeros(N_JOINTS)
        e[j] = 1.0
        M[:, j] = newton_euler(q, np.zeros(N_JOINTS), e, load, g=np.zeros(3))
    return 0.5 * (M + M.T) + np.diag(ARMATURE)


def bias_forces(q, qdot, load=0.0):
    """C(q, qdot) qdot + G(q)."""
    return newton_euler(q, qdot, np.zeros(N_JOINTS), load)


def gravity_torque(q, load=0.0):
    return newton_euler(q, np.zeros(N_JOINTS), np.zeros(N_JOINTS), load)


def forward_dynamics(q, qdot, tau, load=0.0):
    return np.linalg.solve(mass_matrix(q, load), tau - bias_forces(q, qdot, load))
