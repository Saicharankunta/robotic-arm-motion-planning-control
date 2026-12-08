"""
forward_kinematics.py - Module 1: Forward Kinematics & Jacobian

DH transform:  A_i = Rz(theta) Tz(d) Tx(a) Rx(alpha),   theta = q_i + offset_i
FK:            T_0^6 = A_1 A_2 ... A_6
Jacobian col:  J_i = [ z_{i-1} x (p_ee - p_{i-1}) ; z_{i-1} ]
"""

import numpy as np

from config import IRB120_PARAMS, N_JOINTS


def dh_transform(a, alpha, d, theta):
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca,  st * sa, a * ct],
                     [st,  ct * ca, -ct * sa, a * st],
                     [0.0, sa,       ca,      d],
                     [0.0, 0.0,      0.0,     1.0]])


def rotation_matrix_to_rpy(R):
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy >= 1e-6:
        return np.array([np.arctan2(R[2, 1], R[2, 2]), np.arctan2(-R[2, 0], sy), np.arctan2(R[1, 0], R[0, 0])])
    return np.array([np.arctan2(-R[1, 2], R[1, 1]), np.arctan2(-R[2, 0], sy), 0.0])


def forward_kinematics(q, params=IRB120_PARAMS):
    """Returns (list of 7 transforms T_0^0..T_0^6, position, rotation, rpy)."""
    dh = params['dh_params']
    T = np.eye(4)
    transforms = [T.copy()]
    for i in range(N_JOINTS):
        T = T @ dh_transform(dh[i]['a'], dh[i]['alpha'], dh[i]['d'], q[i] + dh[i]['theta_offset'])
        transforms.append(T.copy())
    return transforms, T[:3, 3], T[:3, :3], rotation_matrix_to_rpy(T[:3, :3])


def joint_positions(q, params=IRB120_PARAMS):
    """(7, 3) origins of all frames - the robot skeleton."""
    return np.array([T[:3, 3] for T in forward_kinematics(q, params)[0]])


def compute_geometric_jacobian(q, params=IRB120_PARAMS):
    """6x6 geometric Jacobian [linear; angular]."""
    transforms, p_ee, _, _ = forward_kinematics(q, params)
    J = np.zeros((6, N_JOINTS))
    for i in range(N_JOINTS):
        z, p = transforms[i][:3, 2], transforms[i][:3, 3]
        J[:3, i] = np.cross(z, p_ee - p)
        J[3:, i] = z
    return J
