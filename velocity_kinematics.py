"""
velocity_kinematics.py - Module 2: Velocity Kinematics

Forward:  [v; w] = J(q) qdot
Inverse:  qdot = J^T (J J^T + lambda^2 I)^-1 [v; w]      (damped least squares)
Dexterity: manipulability w = sqrt(det(J J^T))
"""

import numpy as np

from config import IRB120_PARAMS
from forward_kinematics import compute_geometric_jacobian


def end_effector_velocity(q, qdot, params=IRB120_PARAMS):
    return compute_geometric_jacobian(q, params) @ np.asarray(qdot)


def joint_velocity_from_twist(q, twist, lamb=0.01, params=IRB120_PARAMS):
    J = compute_geometric_jacobian(q, params)
    return J.T @ np.linalg.solve(J @ J.T + lamb ** 2 * np.eye(6), np.asarray(twist))


def manipulability(q, params=IRB120_PARAMS):
    J = compute_geometric_jacobian(q, params)
    return np.sqrt(max(np.linalg.det(J @ J.T), 0.0))
