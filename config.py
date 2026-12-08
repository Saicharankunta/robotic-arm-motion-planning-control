"""config.py - ABB IRB 120 parameters shared by all modules."""

import numpy as np

IRB120_PARAMS = {
    # Standard DH parameters: theta_i = q_i + theta_offset
    'dh_params': [
        {'theta_offset': 0.0,      'd': 0.290, 'a': 0.0,   'alpha': -np.pi / 2},  # Joint 1
        {'theta_offset': -np.pi/2, 'd': 0.0,   'a': 0.270, 'alpha': 0.0},         # Joint 2
        {'theta_offset': 0.0,      'd': 0.0,   'a': 0.070, 'alpha': -np.pi / 2},  # Joint 3
        {'theta_offset': 0.0,      'd': 0.302, 'a': 0.0,   'alpha': np.pi / 2},   # Joint 4
        {'theta_offset': 0.0,      'd': 0.0,   'a': 0.0,   'alpha': -np.pi / 2},  # Joint 5
        {'theta_offset': np.pi,    'd': 0.072, 'a': 0.0,   'alpha': 0.0},         # Joint 6
    ],

    # Joint position limits (rad)
    'joint_limits': [
        {'min': -2.8797, 'max': 2.8797},
        {'min': -1.9198, 'max': 1.9198},
        {'min': -1.9198, 'max': 1.2217},
        {'min': -2.7925, 'max': 2.7925},
        {'min': -2.0943, 'max': 2.0943},
        {'min': -6.9813, 'max': 6.9813},
    ],

    # Actuator torque limits (Nm)
    'torque_limits': [40.0, 40.0, 35.0, 15.0, 15.0, 10.0],

    # Link masses (kg) - each link is a POINT MASS located at its COM
    'masses': [6.215, 3.067, 2.244, 2.944, 1.219, 0.211],

    # Link COM expressed in its own DH frame (m)
    'com_vectors': [
        np.array([0.0, -0.042, 0.119]),
        np.array([0.135, 0.0, 0.0]),
        np.array([0.035, 0.0, 0.05]),
        np.array([0.0, 0.0, 0.15]),
        np.array([0.0, 0.0, 0.01]),
        np.array([0.0, 0.0, 0.01]),
    ],

    # Payload: point mass carried at the flange (link 6 frame)
    'payload_com': np.array([0.0, 0.0, 0.02]),
}

# Small rotor (armature) inertia added to every joint (kg m^2). Point-mass links
# have no inertia about an axis passing through their own COM (joint 6), which
# would make the mass matrix singular.
ARMATURE = np.array([0.001] * 6)

N_JOINTS = 6
Q_HOME = np.zeros(N_JOINTS)
GRAVITY = np.array([0.0, 0.0, -9.81])

# Tool pointing straight down (top-down grasp)
R_TOOL_DOWN = np.array([[1.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0],
                        [0.0, 0.0, -1.0]])

DEFAULT_PICK = np.array([0.35, 0.0, 0.1])
DEFAULT_PLACE = np.array([0.0, 0.35, 0.2])
