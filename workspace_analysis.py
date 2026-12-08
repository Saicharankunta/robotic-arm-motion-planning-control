"""
workspace_analysis.py - Module 4: Workspace Analysis

Monte-Carlo: sample joint vectors inside the limits, run forward kinematics and
collect the end-effector points. Volume ~ occupied voxels * voxel_size^3.
"""

import numpy as np

from config import IRB120_PARAMS
from forward_kinematics import forward_kinematics


def sample_workspace(num_samples=5000, seed=42, params=IRB120_PARAMS):
    rng = np.random.default_rng(seed)
    lim = params['joint_limits']
    q = np.column_stack([rng.uniform(l['min'], l['max'], num_samples) for l in lim])
    return np.array([forward_kinematics(qi, params)[1] for qi in q])


def workspace_metrics(points, voxel_size=0.02):
    radial = np.linalg.norm(points, axis=1)
    voxels = np.unique(np.round(points / voxel_size).astype(int), axis=0)
    return {'min_bounds': points.min(axis=0), 'max_bounds': points.max(axis=0),
            'max_reach': radial.max(), 'min_reach': radial.min(),
            'volume': len(voxels) * voxel_size ** 3}


def is_inside_workspace(p, points, threshold=0.05):
    return bool(np.min(np.linalg.norm(points - p, axis=1)) < threshold)
