"""
collision_detection.py - Module 9a: Collision Detection

Links are the segments between consecutive DH frame origins; the obstacle is a
sphere (centre c, radius R). Distance from c to a segment [p0, p1]:
    u = clip((c - p0).(p1 - p0) / |p1 - p0|^2, 0, 1),   d = |c - (p0 + u (p1 - p0))|
Collision if d < R + safety margin for any link.
"""

import numpy as np

from forward_kinematics import joint_positions

SAFETY_MARGIN = 0.03   # m


def segment_point_distance(p0, p1, point):
    v, w = p1 - p0, point - p0
    vv = np.dot(v, v)
    if vv < 1e-8:
        return np.linalg.norm(w)
    u = np.clip(np.dot(w, v) / vv, 0.0, 1.0)
    return np.linalg.norm(point - (p0 + u * v))


def is_configuration_colliding(q, obs_center, obs_radius):
    if obs_center is None:
        return False
    pts = joint_positions(q)
    return any(segment_point_distance(pts[i], pts[i + 1], obs_center) < obs_radius + SAFETY_MARGIN
               for i in range(len(pts) - 1))


def check_edge_collision(q_start, q_end, obs_center, obs_radius, num_checks=10):
    """Checks configurations along the straight joint-space line q_start -> q_end."""
    if obs_center is None:
        return False
    q_start, q_end = np.asarray(q_start), np.asarray(q_end)
    return any(is_configuration_colliding(q_start + u * (q_end - q_start), obs_center, obs_radius)
               for u in np.linspace(0.0, 1.0, num_checks))
