"""
path_planning.py - Module 7: Path Planning (RRT in joint space)

repeat:  q_rand = goal (prob. goal_bias) or uniform sample in the joint limits
         q_near = nearest tree node;  q_new = q_near + step * unit(q_rand - q_near)
         add q_new if the edge q_near -> q_new is collision free
         stop when q_new is within `step` of the goal and the final edge is free
Then shortcut smoothing: connect random non-adjacent waypoints when the straight
edge between them is collision free and delete the waypoints in between.
"""

import numpy as np

from config import IRB120_PARAMS
from collision_detection import check_edge_collision


class RRTNode:
    def __init__(self, q, parent=None):
        self.q = np.array(q, dtype=float)
        self.parent = parent


def plan_rrt_joint_space(q_start, q_goal, obs_center, obs_radius, max_iter=3000,
                         step_size=0.15, goal_bias=0.20, seed=101):
    """Returns a list of joint waypoints (start ... goal) or None."""
    rng = np.random.default_rng(seed)
    lim = IRB120_PARAMS['joint_limits']
    q_min = np.array([l['min'] for l in lim])
    q_max = np.array([l['max'] for l in lim])
    q_goal = np.asarray(q_goal, dtype=float)

    if not check_edge_collision(q_start, q_goal, obs_center, obs_radius, num_checks=25):
        return [np.asarray(q_start, dtype=float), q_goal]          # straight line is free

    tree = [RRTNode(q_start)]
    for _ in range(max_iter):
        q_rand = q_goal if rng.random() < goal_bias else rng.uniform(q_min, q_max)
        near = tree[int(np.argmin([np.linalg.norm(n.q - q_rand) for n in tree]))]
        d = q_rand - near.q
        dist = np.linalg.norm(d)
        if dist < 1e-6:
            continue
        q_new = np.clip(near.q + d / dist * min(step_size, dist), q_min, q_max)
        if check_edge_collision(near.q, q_new, obs_center, obs_radius):
            continue
        node = RRTNode(q_new, near)
        tree.append(node)
        if np.linalg.norm(q_new - q_goal) < step_size and not check_edge_collision(q_new, q_goal, obs_center, obs_radius):
            path, cur = [q_goal], node
            while cur is not None:
                path.append(cur.q)
                cur = cur.parent
            return path[::-1]
    return None


def smooth_path_shortcut(path, obs_center, obs_radius, iters=150, seed=42):
    rng = np.random.default_rng(seed)
    path = list(path)
    for _ in range(iters):
        if len(path) <= 2:
            break
        i = rng.integers(0, len(path) - 2)
        j = rng.integers(i + 2, len(path))
        if not check_edge_collision(path[i], path[j], obs_center, obs_radius, num_checks=15):
            del path[i + 1:j]
    return path


def plan_collision_free_path(q_start, q_goal, obs_center, obs_radius):
    """RRT + smoothing (falls back to the straight edge if RRT fails)."""
    path = plan_rrt_joint_space(q_start, q_goal, obs_center, obs_radius)
    if path is None:
        return [np.asarray(q_start, dtype=float), np.asarray(q_goal, dtype=float)]
    return smooth_path_shortcut(path, obs_center, obs_radius)
