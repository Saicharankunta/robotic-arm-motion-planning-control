"""
demo.py - run_pick_and_place_demo(pick_pos, place_pos, load_mass)

Shows only two windows: the MuJoCo view of the robot doing the
pick-and-place, and a live graph of the applied joint torques.
"""

import numpy as np

from collision_detection import is_configuration_colliding
from pick_and_place import plan_pick_and_place, simulate_pick_and_place
from dashboard import LiveTorquePlot
from mujoco_view import show_in_mujoco_viewer


def auto_obstacle(pick, place, lift=0.08, radius=0.05):
    """Sphere half-way along the arc between pick and place, above the table."""
    a1, a2 = np.arctan2(pick[1], pick[0]), np.arctan2(place[1], place[0])
    a = a1 + 0.5 * ((a2 - a1 + np.pi) % (2 * np.pi) - np.pi)
    r = 0.5 * (np.linalg.norm(pick[:2]) + np.linalg.norm(place[:2]))
    return np.array([r * np.cos(a), r * np.sin(a), 0.5 * (pick[2] + place[2]) + lift]), radius


def run_pick_and_place_demo(pick_pos, place_pos, load_mass, obstacle='auto', obstacle_radius=0.05):
    pick_pos, place_pos = np.asarray(pick_pos, float), np.asarray(place_pos, float)

    if isinstance(obstacle, str):
        obs_c, obs_r = auto_obstacle(pick_pos, place_pos, radius=obstacle_radius)
    elif obstacle is None:
        obs_c, obs_r = None, None
    else:
        obs_c, obs_r = np.asarray(obstacle, float), obstacle_radius

    plan = plan_pick_and_place(pick_pos, place_pos, obs_c, obs_r)
    if obs_c is not None and any(is_configuration_colliding(q, obs_c, obs_r) for q in plan['q_targets'].values()):
        obs_c = obs_r = None                       # obstacle touches a task pose: drop it
        plan = plan_pick_and_place(pick_pos, place_pos)
    sim = simulate_pick_and_place(plan, load_mass)

    torque_plot = LiveTorquePlot(plan, sim)
    show_in_mujoco_viewer(sim['q'], plan['t'][1] - plan['t'][0], obs_c, obs_r, pick_pos, place_pos,
                           sim['attached'], on_start=torque_plot.reset, on_frame=torque_plot.update,
                           on_finish=torque_plot.finish, on_idle=torque_plot.idle,
                           restart_requested=torque_plot.take_restart)
    return plan, sim
