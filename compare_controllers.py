"""
compare_controllers.py - P vs PD controller on the same pick-and-place task

    python compare_controllers.py [--pick X Y Z] [--place X Y Z] [--mass KG] [--offset RAD]

Both controllers use the same Kp = wn^2 (wn = 15 rad/s); PD adds Kd = 2 zeta wn.
Both start `offset` rad away from the reference path. Prints a metrics table and shows a
figure of the end-effector behaviour. Metrics:
    RMS / max joint error  : tracking accuracy (rad), RMS averaged over the 6 joints
    RMS / max EE error     : Cartesian tracking error of the gripper (mm)
    placement error        : gripper-to-place-target distance at the release instant (mm)
    settling time          : time after which every joint error stays below 0.01 rad
    peak torque            : largest |tau| over all joints and samples (Nm)
    RMS torque             : control effort sqrt(mean(tau^2)) (Nm)
    saturation             : % of samples where any actuator hits its torque limit
"""

import argparse

import numpy as np
import matplotlib.pyplot as plt

from config import DEFAULT_PICK, DEFAULT_PLACE
from forward_kinematics import forward_kinematics
from pick_and_place import plan_pick_and_place, simulate_pick_and_place
from control import TORQUE_LIMITS
from demo import auto_obstacle

SETTLE_BAND = 0.01      # rad


def ee_positions(q):
    return np.array([forward_kinematics(qk)[1] for qk in q])


def metrics(plan, sim):
    t = plan['t']
    err = plan['q_d'] - sim['q']
    ee_err = np.linalg.norm(ee_positions(plan['q_d']) - ee_positions(sim['q']), axis=1)

    outside = np.where(np.abs(err).max(axis=1) > SETTLE_BAND)[0]
    settle = 0.0 if len(outside) == 0 else t[outside[-1]]
    release = next(p['t_start'] for p in plan['phases'] if p['name'] == 'Release')
    k_rel = int(np.searchsorted(t, release))

    return {
        'RMS joint error (rad)': np.sqrt(np.mean(err ** 2)),
        'Max joint error (rad)': np.abs(err).max(),
        'RMS EE error (mm)': 1000 * np.sqrt(np.mean(ee_err ** 2)),
        'Max EE error (mm)': 1000 * ee_err.max(),
        'Placement error (mm)': 1000 * np.linalg.norm(forward_kinematics(sim['q'][k_rel])[1] - plan['place']),
        'Settling time (s)': settle,
        'Peak torque (Nm)': np.abs(sim['tau']).max(),
        'RMS torque (Nm)': np.sqrt(np.mean(sim['tau'] ** 2)),
        'Saturation (% samples)': 100 * np.mean(np.any(np.abs(sim['tau']) >= TORQUE_LIMITS - 1e-9, axis=1)),
    }


COLORS = {'p': '#d62728', 'pd': '#1f77b4'}
LABELS = {'p': 'P', 'pd': 'PD'}


def plot_end_effector(plan, sims, results):
    t = plan['t']
    ee_d = ee_positions(plan['q_d'])
    ee = {c: ee_positions(sims[c]['q']) for c in sims}
    grasp = next(p['t_start'] for p in plan['phases'] if p['name'] == 'Grasp')
    release = next(p['t_start'] for p in plan['phases'] if p['name'] == 'Release')

    fig = plt.figure(figsize=(14, 9))
    fig.suptitle("End-effector tracking: P vs PD controller", fontweight='bold')

    ax = fig.add_subplot(2, 2, 1)
    for c in sims:
        ax.plot(t, 1000 * np.linalg.norm(ee_d - ee[c], axis=1), color=COLORS[c], label=LABELS[c])
    ax.set_title("End-effector position error"); ax.set_ylabel("mm")

    ax = fig.add_subplot(2, 2, 2)
    ax.plot(t, ee_d[:, 2], 'k--', label="Desired")
    for c in sims:
        ax.plot(t, ee[c][:, 2], color=COLORS[c], label=LABELS[c])
    ax.set_title("End-effector height z"); ax.set_ylabel("m")

    for a in fig.axes:
        a.set_xlabel("Time (s)"); a.grid(True, ls='--', alpha=0.4)
        a.axvline(grasp, color='orange', lw=1); a.axvline(release, color='green', lw=1)
        a.legend(fontsize=8)
    fig.axes[0].text(grasp, fig.axes[0].get_ylim()[1], " grasp", color='orange', va='top')
    fig.axes[0].text(release, fig.axes[0].get_ylim()[1], " release", color='green', va='top')

    ax = fig.add_subplot(2, 2, 3, projection='3d')
    ax.plot(*ee_d.T, 'k--', lw=1.5, label="Desired")
    for c in sims:
        ax.plot(*ee[c].T, color=COLORS[c], lw=1, label=LABELS[c])
    ax.scatter(*plan['pick'], color='magenta', marker='*', s=150, label="Pick")
    ax.scatter(*plan['place'], color='cyan', marker='P', s=120, label="Place")
    ax.set_title("End-effector path"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(2, 2, 4)
    names = ['RMS EE error (mm)', 'Max EE error (mm)', 'Placement error (mm)']
    x = np.arange(len(names))
    for i, c in enumerate(sims):
        bars = ax.bar(x + (i - 0.5) * 0.35, [results[c][n] for n in names], 0.35, color=COLORS[c], label=LABELS[c])
        ax.bar_label(bars, fmt='%.1f', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(['RMS error', 'Max error', 'Placement error'])
    ax.set_title("End-effector error metrics"); ax.set_ylabel("mm"); ax.grid(True, axis='y', ls='--', alpha=0.4)
    ax.legend(fontsize=8)

    fig.tight_layout()
    plt.show()


def compare(pick, place, mass, offset=0.03):
    obs_c, obs_r = auto_obstacle(pick, place)
    plan = plan_pick_and_place(pick, place, obs_c, obs_r)
    sims = {c: simulate_pick_and_place(plan, mass, q0_offset=offset, controller=c) for c in ('p', 'pd')}
    results = {c: metrics(plan, sims[c]) for c in sims}

    print(f"Task: pick {pick}, place {place}, payload {mass} kg, initial offset {offset} rad, "
          f"duration {plan['t'][-1]:.1f} s\n")
    print(f"{'Metric':26s}{'P':>12s}{'PD':>12s}")
    print("-" * 50)
    for name in results['p']:
        print(f"{name:26s}{results['p'][name]:12.4f}{results['pd'][name]:12.4f}")
    plot_end_effector(plan, sims, results)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--pick', type=float, nargs=3, default=DEFAULT_PICK)
    ap.add_argument('--place', type=float, nargs=3, default=DEFAULT_PLACE)
    ap.add_argument('--mass', type=float, default=1.0)
    ap.add_argument('--offset', type=float, default=0.03)
    a = ap.parse_args()
    compare(np.array(a.pick, float), np.array(a.place, float), a.mass, a.offset)
