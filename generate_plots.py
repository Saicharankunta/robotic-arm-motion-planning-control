"""
generate_plots.py - builds the 7 report plots from the project's own modules and saves them.

    python generate_plots.py [--pick X Y Z] [--place X Y Z] [--mass KG]

Output (folder plots/): 1_ik_convergence.png ... 7_joint_torques.png and all_plots.pdf.
No window is opened.
"""

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from config import IRB120_PARAMS, N_JOINTS, Q_HOME, R_TOOL_DOWN, DEFAULT_PICK, DEFAULT_PLACE
from forward_kinematics import forward_kinematics, joint_positions, compute_geometric_jacobian
from inverse_kinematics import inverse_kinematics, compute_pose_error
from workspace_analysis import sample_workspace
from collision_detection import segment_point_distance, is_configuration_colliding, SAFETY_MARGIN
from pick_and_place import plan_pick_and_place, simulate_pick_and_place
from demo import auto_obstacle

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
VEL_LIMIT, ACC_LIMIT = 4.36, 20.0          # rad/s, rad/s^2 (datasheet / engineering bound)


# ---------------------------------------------------------------- 1. IK convergence
def plot_ik_convergence(pick, place, n_iters=25):
    """Runs the real DLS solver for 0, 1, 2 ... n_iters iterations (tol = 0, same start)
    and measures the pose error after each count. The start is the wrist-down guess that
    solve_ik_robust also tries (the all-zeros home pose is a wrist singularity)."""
    q_start = np.array([0.0, 0.3, 0.3, 0.0, 0.9, 0.0])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, target, style in (("Pick", pick, 'o-'), ("Place", place, 's--')):
        pos_err, ori_err = [], []
        for k in range(n_iters + 1):
            q, _, _, _ = inverse_kinematics(target, R_TOOL_DOWN, q_start, method='dls', tol=0.0, max_iters=k)
            _, p, R, _ = forward_kinematics(q)
            e = compute_pose_error(target, R_TOOL_DOWN, p, R)
            pos_err.append(np.linalg.norm(e[:3])); ori_err.append(np.linalg.norm(e[3:]))
        axs[0].semilogy(np.maximum(pos_err, 1e-13), style, ms=4, label=name)
        axs[1].semilogy(np.maximum(ori_err, 1e-13), style, ms=4, label=name)
    for ax, title, unit in zip(axs, ("Position error", "Orientation error"), ("m", "rad")):
        ax.axhline(1e-4, color='k', ls='--', lw=1, label="tolerance 1e-4")
        ax.set_title(title); ax.set_xlabel("Iteration"); ax.set_ylabel(f"Error ({unit})")
        ax.grid(True, which='both', ls=':', alpha=0.5); ax.legend()
    fig.suptitle("IK convergence (damped least squares)", fontweight='bold')
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 2. Jacobian check
def numerical_jacobian(q, h=1e-6):
    """Central finite differences of forward kinematics."""
    J = np.zeros((6, N_JOINTS))
    for i in range(N_JOINTS):
        dq = np.zeros(N_JOINTS); dq[i] = h
        _, p1, R1, _ = forward_kinematics(q + dq)
        _, p0, R0, _ = forward_kinematics(q - dq)
        J[:3, i] = (p1 - p0) / (2 * h)
        S = R1 @ R0.T                                        # = exp(2h [w]x)
        W = (S - S.T) / (4 * h)                              # skew part ~ [w]x, error O(h^2)
        J[3:, i] = [W[2, 1], W[0, 2], W[1, 0]]
    return J


def plot_jacobian_check(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    lim = IRB120_PARAMS['joint_limits']
    err = np.array([np.linalg.norm(compute_geometric_jacobian(q) - numerical_jacobian(q))
                    for q in (np.array([rng.uniform(l['min'], l['max']) for l in lim]) for _ in range(n))])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(err, bins=30, color='#2ecc71', edgecolor='k', alpha=0.8)
    ax.axvline(err.mean(), color='r', ls='--', label=f"mean {err.mean():.2e}")
    ax.axvline(err.max(), color='k', ls=':', label=f"max {err.max():.2e}")
    ax.set_title(f"Geometric vs numerical Jacobian ({n} random configurations)", fontweight='bold')
    ax.set_xlabel("Frobenius norm of the difference"); ax.set_ylabel("Count")
    ax.grid(True, ls='--', alpha=0.5); ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 3. Workspace
def _sphere(c, r, n=20):
    u, v = np.mgrid[0:2 * np.pi:complex(n), 0:np.pi:complex(n // 2)]
    return c[0] + r * np.cos(u) * np.sin(v), c[1] + r * np.sin(u) * np.sin(v), c[2] + r * np.cos(v)


def plot_workspace(pick, place, obs_c, obs_r, n_samples=15000):
    pts = sample_workspace(n_samples)
    fig = plt.figure(figsize=(16, 5.5), layout='constrained')
    ax = fig.add_subplot(1, 3, 1, projection='3d')
    sc = ax.scatter(*pts.T, c=pts[:, 2], cmap='viridis', s=1, alpha=0.25)
    home = joint_positions(Q_HOME)
    ax.plot(*home.T, '-o', color='red', lw=3, ms=5, label="Home pose")
    ax.scatter(*pick, color='magenta', marker='*', s=200, edgecolor='k', label="Pick")
    ax.scatter(*place, color='cyan', marker='P', s=150, edgecolor='k', label="Place")
    if obs_c is not None:
        ax.plot_surface(*_sphere(obs_c, obs_r), color='black', alpha=0.6)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)", labelpad=6)
    ax.set_title("Reachable workspace"); ax.view_init(elev=25, azim=-130)
    ax.legend(fontsize=8)
    for k, (i, j, name) in enumerate(((0, 1, "XY"), (0, 2, "XZ"))):
        a = fig.add_subplot(1, 3, k + 2)
        a.scatter(pts[:, i], pts[:, j], c=pts[:, 2], cmap='viridis', s=1, alpha=0.15)
        a.scatter(pick[i], pick[j], color='magenta', marker='*', s=200, edgecolor='k', label="Pick")
        a.scatter(place[i], place[j], color='cyan', marker='P', s=150, edgecolor='k', label="Place")
        if obs_c is not None:
            a.add_patch(plt.Circle((obs_c[i], obs_c[j]), obs_r, color='black', alpha=0.5, label="Obstacle"))
        a.set_title(f"{name} projection"); a.set_xlabel(f"{name[0]} (m)"); a.set_ylabel(f"{name[1]} (m)")
        a.axis('equal'); a.grid(True, ls='--', alpha=0.4); a.legend(fontsize=8)
    fig.suptitle(f"Workspace point cloud ({n_samples} random configurations)", fontweight='bold')
    fig.colorbar(sc, ax=fig.axes, shrink=0.7, pad=0.02, label="Height z (m)")
    return fig


# ---------------------------------------------------------------- 4. Obstacle clearance
def plot_obstacle_distance(plan, sim, obs_c, obs_r):
    fig, ax = plt.subplots(figsize=(10, 5))
    if obs_c is None:
        ax.text(0.5, 0.5, "No obstacle in this task", ha='center', va='center', transform=ax.transAxes)
    else:
        dist = []
        for q in sim['q']:
            pts = joint_positions(q)
            dist.append(min(segment_point_distance(pts[i], pts[i + 1], obs_c) for i in range(len(pts) - 1)))
        ax.plot(plan['t'], dist, color='#1f77b4', lw=2, label="Smallest link-to-obstacle-centre distance")
        ax.axhline(obs_r + SAFETY_MARGIN, color='r', ls='--', label=f"R + {SAFETY_MARGIN} m = {obs_r + SAFETY_MARGIN:.3f} m")
        ax.set_ylim(bottom=0)
        ax.legend()
    ax.set_title("Robot-obstacle clearance during the executed motion", fontweight='bold')
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Distance (m)"); ax.grid(True, ls='--', alpha=0.5)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 5. Trajectory
def _phase_lines(ax, plan):
    for p in plan['phases']:
        ax.axvline(p['t_start'], color='gray', lw=0.5, alpha=0.5)


def plot_trajectory(plan):
    t = plan['t']
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True, layout='constrained')
    data = ((plan['q_d'], "Joint position (rad)"), (plan['qd_d'], "Joint velocity (rad/s)"),
            (plan['qdd_d'], "Joint acceleration (rad/s²)"))
    for ax, (y, label) in zip(axs, data):
        for j in range(N_JOINTS):
            ax.plot(t, y[:, j], color=COLORS[j], lw=1.6, label=f"J{j + 1}")
        ax.set_ylabel(label); ax.grid(True, ls='--', alpha=0.4); _phase_lines(ax, plan)
    for s_ in (-1, 1):
        axs[1].axhline(s_ * VEL_LIMIT, color='r', ls='--', lw=1, label="limit" if s_ == 1 else None)
        axs[2].axhline(s_ * ACC_LIMIT, color='r', ls='--', lw=1, label="limit" if s_ == 1 else None)
    for ax in axs:
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9)
    axs[0].set_title("Piecewise quintic trajectory (grey lines: segment boundaries)", fontweight='bold')
    axs[2].set_xlabel("Time (s)")
    return fig


# ---------------------------------------------------------------- 6. Tracking
def plot_tracking(plan, sim, t_zoom=0.6):
    t = plan['t']
    err = plan['q_d'] - sim['q']
    fig, axs = plt.subplots(3, 1, figsize=(12, 11), sharex=True, layout='constrained')
    for j in range(N_JOINTS):
        axs[0].plot(t, plan['q_d'][:, j], '--', color=COLORS[j], lw=3, alpha=0.45)
        axs[0].plot(t, sim['q'][:, j], color=COLORS[j], lw=1.2, label=f"J{j + 1}")
        axs[1].plot(t, err[:, j], color=COLORS[j], lw=1.6, label=f"J{j + 1}")
        axs[2].plot(t, err[:, j], color=COLORS[j], lw=1.6, label=f"J{j + 1}")
    axs[0].set_title("Desired (wide dashed) vs actual (solid) joint positions", fontweight='bold')
    axs[0].set_ylabel("Position (rad)")
    axs[1].set_title("Tracking error  q_d - q  (starts 0.03 rad off the path)", fontweight='bold')
    axs[1].set_ylabel("Error (rad)")
    k = t >= t_zoom
    lim = 1.15 * np.abs(err[k]).max()
    axs[2].set_ylim(-lim, lim)
    axs[2].set_title(f"Same error, zoomed after the initial transient (t ≥ {t_zoom} s)", fontweight='bold')
    axs[2].set_ylabel("Error (rad)"); axs[2].set_xlabel("Time (s)")
    for ax in axs:
        ax.grid(True, ls='--', alpha=0.4); ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=9)
    return fig


# ---------------------------------------------------------------- 7. Torques
def plot_torques(plan, sim):
    t, limits = plan['t'], IRB120_PARAMS['torque_limits']
    fig, axs = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
    for j, ax in enumerate(axs.flat):
        ax.plot(t, sim['tau'][:, j], color=COLORS[j], lw=1.6)
        for s in (-1, 1):
            ax.axhline(s * limits[j], color='r', ls='--', lw=1)
        ax.set_title(f"Joint {j + 1}  (limit ±{limits[j]:g} Nm)", fontsize=10)
        ax.set_ylim(-1.15 * limits[j], 1.15 * limits[j]); ax.grid(True, ls='--', alpha=0.4)
        for p in plan['phases']:
            if p['payload']:
                ax.axvspan(p['t_start'], p['t_end'], color='orange', alpha=0.1)
        if j % 2 == 0:
            ax.set_ylabel("Torque (Nm)")
    axs[2, 0].set_xlabel("Time (s)"); axs[2, 1].set_xlabel("Time (s)")
    fig.suptitle(f"Joint torques with actuator limits (dashed); orange = payload "
                 f"{sim['load_mass']:g} kg carried", fontweight='bold')
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pick', type=float, nargs=3, default=DEFAULT_PICK)
    ap.add_argument('--place', type=float, nargs=3, default=DEFAULT_PLACE)
    ap.add_argument('--mass', type=float, default=1.0)
    a = ap.parse_args()
    pick, place = np.array(a.pick, float), np.array(a.place, float)

    obs_c, obs_r = auto_obstacle(pick, place)
    plan = plan_pick_and_place(pick, place, obs_c, obs_r)
    if any(is_configuration_colliding(q, obs_c, obs_r) for q in plan['q_targets'].values()):
        obs_c = obs_r = None                         # obstacle touches a task pose: drop it
        plan = plan_pick_and_place(pick, place)
    sim = simulate_pick_and_place(plan, a.mass)

    figures = [("1_ik_convergence", plot_ik_convergence(pick, place)),
               ("2_jacobian_check", plot_jacobian_check()),
               ("3_workspace", plot_workspace(pick, place, obs_c, obs_r)),
               ("4_obstacle_distance", plot_obstacle_distance(plan, sim, obs_c, obs_r)),
               ("5_trajectory", plot_trajectory(plan)),
               ("6_tracking", plot_tracking(plan, sim)),
               ("7_joint_torques", plot_torques(plan, sim))]

    os.makedirs(OUT_DIR, exist_ok=True)
    with PdfPages(os.path.join(OUT_DIR, "all_plots.pdf")) as pdf:
        for name, fig in figures:
            fig.savefig(os.path.join(OUT_DIR, name + ".png"), dpi=150)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Saved {len(figures)} plots and all_plots.pdf in {OUT_DIR}")


if __name__ == "__main__":
    main()
