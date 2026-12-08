# Robotic Arm Motion Planning & Control

A pick-and-place pipeline for the **ABB IRB 120** (6-DOF industrial arm), built from scratch in **Python/NumPy** and simulated in **MuJoCo**: forward and inverse kinematics, Newton–Euler dynamics, quintic trajectories, RRT path planning around an obstacle, and computed-torque PD control.

![MuJoCo simulation of the IRB 120 pick-and-place](screenshot.png)

## Highlights

- **Kinematics:** Denavit–Hartenberg forward kinematics and geometric Jacobian (validated against finite differences to ~1e-8).
- **Inverse kinematics:** Jacobian pseudoinverse and damped least squares, with joint-limit clamping and random restarts.
- **Path planning:** joint-space RRT with shortcut smoothing and link–sphere collision checks.
- **Trajectories:** quintic, trapezoidal, piecewise-quintic and Cartesian (SLERP) trajectories.
- **Dynamics & control:** recursive Newton–Euler dynamics, computed-torque PD control (critically damped, ωn = 15 rad/s) with actuator torque limits.

## Results (pick (0.35, 0, 0.1) → place (0, 0.35, 0.2), 0.5 kg payload)

| Metric | P only | Computed-torque PD |
|---|---|---|
| Placement error | 28.7 mm | **0.22 mm** |
| RMS end-effector error | 22.3 mm | **2.2 mm** |
| Settling time | 14.8 s | **0.14 s** |
| Torque saturation | 15.8 % of samples | **0 %** |

Reproduce with `python compare_controllers.py --mass 0.5`.

| IK convergence | Workspace | Joint tracking |
|---|---|---|
| ![](plots/1_ik_convergence.png) | ![](plots/3_workspace.png) | ![](plots/6_tracking.png) |

All report plots are in [`plots/`](plots/) (regenerate with `python generate_plots.py`).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py                                                   # asks for pick, place and payload mass
python main.py --pick 0.35 0 0.1 --place 0 0.35 0.2 --mass 1.0
python main.py --no-obstacle                                     # or --obstacle X Y Z R
python compare_controllers.py --mass 0.5                         # P vs PD comparison table
python joint_viewer.py                                           # move the joints with sliders
```

> **macOS:** MuJoCo's interactive viewer must be started with `mjpython` instead of `python` (e.g. `mjpython main.py`). `mjpython` is installed with the `mujoco` package.

In the torque dashboard, **Space** pauses/resumes; click **Replay** (or press **Enter** in the MuJoCo window) to run again.

## Project structure

| File | Content |
|---|---|
| `config.py` | DH table, joint and torque limits, link masses, COMs |
| `forward_kinematics.py` | DH transform, forward kinematics, geometric Jacobian |
| `velocity_kinematics.py` | J·q̇, DLS inverse velocity, manipulability |
| `inverse_kinematics.py` | 6-D pose error, pseudoinverse / DLS IK |
| `workspace_analysis.py` | Monte-Carlo workspace, reach and volume |
| `dynamics.py` | Newton–Euler inverse dynamics, M(q), C·q̇ + G, forward dynamics |
| `trajectory_planning.py` | Quintic, trapezoidal, piecewise quintic, Cartesian + SLERP |
| `path_planning.py` | Joint-space RRT + shortcut smoothing |
| `collision_detection.py` | Link–sphere collision checks |
| `control.py` | Computed-torque PD control and a P-only variant |
| `pick_and_place.py` | Full pick-and-place plan and closed-loop simulation |
| `compare_controllers.py` | P vs PD metrics table and plot |
| `generate_plots.py` | Saves the report plots to `plots/` |
| `mujoco_view.py`, `dashboard.py`, `demo.py`, `main.py` | MuJoCo model + viewer, live torque graph, entry point |
| `joint_viewer.py`, `irb120.xml`, `open_irb120_xml.bat` | Interactive joint sliders / standalone MuJoCo model |
| `notebook_export.py` | Original Colab notebook exported as a script |

## Modelling notes

- Links are modelled as point masses at their centres of mass; a small rotor inertia (0.001 kg·m² per joint) is added to M(q) so joint 6 has non-zero inertia.
- In `dynamics.py` the joint axis in frame *i* is `R_iᵀ z0`, and each joint torque is the link moment projected on that axis.
- Assumptions: rigid links, frictionless joints, ideal actuators with torque saturation.

## Tech stack

Python · NumPy · Matplotlib · MuJoCo

---
Course project, AI4000 Robotics, IIT Hyderabad (team project).
