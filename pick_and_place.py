"""
pick_and_place.py - Module 9b: Pick-and-Place Task

Sequence (tool pointing down):
  home -> pre-pick -> pick -> [grasp] -> lift -> transfer (RRT around obstacle)
       -> pre-place -> place -> [release] -> retreat -> home

IK gives the joint targets, RRT plans collision-free transfers, quintic
polynomials time-parameterise them (robot stops to grasp / release), and the
computed-torque controller drives the dynamic model. The payload mass is added
to the dynamics between grasp and release.
"""

import numpy as np

from config import Q_HOME, R_TOOL_DOWN
from inverse_kinematics import solve_ik_robust
from path_planning import plan_collision_free_path
from trajectory_planning import generate_quintic_trajectory, generate_piecewise_quintic
from control import critically_damped_gains, simulate_closed_loop

V_CRUISE = np.array([0.8, 0.8, 0.8, 1.6, 1.6, 2.4])      # desired peak joint speeds (rad/s)


def segment_duration(q_a, q_b, t_min=1.0):
    """Quintic peak speed is 1.875 dq / T."""
    return max(t_min, float(np.max(1.875 * np.abs(np.asarray(q_b) - np.asarray(q_a)) / V_CRUISE)))


def plan_pick_and_place(pick, place, obs_center=None, obs_radius=None,
                        lift=0.08, dwell=0.5, freq=100):
    pick, place = np.asarray(pick, float), np.asarray(place, float)
    up = np.array([0.0, 0.0, lift])

    # 1. Inverse kinematics of the four task poses
    q, seed = {}, Q_HOME
    for name, pos in (('pre_pick', pick + up), ('pick', pick), ('pre_place', place + up), ('place', place)):
        s = q['pre_pick'] if name == 'pick' else q['pre_place'] if name == 'place' else seed
        sol, _, ok, _ = solve_ik_robust(pos, R_TOOL_DOWN, q_seed=s)
        if not ok:
            raise ValueError(f"'{name}' position {pos} cannot be reached with a downward-pointing tool")
        q[name] = seed = sol

    # 2. Collision-free paths (RRT) for the long moves
    def path(a, b):
        return [a, b] if obs_center is None else plan_collision_free_path(a, b, obs_center, obs_radius)

    segments = [   # (phase name, joint waypoints, payload attached?)
        ("Move to pre-pick", path(Q_HOME, q['pre_pick']), False),
        ("Approach pick", [q['pre_pick'], q['pick']], False),
        ("Grasp", [q['pick'], q['pick']], True),
        ("Lift", [q['pick'], q['pre_pick']], True),
        ("Transfer", path(q['pre_pick'], q['pre_place']), True),
        ("Lower to place", [q['pre_place'], q['place']], True),
        ("Release", [q['place'], q['place']], False),
        ("Retreat", [q['place'], q['pre_place']], False),
        ("Return home", path(q['pre_place'], Q_HOME), False),
    ]

    # 3. Trajectory generation
    T, Q, QD, QDD = [np.zeros(1)], [Q_HOME[None]], [np.zeros((1, 6))], [np.zeros((1, 6))]
    phases, t0 = [], 0.0
    for name, wps, attached in segments:
        if len(wps) == 2 and np.allclose(wps[0], wps[1]):                # stand still
            t = np.linspace(0, dwell, int(dwell * freq) + 1)
            qs = np.tile(wps[0], (len(t), 1)); qd = qdd = np.zeros_like(qs)
        elif len(wps) == 2:
            t, qs, qd, qdd = generate_quintic_trajectory(wps[0], wps[1], segment_duration(wps[0], wps[1]), freq)
        else:
            durs = [segment_duration(wps[i], wps[i + 1], 0.6) for i in range(len(wps) - 1)]
            t, qs, qd, qdd = generate_piecewise_quintic(wps, durs, freq)
        T.append(t[1:] + t0); Q.append(qs[1:]); QD.append(qd[1:]); QDD.append(qdd[1:])
        phases.append({'name': name, 't_start': t0, 't_end': t0 + t[-1], 'payload': attached})
        t0 += t[-1]

    return {'t': np.concatenate(T), 'q_d': np.vstack(Q), 'qd_d': np.vstack(QD), 'qdd_d': np.vstack(QDD),
            'phases': phases, 'q_targets': q, 'pick': pick, 'place': place,
            'obs_center': obs_center, 'obs_radius': obs_radius}


def simulate_pick_and_place(plan, load_mass, wn=15.0, zeta=1.0, q0_offset=0.03, controller='pd'):
    """Closed-loop simulation. Starts q0_offset rad away from the reference so the
    feedback action is visible. Returns q, qdot, tau (N, 6) and the payload flag."""
    attached = np.zeros(len(plan['t']), dtype=bool)
    for p in plan['phases']:
        if p['payload']:
            attached |= (plan['t'] > p['t_start']) & (plan['t'] <= p['t_end'])
    load = np.where(attached, load_mass, 0.0)
    kp, kd = critically_damped_gains(wn, zeta)
    q, qd, tau = simulate_closed_loop(plan['t'], plan['q_d'], plan['qd_d'], plan['qdd_d'], load,
                                      plan['q_d'][0] + q0_offset, kp, kd, controller)
    return {'q': q, 'qdot': qd, 'tau': tau, 'attached': attached, 'load_mass': load_mass}
