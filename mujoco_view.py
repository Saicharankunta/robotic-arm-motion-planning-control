"""
mujoco_view.py - MuJoCo visualisation of the pick-and-place (display only)

The MJCF skeleton is generated from the DH table of config.py: joint i rotates
about z of DH frame i-1 and the fixed DH part F_i = Rz(offset) Tz(d) Tx(a) Rx(alpha)
is the pose of the next body. Links are thin capsules ("bones") between frame
origins. The joint motion shown is the one computed by our own dynamics/control
code; MuJoCo only renders it (no MuJoCo physics is used).
"""

import os
import time

import numpy as np
import mujoco
import mujoco.viewer

from config import IRB120_PARAMS, N_JOINTS
from forward_kinematics import dh_transform

HERE = os.path.dirname(os.path.abspath(__file__))
BONE_COLORS = ["0.95 0.55 0.1 1", "0.55 0.6 0.65 1"]


def _fixed_part(i):
    d = IRB120_PARAMS['dh_params'][i]
    return dh_transform(d['a'], d['alpha'], d['d'], d['theta_offset'])


def _vec(v):
    return " ".join(f"{x:.6f}" for x in v)


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).flatten())
    return q


def build_mjcf(pick=None, place=None, obs_center=None, obs_radius=None, payload_half=0.0175,
               actuators=False):
    """MJCF text of the robot skeleton. With pick/place it also contains the task scene
    (markers, obstacle, payload); actuators=True adds one position slider per joint."""
    lim = IRB120_PARAMS['joint_limits']
    dh = IRB120_PARAMS['dh_params']

    # nested bodies: body i holds joint i and the bones up to the origin of frame i+1
    body = ""
    for i in reversed(range(N_JOINTS)):
        F = _fixed_part(i)
        mid = dh_transform(0, 0, 0, dh[i]['theta_offset'])[:3, :3] @ [0, 0, dh[i]['d']]
        color = BONE_COLORS[i % 2]
        if i == 0:
            pose = ""
        else:
            Fp = _fixed_part(i - 1)
            pose = f'pos="{_vec(Fp[:3, 3])}" quat="{_vec(_quat(Fp[:3, :3]))}"'
        bones = '<geom type="sphere" size="0.02" rgba="0.15 0.15 0.15 1" contype="0" conaffinity="0"/>'
        for p0, p1 in ((np.zeros(3), mid), (mid, F[:3, 3])):
            if np.linalg.norm(p1 - p0) > 1e-6:                      # MuJoCo rejects zero-length capsules
                bones += f'<geom type="capsule" fromto="{_vec(p0)} {_vec(p1)}" size="0.012" rgba="{color}" contype="0" conaffinity="0"/>'
        tool = f'<site name="tool0" pos="{_vec(F[:3, 3])}" quat="{_vec(_quat(F[:3, :3]))}" size="0.01" rgba="0 1 0 1"/>' if i == N_JOINTS - 1 else ""
        body = (f'<body name="link{i + 1}" {pose}>'
                f'<joint name="joint{i + 1}" type="hinge" axis="0 0 1" limited="true" '
                f'range="{lim[i]["min"]} {lim[i]["max"]}" damping="1" armature="0.05"/>{bones}{tool}{body}</body>')

    obstacle = ""
    if obs_center is not None:
        obstacle = (f'<geom name="obstacle" type="sphere" pos="{_vec(obs_center)}" size="{obs_radius}" '
                    f'rgba="1 0 0 0.5" contype="0" conaffinity="0"/>')

    scene = ""
    if pick is not None and place is not None:
        scene = f"""
    <geom name="pick_mark" type="cylinder" pos="{_vec(np.asarray(pick) - [0, 0, 0.0185])}" size="0.035 0.0005" rgba="1 0 1 0.8" contype="0" conaffinity="0"/>
    <geom name="place_mark" type="cylinder" pos="{_vec(np.asarray(place) - [0, 0, 0.0185])}" size="0.035 0.0005" rgba="0 0.8 1 0.8" contype="0" conaffinity="0"/>
    {obstacle}
    <body name="payload" mocap="true" pos="{_vec(np.asarray(pick) - [0, 0, 0.018])}">
      <geom type="box" size="{payload_half} {payload_half} {payload_half}" rgba="0.95 0.6 0.1 1" contype="0" conaffinity="0"/>
    </body>"""

    motors = ""
    if actuators:
        motors = "<actuator>" + "".join(
            f'<position name="joint{i + 1}" joint="joint{i + 1}" kp="300" kv="15" ctrllimited="true" '
            f'ctrlrange="{lim[i]["min"]} {lim[i]["max"]}"/>' for i in range(N_JOINTS)) + "</actuator>"

    return f"""
<mujoco model="irb120_skeleton">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual><global offwidth="1280" offheight="960"/><headlight ambient="0.45 0.45 0.45"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.75 0.85 0.95" rgb2="0.2 0.25 0.3" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.82" rgb2="0.7 0.7 0.7" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="6 6" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0.5 0.5 2" dir="-0.3 -0.3 -1"/>
    <geom name="floor" type="plane" size="1 1 0.05" material="grid" contype="0" conaffinity="0"/>
    <geom type="cylinder" pos="0 0 0.02" size="0.08 0.02" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0"/>
    {scene}
    {body}
  </worldbody>
  {motors}
</mujoco>"""


def save_xml(path, **kwargs):
    """Writes the robot (and optional task scene) to an MJCF .xml file and returns the path."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_mjcf(**kwargs))
    return path


def show_in_mujoco_viewer(q_traj, dt, obs_center, obs_radius, pick, place, attached, step=3,
                          on_start=None, on_frame=None, on_finish=None, on_idle=None, restart_requested=None):
    """Plays the joint trajectory in the MuJoCo viewer and keeps the window open afterwards.
    Press Enter in the viewer (or make restart_requested() return True) to play it again;
    close the window to finish.
    on_start() before each run, on_frame(k) after every frame, on_finish() when a run ends,
    on_idle() while waiting."""
    xml = save_xml(os.path.join(HERE, "irb120_pick_place.xml"), pick=pick, place=place,
                   obs_center=obs_center, obs_radius=obs_radius)
    model = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(model)
    tool = model.site("tool0").id
    pick, place = np.asarray(pick, float), np.asarray(place, float)
    key_restart = [False]

    def on_key(keycode):
        if keycode == 257:                          # Enter
            key_restart[0] = True

    def wants_restart():
        flag = key_restart[0]
        key_restart[0] = False
        try:
            return (restart_requested is not None and restart_requested()) or flag
        except Exception:                           # e.g. the graph window was closed
            return flag

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.cam.lookat[:] = [0.2, 0.15, 0.3]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.7, 135, -22

        while viewer.is_running():
            if on_start is not None:
                on_start()
            released, restarted = False, False
            for k in range(0, len(q_traj), step):
                if not viewer.is_running():
                    return
                data.qpos[:N_JOINTS] = q_traj[k]
                mujoco.mj_forward(model, data)
                if attached[k]:
                    data.mocap_pos[0] = data.site_xpos[tool] - [0, 0, 0.02]       # carried by the gripper
                    released = True
                else:
                    data.mocap_pos[0] = (place if released else pick) - [0, 0, 0.018]
                mujoco.mj_forward(model, data)
                viewer.sync()
                if on_frame is not None:
                    on_frame(k)
                time.sleep(dt * step)
                if wants_restart():
                    restarted = True
                    break
            if restarted:
                continue
            if on_finish is not None:
                on_finish()

            # motion finished: window and graph stay open until replay is requested or closed
            while viewer.is_running() and not wants_restart():
                viewer.sync()
                try:
                    if on_idle is not None:
                        on_idle()
                except Exception:
                    on_idle = None
                time.sleep(0.05)
