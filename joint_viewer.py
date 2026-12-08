import os
import time

import mujoco
import mujoco.viewer

from config import N_JOINTS
from mujoco_view import save_xml

XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "irb120.xml")


def main():
    model = mujoco.MjModel.from_xml_path(save_xml(XML_PATH, actuators=True))
    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.2, 0.0, 0.3]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.7, 135, -22
        while viewer.is_running():
            data.qpos[:N_JOINTS] = data.ctrl[:N_JOINTS]       # slider value = joint angle
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(0.01)


if __name__ == "__main__":
    main()
