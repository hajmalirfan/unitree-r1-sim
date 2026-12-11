import time
import mujoco
import mujoco.viewer
from threading import Thread
import threading

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py_bridge import UnitreeSdk2Bridge, ElasticBand

import config


locker = threading.Lock()
sim_reset_flag = threading.Event()

mj_model = mujoco.MjModel.from_xml_path(config.ROBOT_SCENE)
mj_data = mujoco.MjData(mj_model)

elastic_band = None
band_attached_link = 0
if config.ENABLE_ELASTIC_BAND:
    elastic_band = ElasticBand()
    band_attached_link = None
    for body_name in ("torso_link", "pelvis", "base_link", "trunk", "base"):
        try:
            band_attached_link = mj_model.body(body_name).id
            break
        except Exception:
            continue
    if band_attached_link is None:
        band_attached_link = 0


def key_callback(key):
    glfw = mujoco.glfw.glfw
    if key in (glfw.KEY_BACKSPACE, glfw.KEY_R):
        sim_reset_flag.set()
    if elastic_band is not None:
        elastic_band.MujuocoKeyCallback(key)


viewer = mujoco.viewer.launch_passive(
    mj_model, mj_data, key_callback=key_callback
)

mj_model.opt.timestep = config.SIMULATE_DT
num_motor_ = mj_model.nu
dim_motor_sensor_ = 3 * num_motor_

time.sleep(0.2)


def SimulationThread():
    global mj_data, mj_model

    ChannelFactoryInitialize(config.DOMAIN_ID, config.INTERFACE)
    unitree = UnitreeSdk2Bridge(mj_model, mj_data)

    if config.USE_JOYSTICK:
        unitree.SetupJoystick(device_id=0, js_type=config.JOYSTICK_TYPE)
    if config.PRINT_SCENE_INFORMATION:
        unitree.PrintSceneInformation()

    while viewer.is_running():
        step_start = time.perf_counter()

        with viewer.lock():
            if sim_reset_flag.is_set() or unitree.reset_requested:
                sim_reset_flag.clear()
                unitree.reset_requested = False
                unitree.has_active_cmd = False
                mujoco.mj_resetData(mj_model, mj_data)
                mujoco.mj_forward(mj_model, mj_data)

            if config.ENABLE_ELASTIC_BAND and elastic_band is not None:
                if elastic_band.enable:
                    mj_data.xfrc_applied[band_attached_link, :3] = elastic_band.Advance(
                        mj_data.qpos[:3], mj_data.qvel[:3]
                    )

            unitree.ApplyIdleStandHold()
            mujoco.mj_step(mj_model, mj_data)

        time_until_next_step = mj_model.opt.timestep - (
            time.perf_counter() - step_start
        )
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)


if __name__ == "__main__":
    sim_thread = Thread(target=SimulationThread, daemon=True)
    sim_thread.start()

    # Keep MuJoCo viewer.sync() on the main thread for reliable Windows OpenGL rendering
    while viewer.is_running():
        with viewer.lock():
            viewer.sync()
        time.sleep(config.VIEWER_DT)
