import logging
import select
import shutil
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import hydra
import mujoco
import mujoco.viewer
import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from omegaconf import DictConfig
from PIL import Image

# Configuration
XML_PATH = Path(__file__).parent / "envs/assets/robotis_ffw/scene.xml"
IMAGE_SIZE = 224
NUM_EPISODES_TO_COLLECT = 10
SIM_HZ = 30  # Simulation and recording freq

# Global Teleop State ---
ACTION = np.zeros(8, dtype=np.float32)
LIFT_ACTION = 0.0
SHOULD_RESET = False
SHOULD_SAVE = False
RUNNING = True
GRIPPER_STATE = -1.0
IS_GRASPING = False


class TerminalKeyHandler:
    """Handle keyboard input from terminal instead of MuJoCo window"""

    def __init__(self):
        self.old_settings = None
        self.running = True
        self.data = None  # Store reference to MuJoCo data

    def set_mujoco_data(self, data):
        """Set reference to MuJoCo data for debugging"""
        self.data = data

    def __enter__(self):
        self.old_settings = termios.tcgetattr(sys.stdin)
        tty.setraw(sys.stdin.fileno())
        return self

    def __exit__(self, type, value, traceback):
        if self.old_settings:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)

    def get_key(self):
        """Get a single keypress from terminal"""
        if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
            return sys.stdin.read(1)
        return None

    def start_key_thread(self):
        """Start a thread to handle key input"""
        thread = threading.Thread(target=self._key_loop, daemon=True)
        thread.start()
        return thread

    def _key_loop(self):
        """Main key handling loop running in separate thread"""
        global ACTION, LIFT_ACTION, SHOULD_RESET, SHOULD_SAVE, RUNNING
        global GRIPPER_STATE, IS_GRASPING

        key_mappings = {
            # Left arm control
            "a": (0, -0.3, "Shoulder left"),  # arm_l_joint1 (Y-axis rotation)
            "d": (0, 0.3, "Shoulder right"),  # arm_l_joint1
            "w": (
                1,
                0.3,
                "Shoulder up/away from torso",
            ),  # arm_l_joint2 (X-axis, 0-3.14 range)
            "s": (1, -0.3, "Shoulder down/toward torso"),  # arm_l_joint2
            "r": (2, 0.4, "Elbow twist CCW"),  # arm_l_joint3 (Z-axis rotation)
            "f": (2, -0.4, "Elbow twist CW"),  # arm_l_joint3
            "q": (3, 0.3, "Elbow forward"),  # arm_l_joint4 (Y-axis, -2.94 to 1.08)
            "e": (3, -0.3, "Elbow back"),  # arm_l_joint4
            "t": (4, 0.3, "Wrist twist CCW"),  # arm_l_joint5 (Z-axis rotation)
            "y": (4, -0.3, "Wrist twist CW"),  # arm_l_joint5
            "u": (5, 0.3, "Wrist forward"),  # arm_l_joint6 (Y-axis, -1.57 to 1.57)
            "i": (5, -0.3, "Wrist back"),  # arm_l_joint6
            "o": (
                6,
                0.3,
                "Gripper away from body",
            ),  # arm_l_joint7 (X-axis, -1.82 to 1.58)
            "p": (6, -0.3, "Gripper toward body"),  # arm_l_joint7
        }

        print("\n=== TERMINAL CONTROL ACTIVE ===")
        print("Use terminal window for control (not MuJoCo window)")
        print("Press keys in this terminal to control the robot")
        print("================================\n")

        while RUNNING:
            try:
                key = self.get_key()
                if key:
                    key = key.lower()

                    if key == "k":
                        LIFT_ACTION = 0.05
                        print(f"\n⬆️ Lift UP - LIFT_ACTION set to {LIFT_ACTION}")

                    elif key == "j":
                        LIFT_ACTION = -0.05
                        print(f"\n⬇️ Lift DOWN - LIFT_ACTION set to {LIFT_ACTION}")

                    elif key == "g":
                        IS_GRASPING = True
                        GRIPPER_STATE = 1.0
                        print("\nStarting contact-aware grasp...")

                    elif key == "h":
                        IS_GRASPING = False
                        GRIPPER_STATE = -1.0
                        print("\n✋ Opening gripper")

                    elif key == "z":
                        SHOULD_RESET = True
                        ACTION.fill(0.0)
                        print("\n🔄 RESET episode")

                    elif key == "x":
                        SHOULD_SAVE = True
                        ACTION.fill(0.0)
                        print("\n💾 SAVE episode")

                    elif key == "\x03":  # Ctrl+C
                        RUNNING = False
                        print("\n🛑 Stopping...")
                        break

                    elif key in key_mappings:
                        actuator_idx, value, description = key_mappings[key]
                        ACTION[actuator_idx] = value

                        current_ctrl = (
                            self.data.ctrl[actuator_idx]
                            if self.data is not None
                            else "N/A"
                        )
                        print(f"\n🎮 {description}")
                        print(f"   ACTION[{actuator_idx}] = {value:.2f}")
                        print(
                            f"   Current ctrl[{actuator_idx}] = {current_ctrl:.3f}"
                            if self.data
                            else ""
                        )

                        # Auto-reset joint actions after short time to prevent runaway
                        def reset_action():
                            time.sleep(0.15)  # ← Changed from 0.05 to 0.25 (250ms)
                            if actuator_idx < 7:
                                ACTION[actuator_idx] = 0.0

                        threading.Timer(0.25, reset_action).start()

                    elif key == " ":
                        ACTION[:7] = 0.0
                        print("⏹️  STOP all movement")

                    elif key in ["1", "2", "3", "4", "5"]:
                        # Quick preset actions for testing
                        preset = int(key)
                        if preset == 1:
                            # Home position (slightly bent arm)
                            ACTION[1] = 0.2  # Shoulder up
                            ACTION[3] = -0.2  # Elbow back
                            print("🔧 Preset 1: Home Position")
                        elif preset == 2:
                            # Reach forward
                            ACTION[1] = 0.3  # Shoulder up/away
                            ACTION[3] = 0.3  # Elbow forward
                            print("🔧 Preset 2: Reach Forward")
                        elif preset == 3:
                            # Tuck arm
                            ACTION[1] = -0.3  # Shoulder down/toward
                            ACTION[3] = -0.3  # Elbow back
                            print("🔧 Preset 3: Tuck Arm")

                time.sleep(0.01)

            except Exception as e:
                print(f"Key handling error: {e}")
                time.sleep(0.1)


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    """
    Data collection with terminal-based control
    """
    global SHOULD_RESET, SHOULD_SAVE, RUNNING, LIFT_ACTION
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

    dataset_repo_id = cfg.experiment_name
    dataset_root = Path(f"datasets/{dataset_repo_id}")

    if dataset_root.exists():
        logging.warning(
            f"Dataset path {dataset_root} already exists. Deleting and starting fresh."
        )
        shutil.rmtree(dataset_root)

    # Load Model and Data
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)

    # DEBUG
    print("\n" + "=" * 60)
    print("=== ROBOT STRUCTURE DEBUG INFO ===")
    print("=" * 60)
    print(f"Total joints: {model.njnt}")
    print(f"Total actuators: {model.nu}")
    print(f"qpos shape: {data.qpos.shape} (joint positions)")
    print(f"ctrl shape: {data.ctrl.shape} (actuator controls)")
    print(f"qvel shape: {data.qvel.shape} (joint velocities)")

    print("\nJOINT INFORMATION:")
    for i in range(model.njnt):
        try:
            joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
            joint_type = model.jnt_type[i]
            joint_range = model.jnt_range[i] if i < len(model.jnt_range) else "N/A"
            print(
                f"  Joint {i:2d}: '{joint_name}' (type: {joint_type}) "
                f"range: {joint_range}"
            )
        except Exception as e:
            print(f"  Joint {i:2d}: Error getting info: {e}")

    print("\nACTUATOR INFORMATION:")
    for i in range(model.nu):
        try:
            actuator_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            ctrl_range = (
                model.actuator_ctrlrange[i]
                if i < len(model.actuator_ctrlrange)
                else "N/A"
            )
            print(f"  Actuator {i:2d}: '{actuator_name}' range: {ctrl_range}")
        except Exception as e:
            print(f"  Actuator {i:2d}: Error getting info: {e}")

    print("=" * 60)
    print("STRATEGY: Find which actuators control arm joints!")
    print("Try different keys and watch which joints move")
    print("=" * 60 + "\n")

    input("Press ENTER after reading the debug info above...")

    # Setup Dataset
    features = {
        "observation.rgb": {"dtype": "image", "shape": (3, IMAGE_SIZE, IMAGE_SIZE)},
        "observation.state": {
            "dtype": "float32",
            "shape": (15,),
        },  # qpos(7) + qvel(7) + grip_mean(1)
        "action": {"dtype": "float32", "shape": (8,)},
    }
    dataset = LeRobotDataset.create(
        repo_id=dataset_repo_id, root=dataset_root, fps=SIM_HZ, features=features
    )
    episodes_saved = 0

    # Get actuator indices for the ROBOTIS FFW-BG2 robot
    # These indices are specific to the robot's MJCF model structure:
    #
    # ROBOTIS FFW-BG2 Actuator Layout (from scene.xml):
    # ┌─────────────────────────────────────────────────────────────┐
    # │ Index │ Name              │ Description                    │
    # ├───────┼───────────────────┼────────────────────────────────┤
    # │   0   │ lift_actuator     │ Torso vertical lift            │
    # │  1-7  │ arm_r_joint[1-7]  │ Right arm joints (unused here) │
    # │  8-13 │ head_joint[1-2],  │ Head + right gripper (unused)  │
    # │       │ rh_r_*            │                                │
    # │ 14-20 │ arm_l_joint[1-7]  │ Left arm joints (7 DOF)        │
    # │ 21-24 │ rh_l_*            │ Left gripper (4 finger joints) │
    # └─────────────────────────────────────────────────────────────┘
    #
    # Left arm joints (indices 14-20):
    #   14: arm_l_joint1 - Shoulder yaw (Y-axis rotation)
    #   15: arm_l_joint2 - Shoulder pitch (X-axis, 0 to 3.14 rad)
    #   16: arm_l_joint3 - Upper arm roll (Z-axis rotation)
    #   17: arm_l_joint4 - Elbow pitch (Y-axis, -2.94 to 1.08 rad)
    #   18: arm_l_joint5 - Forearm roll (Z-axis rotation)
    #   19: arm_l_joint6 - Wrist pitch (Y-axis, -1.57 to 1.57 rad)
    #   20: arm_l_joint7 - Wrist roll (X-axis, -1.82 to 1.58 rad)
    #
    # Left gripper (indices 21-24):
    #   21-24: rh_l_{r1,r2,l1,l2} - 4 finger joints (symmetric grasp)
    #   Control range: 0.0 (open) to 1.1 (closed)
    lift_actuator_id = 0
    left_arm_actuator_indices = np.arange(14, 21)
    left_gripper_actuator_indices = np.arange(21, 25)

    # Get lift joint limits from the model
    lift_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_joint")
    lift_range = model.jnt_range[lift_joint_id]

    print(f"🔧 lift_actuator_id = {lift_actuator_id}")
    print(f"🔧 lift_joint_id = {lift_joint_id}")
    print(f"🔧 lift_range = {lift_range}")

    print_instructions()

    renderer = mujoco.Renderer(model, IMAGE_SIZE, IMAGE_SIZE)

    with TerminalKeyHandler() as key_handler:
        # Give the key handler access to MuJoCo data for debugging
        key_handler.set_mujoco_data(data)
        key_handler.start_key_thread()

        # Get geom IDs for contact detection
        try:
            left_finger_geom_ids = [14, 15, 16, 17]
            object_geom_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_GEOM, "object_geom"
            )

            print("🔧 Contact detection setup:")
            print(f"   Finger geom IDs: {left_finger_geom_ids}")
            print(f"   Object geom ID: {object_geom_id}")

        except Exception as e:
            print(f"⚠️ Contact detection setup failed: {e}")
            left_finger_geom_ids = []
            object_geom_id = -1

        # Launch MuJoCo viewer
        with mujoco.viewer.launch_passive(
            model, data, show_left_ui=False, show_right_ui=False
        ) as viewer:
            print("\nMuJoCo viewer launched (visualization only)")
            print("🎮 Use TERMINAL WINDOW for control, not MuJoCo window!")
            print("MuJoCo window shows simulation state\n")

            while (
                viewer.is_running()
                and episodes_saved < NUM_EPISODES_TO_COLLECT
                and RUNNING
            ):
                logging.info(
                    f"🎬 Starting episode {episodes_saved + 1}/"
                    f"{NUM_EPISODES_TO_COLLECT}"
                )
                msg = (
                    f"Episode {episodes_saved + 1}: Use terminal to control, "
                    "'x' to save, 'z' to reset"
                )
                print(msg)

                # Reset simulation and episode buffer
                mujoco.mj_resetData(model, data)

                obj_joint_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_JOINT, "object_joint"
                )
                data.qpos[obj_joint_id : obj_joint_id + 3] = np.random.uniform(
                    low=[0.35, -0.15, 1.02],
                    high=[0.55, 0.15, 1.02],
                )
                mujoco.mj_forward(model, data)

                # Clear all control signals
                data.ctrl[:] = 0.0
                dataset.clear_episode_buffer()

                episode_running = True
                step_count = 0
                last_status = time.time()

                while episode_running and viewer.is_running() and RUNNING:
                    step_start = time.time()
                    step_count += 1

                    if time.time() - last_status > 5.0:
                        non_zero_actions = np.nonzero(ACTION)[0]
                        if len(non_zero_actions) > 0:
                            active_dict = dict(
                                zip(non_zero_actions, ACTION[non_zero_actions])
                            )
                            print(f"Active: {active_dict}")
                        else:
                            msg = (
                                "Status: Waiting for input... "
                                "(try 'w' or other control keys)"
                            )
                            print(msg)
                        last_status = time.time()

                    # Get Observation
                    renderer.update_scene(data, camera="front_camera")
                    rgb_obs = renderer.render()
                    qpos, qvel, grip = (
                        data.qpos[1:8],
                        data.qvel[1:8],
                        data.qpos[8:12],
                    )
                    proprio_obs = np.concatenate([qpos, qvel, [np.mean(grip)]]).astype(
                        np.float32
                    )

                    # Step Simulation
                    if abs(LIFT_ACTION) > 0.001:
                        pos = data.qpos[lift_joint_id]
                        print(f"🔧 LIFT_ACTION: {LIFT_ACTION}, Current pos: {pos:.3f}")

                    # Get current TARGET position (not current actual position)
                    current_target = data.ctrl[lift_actuator_id]
                    new_target = current_target + LIFT_ACTION
                    new_target = np.clip(new_target, lift_range[0], lift_range[1])

                    data.ctrl[lift_actuator_id] = new_target

                    if abs(LIFT_ACTION) > 0.001:
                        msg = (
                            f"🔧 LIFT: old={current_target:.3f} + "
                            f"delta={LIFT_ACTION:.3f} = new={new_target:.3f}"
                        )
                        print(msg)
                        print(f"🔧 Actual pos: {data.qpos[lift_joint_id]:.3f}")

                    data.ctrl[left_arm_actuator_indices] += ACTION[:7] * 0.05

                    # gripper_val = 1.1 if ACTION[7] > 0.5 else 0.0
                    # data.ctrl[left_gripper_actuator_indices] = gripper_val

                    # Contact-Aware Grasping
                    contact_detected = False
                    if len(left_finger_geom_ids) > 0 and object_geom_id >= 0:
                        # if data.ncon > 0: # DEBUG
                        #     print(f"🔍 Total contacts: {data.ncon}")
                        #     for i in range(min(5, data.ncon)):
                        #         contact = data.contact[i]
                        #         g1 = contact.geom1
                        #         g2 = contact.geom2
                        #         g1_name = mujoco.mj_id2name(
                        #             model, mujoco.mjtObj.mjOBJ_GEOM, g1
                        #         ) or f"g_{g1}"
                        #         g2_name = mujoco.mj_id2name(
                        #             model, mujoco.mjtObj.mjOBJ_GEOM, g2
                        #         print(f"   Contact {i}: {g1_name} <-> {g2_name}")

                        for i in range(data.ncon):
                            contact = data.contact[i]
                            geom1, geom2 = contact.geom1, contact.geom2
                            if (
                                geom1 in left_finger_geom_ids
                                and geom2 == object_geom_id
                            ) or (
                                geom2 in left_finger_geom_ids
                                and geom1 == object_geom_id
                            ):
                                contact_detected = True
                                break

                    # Apply gripper control based on contact
                    if IS_GRASPING:
                        if contact_detected:
                            current_grip = np.mean(
                                data.ctrl[left_gripper_actuator_indices]
                            )
                            if current_grip < 0.8:
                                data.ctrl[left_gripper_actuator_indices] += 0.01
                            if step_count % 60 == 0:
                                print("Contact detected - holding with secure grip")
                        else:
                            data.ctrl[
                                left_gripper_actuator_indices
                            ] += 0.02  # Slow closing
                    else:
                        # Open gripper
                        data.ctrl[left_gripper_actuator_indices] = 0.0

                    gripper_min = 0.0
                    gripper_max = 1.1
                    data.ctrl[left_gripper_actuator_indices] = np.clip(
                        data.ctrl[left_gripper_actuator_indices],
                        gripper_min,
                        gripper_max,
                    )

                    LIFT_ACTION = 0.0

                    if step_count % 60 == 0:  # Every 2 seconds
                        non_zero_ctrl = [
                            (i, v) for i, v in enumerate(data.ctrl) if abs(v) > 0.01
                        ]
                        if non_zero_ctrl:
                            print(f"🔧 Active controls: {non_zero_ctrl}")

                    mujoco.mj_step(model, data)

                    # Record Frame
                    ACTION[7] = (
                        1.0
                        if np.mean(data.ctrl[left_gripper_actuator_indices]) > 0.5
                        else -1.0
                    )

                    dataset.add_frame(
                        {
                            "observation.rgb": Image.fromarray(rgb_obs),
                            "observation.state": proprio_obs,
                            "action": ACTION.copy(),
                        },
                        task="Pick up the object and place it in the target location.",
                    )

                    # Episode Control
                    if SHOULD_RESET:
                        logging.warning("🔄 Resetting episode...")
                        SHOULD_RESET = False
                        episode_running = False
                        ACTION.fill(0.0)
                        data.ctrl[:] = 0.0

                    if SHOULD_SAVE:
                        logging.info("💾 Episode saved successfully!")
                        dataset.save_episode()
                        episodes_saved += 1
                        SHOULD_SAVE = False
                        episode_running = False
                        ACTION.fill(0.0)

                    # --- Render to screen ---
                    viewer.sync()

                    time.sleep(max(0, 1.0 / SIM_HZ - (time.time() - step_start)))

    logging.info(f"Finished! Successfully collected {episodes_saved} episodes.")


def print_instructions():
    print(
        """
    🤖 === FFW-BG2 Teleoperation Control (TERMINAL MODE) === 🤖\n
    🚨 IMPORTANT: Use THIS TERMINAL for control, NOT the MuJoCo window! 🚨\n
    🎮 Left Arm Movement Controls:
       A/D: Shoulder Left/Right rotation
       W/S: Shoulder Up/Down (away from/toward torso)
       R/F: Elbow Twist CCW/CW
       Q/E: Elbow Forward/Back
       T/Y: Wrist Twist CCW/CW
       U/I: Wrist Forward/Back
       O/P: Gripper Away/Toward body\n
      Episode Control:
       Z: Reset episode  |  X: Save episode\n
      Gripper Control:
       G: Close Gripper  |  H: Open Gripper\n
      Torso Control:
       J/K: Torso Lift Down/Up\n\n
       SPACE: Emergency stop\n
    🛑 Exit: Ctrl+C\n
      The MuJoCo window shows the simulation but doesn't accept input.
      Focus on THIS terminal window and press the control keys!
    ===============================================================
    """
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
