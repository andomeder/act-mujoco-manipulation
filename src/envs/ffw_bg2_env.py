import logging
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

logger = logging.getLogger(__name__)


class FfwBg2Env(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode="rgb_array", image_size=224):
        super().__init__()
        self.image_size = image_size
        xml_path = Path(__file__).parent / "assets/robotis_ffw/scene.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float32)

        self.observation_space = spaces.Dict(
            {
                "rgb": spaces.Box(
                    low=0, high=255, shape=(image_size, image_size, 3), dtype=np.uint8
                ),
                "state": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32
                ),
            }
        )

        self.camera_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, "front_camera"
        )

    def _get_obs(self):
        qpos_left = self.data.qpos[1:8]
        qvel_left = self.data.qvel[1:8]
        gripper_pos = self.data.qpos[8:12]
        proprio = np.concatenate([qpos_left, qvel_left, [np.mean(gripper_pos)]]).astype(
            np.float32
        )

        renderer = mujoco.Renderer(self.model, self.image_size, self.image_size)
        renderer.update_scene(self.data, camera=self.camera_id)
        rgb = renderer.render()

        return {"rgb": rgb, "state": proprio}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        if self.np_random:
            obj_pos = self.np_random.uniform(
                low=[0.5, -0.2, 0.85], high=[0.7, 0.2, 0.85], size=3
            )
            obj_joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, "object_joint"
            )
            self.data.qpos[obj_joint_id : obj_joint_id + 3] = obj_pos
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        # Action is a delta to the current joint positions
        current_qpos = self.data.qpos[1:8]
        target_qpos = (
            current_qpos + action[:7] * 0.05
        )  # small multiplier for fine control
        self.data.ctrl[2:9] = target_qpos

        # Gripper is positional
        self.data.ctrl[9:13] = 1.1 if action[7] > 0.5 else 0.0

        mujoco.mj_step(self.model, self.data, nstep=5)

        obj_pos = self.data.body("object_to_manipulate").xpos
        target_pos = self.model.site("target").pos
        distance = np.linalg.norm(obj_pos - target_pos)
        terminated = bool(distance < 0.05)

        return self._get_obs(), -distance, terminated, False, {}

    def render(self):
        renderer = mujoco.Renderer(self.model, self.image_size, self.image_size)
        renderer.update_scene(self.data, camera=self.camera_id)
        return renderer.render()
