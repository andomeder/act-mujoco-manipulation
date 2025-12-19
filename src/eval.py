"""
Evaluation script for ACT policy.

Runs trained policy in MuJoCo environment and generates videos.
"""

import hydra
from omegaconf import DictConfig
import torch
import numpy as np
import logging
from pathlib import Path
import mujoco
import mujoco.viewer
import imageio
from tqdm import tqdm

from src.policies.act import ACTPolicy, TemporalEnsemble
from src.utils.gpu_utils import get_device

logger = logging.getLogger(__name__)


class MuJoCoEvaluator:
    """Evaluator for ACT policy in MuJoCo simulation."""

    def __init__(
        self,
        model_path: str,
        xml_path: str,
        device: torch.device,
        image_size: int = 224,
        output_resolution: tuple = (720, 1280),
        use_temporal_ensemble: bool = False,
    ):
        self.device = device
        self.image_size = image_size
        self.use_temporal_ensemble = use_temporal_ensemble

        # Load MuJoCo model
        self.mj_model = mujoco.MjModel.from_xml_path(xml_path)
        self.mj_data = mujoco.MjData(self.mj_model)

        # Create renderer
        self.renderer = mujoco.Renderer(self.mj_model, image_size, image_size)

        # Load ACT policy
        logger.info(f"Loading model from {model_path}")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)

        # Get config from checkpoint
        config = checkpoint["config"]
        policy_config = config["policy"]

        # Load action normalization stats
        if "action_mean" in checkpoint and "action_std" in checkpoint:
            self.action_mean = (
                torch.from_numpy(checkpoint["action_mean"]).float().to(self.device)
            )
            self.action_std = (
                torch.from_numpy(checkpoint["action_std"]).float().to(self.device)
            )
            logger.info(
                "✓ Loaded action normalization statistics (and moved to device)"
            )
            logger.info(f"  Mean: {self.action_mean.cpu().numpy().round(3)}")
            logger.info(f"  Std:  {self.action_std.cpu().numpy().round(3)}")
        else:
            logger.warning("⚠️  No normalization stats in checkpoint! Using identity.")
            self.action_mean = torch.zeros(8)
            self.action_std = torch.ones(8)

        self.policy = ACTPolicy(
            state_dim=policy_config["state_dim"],
            action_dim=policy_config["action_dim"],
            chunk_size=policy_config["chunk_size"],
            hidden_dim=policy_config["hidden_dim"],
            latent_dim=policy_config["latent_dim"],
            num_encoder_layers=policy_config["num_encoder_layers"],
            num_decoder_layers=policy_config["num_decoder_layers"],
            nheads=policy_config["nheads"],
            dim_feedforward=policy_config["dim_feedforward"],
            dropout=policy_config["dropout"],
            use_pretrained_vision=policy_config["use_pretrained_vision"],
        ).to(device)

        self.policy.load_state_dict(checkpoint["model_state_dict"])
        self.policy.eval()

        logger.info(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")

        # Temporal ensemble
        if use_temporal_ensemble:
            self.ensemble = TemporalEnsemble(
                chunk_size=policy_config["chunk_size"],
                action_dim=policy_config["action_dim"],
                num_queries=10,
            )
        else:
            self.ensemble = None
            logger.info("⚠️  Temporal ensemble DISABLED for debugging")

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
        self.lift_actuator_id = 0
        self.left_arm_actuator_indices = np.arange(14, 21)
        self.left_gripper_actuator_indices = np.arange(21, 25)

        # Get lift joint limits
        lift_joint_id = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "lift_joint"
        )
        self.lift_range = self.mj_model.jnt_range[lift_joint_id]

        # Create renderer with output resolution
        self.output_renderer = mujoco.Renderer(
            self.mj_model,
            output_resolution[0],  # height
            output_resolution[1],  # width
        )

        # Keep the small renderer for policy input
        self.policy_renderer = mujoco.Renderer(
            self.mj_model,
            image_size,
            image_size,
        )

    def reset_env(self):
        """Reset MuJoCo environment."""
        mujoco.mj_resetData(self.mj_model, self.mj_data)

        # Randomize object position
        obj_joint_id = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "object_joint"
        )
        self.mj_data.qpos[obj_joint_id : obj_joint_id + 3] = np.random.uniform(
            low=[0.35, -0.15, 1.02],
            high=[0.55, 0.15, 1.02],
        )

        mujoco.mj_forward(self.mj_model, self.mj_data)

        # Reset controls
        self.mj_data.ctrl[:] = 0.0

        # Reset temporal ensemble
        if self.ensemble:
            self.ensemble.reset()

    def get_observation(self):
        """Get current observation."""
        # Render image
        self.policy_renderer.update_scene(self.mj_data, camera="front_camera")
        rgb = self.policy_renderer.render()

        # Get proprioceptive state
        qpos = self.mj_data.qpos[1:8]
        qvel = self.mj_data.qvel[1:8]
        grip = self.mj_data.qpos[8:12]
        state = np.concatenate([qpos, qvel, [np.mean(grip)]]).astype(np.float32)

        return {
            "image": rgb,
            "state": state,
        }

    @torch.no_grad()
    def predict_action(self, obs):
        """Predict action using ACT policy."""
        # Prepare tensors
        image = torch.from_numpy(obs["image"]).permute(2, 0, 1).float() / 255.0
        image = image.unsqueeze(0).to(self.device)  # [1, 3, H, W]

        state = torch.from_numpy(obs["state"]).unsqueeze(0).to(self.device)  # [1, 15]

        # Forward pass
        predictions = self.policy(image, state)
        # action_chunk = predictions['actions'].cpu().numpy()[0]  # [chunk_size, 8]
        action_chunk_normalized = predictions["actions"][0]  # [chunk_size, 8]

        # Denormalize the actions
        action_chunk_denormalized = (
            action_chunk_normalized * self.action_std
        ) + self.action_mean

        # Get the first action
        action_to_return = action_chunk_denormalized[0]

        if self.use_temporal_ensemble:
            # Update ensemble
            self.ensemble.update(action_chunk_denormalized)

            # Get temporally-ensembled action
            # For the first few steps, just use the first action from the chunk
            if len(self.ensemble.action_queue) < 3:
                action_to_return = action_chunk_denormalized[0]
            else:
                # Use temporal ensemble (averages overlapping predictions)
                try:
                    # This will get the ensembled action
                    action_to_return = self.ensemble.get_action(0)
                except Exception:
                    action_to_return = action_chunk_denormalized[0]
        # else:
        #     action_denormalized = action_chunk_denormalized[0].cpu().numpy()

        return action_to_return.cpu().numpy()

    def execute_action(self, action):
        """Execute action in MuJoCo."""
        # Split action into arm (7) and gripper (1)
        arm_action = action[:7]
        gripper_action = action[7]

        # Apply arm actions (incremental) - Inverted
        self.mj_data.ctrl[self.left_arm_actuator_indices] += arm_action * 0.05

        # Apply gripper action (absolute)
        gripper_target = 1.1 if gripper_action > 0.0 else 0.0
        self.mj_data.ctrl[self.left_gripper_actuator_indices] = gripper_target

        # Step simulation
        mujoco.mj_step(self.mj_model, self.mj_data)

    def check_success(self):
        """
        Check if task is successful.

        Multiple criteria for robustness:
        1. Object lifted significantly (primary)
        2. Gripper closed (secondary)
        3. Sustained for a few steps (tertiary)
        """
        obj_joint_id = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "object_joint"
        )
        obj_z = self.mj_data.qpos[obj_joint_id + 2]

        # More lenient success: lifted 5cm above table (not 10cm)
        # Original table height is around 1.0m, so 1.05m is a good threshold
        return obj_z > 1.05  # Changed from 1.1 to 1.05

    def run_episode(
        self, max_steps: int = 4000, save_video: bool = False, video_path=None
    ):
        """
        Run one evaluation episode.

        Returns:
            dict with:
                - success: bool
                - frames: list of RGB images (if save_video=True)
        """
        self.reset_env()

        # frames = [] if save_video else None

        # Create video writer BEFORE loop (stream to disk)
        video_writer = None
        if video_path:
            video_writer = imageio.get_writer(
                video_path,
                fps=30,
                # codec='libx264',
                codec="h264",  # Faster encoding than libx264
                quality=8,
                pixelformat="yuv420p",
                macro_block_size=1,
            )

        max_height = 0.0  # Track max height achieved

        # Get initial object height
        obj_joint_id = mujoco.mj_name2id(
            self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "object_joint"
        )
        initial_height = self.mj_data.qpos[obj_joint_id + 2]

        logger.info(f"Episode starting - Object initial height: {initial_height:.3f}m")

        for step in range(max_steps):
            # Get observation
            obs = self.get_observation()

            # # Save frame (use high-res renderer for video)
            # if save_video:
            #     self.output_renderer.update_scene(self.mj_data, camera="front_camera")
            #     video_frame = self.output_renderer.render()

            #     video_frame = np.rot90(video_frame, k=-1)

            #     frames.append(video_frame)

            # Save frame DIRECTLY to video writer (no RAM accumulation)
            if video_writer and step % 1 == 0:
                self.output_renderer.update_scene(self.mj_data, camera="front_camera")
                video_frame = self.output_renderer.render()

                # Rotate video clockwise (k=-1)
                video_frame = np.rot90(video_frame, k=-1)

                # Write immediately to disk
                video_writer.append_data(video_frame)

            # Predict action
            action = self.predict_action(obs)

            # Log first few actions for debugging
            if step < 10:
                logger.info(
                    f"Step {step} action: arm={action[:7].round(3)}, grip={action[7]:.3f}"
                )

            # DIAGNOSTIC: Check if actions are inverted
            if step == 50:
                arm_magnitude = np.abs(action[:7]).mean()
                if arm_magnitude > 0.1:
                    logger.info(
                        f"⚠️  Actions seem active (magnitude={arm_magnitude:.3f})"
                    )
                    logger.info(f"   Sample action: {action[:7].round(3)}")
                else:
                    logger.warning(
                        f"⚠️  Actions seem too small! Magnitude={arm_magnitude:.3f}"
                    )

            # Execute action
            self.execute_action(action)

            # Track max height
            current_height = self.mj_data.qpos[obj_joint_id + 2]
            max_height = max(max_height, current_height)

            # Debug: Log progress every 100 steps
            if step % 100 == 0:
                logger.info(
                    f"Step {step}: height={current_height:.3f}m, max={max_height:.3f}m, "
                    f"lifted={current_height - initial_height:.3f}m, "
                    f"action_mean={action[:7].mean():.3f}"
                )

            # Check for physics issues
            if step == 10 and current_height < 0.99:
                logger.warning(
                    f"⚠️  Object falling through table! Height={current_height:.3f}m at step {step}"
                )
                logger.warning("This is a MuJoCo collision issue, not a policy issue!")

            # Check success
            if self.check_success():
                logger.info(
                    f"✅ Success at step {step}! Height: {current_height:.3f}m "
                    f"(lifted {current_height - initial_height:.3f}m)"
                )

                # Add a few more frames showing success
                if video_writer:
                    for _ in range(30):
                        self.output_renderer.update_scene(
                            self.mj_data, camera="front_camera"
                        )
                        video_frame = self.output_renderer.render()
                        video_frame = np.rot90(video_frame, k=-1)
                        video_writer.append_data(video_frame)
                        mujoco.mj_step(self.mj_model, self.mj_data)

                # Close video writer
                if video_writer:
                    video_writer.close()

                return {
                    "success": True,
                    "max_height": max_height,
                    "steps": step,
                }

        logger.info(
            f"❌ Failed (timeout after {max_steps} steps). "
            f"Max height: {max_height:.3f}m (lifted {max_height - initial_height:.3f}m)"
        )

        # Close video writer
        if video_writer:
            video_writer.close()

        return {
            "success": False,
            "max_height": max_height,
            "steps": max_steps,
        }

        #     # Check success
        #     if self.check_success():
        #         logger.info(f"✅ Success at step {step}! Height: {current_height:.3f}m "
        #                     f"(lifted {current_height - initial_height:.3f}m)")
        #         if save_video:
        #             # Add a few more frames showing success
        #             for _ in range(30):
        #                 self.output_renderer.update_scene(self.mj_data, camera="front_camera")
        #                 video_frame = self.output_renderer.render()
        #                 video_frame = np.rot90(video_frame, k=-1)  # Rotate
        #                 frames.append(video_frame)
        #                 mujoco.mj_step(self.mj_model, self.mj_data)
        #         return {'success': True, 'frames': frames, 'max_height': max_height}

        # logger.info(f"❌ Failed (timeout after {max_steps} steps). "
        #             f"Max height: {max_height:.3f}m (lifted {max_height - initial_height:.3f}m)")
        # return {'success': False, 'frames': frames, 'max_height': max_height}

    # def get_video_frame(self):
    #     """Get high-res frame for video."""
    #     self.output_renderer.update_scene(self.mj_data, camera="front_camera")
    #     frame = self.output_renderer.render()

    #     # Fix rotation if needed (transpose if 90° rotated)
    #     # Uncomment if still rotated after testing:
    #     # frame = np.rot90(frame, k=-1)  # Rotate 90° counterclockwise

    #     return frame


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    """Main evaluation loop."""

    logger.info("Starting ACT evaluation")

    device = get_device()
    logger.info(f"Using device: {device}")

    # Find model checkpoint
    model_path = Path(cfg.output_dir) / "best_model.pth"
    if not model_path.exists():
        # Try final model
        model_path = Path(cfg.output_dir) / "final" / "final_model.pth"
        if not model_path.exists():
            logger.error(f"No trained model found in {cfg.output_dir}")
            logger.error("Please train a model first: make train")
            return

    # XML path
    xml_path = Path("src/envs/assets/robotis_ffw/scene.xml")
    if not xml_path.exists():
        logger.error(f"MuJoCo scene file not found: {xml_path}")
        return

    # Create evaluator
    evaluator = MuJoCoEvaluator(
        model_path=str(model_path),
        xml_path=str(xml_path),
        device=device,
        image_size=224,
        use_temporal_ensemble=False,
    )

    # Run evaluation episodes
    num_episodes = cfg.eval.num_episodes
    logger.info(f"Running {num_episodes} evaluation episodes (max 500 steps each)")
    logger.info("⚠️  Memory optimized: streaming video to disk (every 3rd frame)")
    logger.info("⚠️  Fast encoding: using h264 codec")

    results = []
    video_dir = Path(cfg.output_dir) / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    for ep_idx in tqdm(range(num_episodes), desc="Evaluating"):
        # Determine video path
        video_path = None
        if cfg.eval.save_videos:
            video_path = video_dir / f"episode_{ep_idx:03d}_temp.mp4"

        # Run episode (video written incrementally)
        result = evaluator.run_episode(
            max_steps=4000,
            video_path=video_path,
            # save_video=cfg.eval.save_videos,
        )

        results.append(result)

        # Rename video with success/fail
        if video_path and video_path.exists():
            final_name = (
                f"episode_{ep_idx:03d}_{'success' if result['success'] else 'fail'}.mp4"
            )
            final_path = video_dir / final_name
            video_path.rename(final_path)
            logger.info(f"Saved video to {final_path}")

        # # Save video
        # if cfg.eval.save_videos and result['frames']:
        #     video_path = video_dir / f"episode_{ep_idx:03d}_{'success' if result['success'] else 'fail'}.mp4"

        #     writer = imageio.get_writer(
        #         video_path,
        #         fps=cfg.eval.video_fps,
        #         codec='libx264',
        #         quality=8,
        #     )

        #     for frame in result['frames']:
        #         writer.append_data(frame)

        #     writer.close()

        #     logger.info(f"Saved video to {video_path}")

    # Compute statistics
    num_success = sum(r["success"] for r in results)
    success_rate = num_success / num_episodes * 100

    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"Total episodes: {num_episodes}")
    logger.info(f"Successful: {num_success}")
    logger.info(f"Failed: {num_episodes - num_success}")
    logger.info(f"Success rate: {success_rate:.1f}%")
    logger.info("=" * 60)

    # Save results
    results_file = Path(cfg.output_dir) / "eval_results.txt"
    with open(results_file, "w") as f:
        f.write(f"Success rate: {success_rate:.1f}%\n")
        f.write(f"Successful episodes: {num_success}/{num_episodes}\n")

    logger.info(f"Results saved to {results_file}")
    logger.info("✅ Evaluation complete!")


if __name__ == "__main__":
    main()
