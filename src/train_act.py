"""
Training script for ACT policy.
"""

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import logging
from pathlib import Path
import wandb
from tqdm import tqdm

from src.policies.act import ACTPolicy
from src.utils.gpu_utils import get_device
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

logger = logging.getLogger(__name__)


class ACTDataset(torch.utils.data.Dataset):
    """
    Wrapper around LeRobotDataset for ACT training.

    Caches only actions/states (tiny). Loads images on-demand (fast enough).
    This keeps RAM usage under 500MB instead of 35GB.

    Normalizes Actions
    """

    def __init__(
        self,
        dataset: LeRobotDataset,
        chunk_size: int = 100,
        subsample: int = 1,
        normalize_actions: bool = True,
    ):
        self.dataset = dataset
        self.chunk_size = chunk_size
        self.normalize_actions = normalize_actions

        logger.info(
            f"Building dataset (chunk_size={chunk_size}, subsample={subsample})..."
        )

        # Load only small data into RAM (actions + states)
        logger.info("Caching actions and states (lightweight)...")
        hf_dataset = dataset.hf_dataset.with_format("torch")
        all_data = hf_dataset[:]

        # Cache only the small stuff
        self.states_cache = all_data["observation.state"].float()
        self.actions_cache = all_data["action"].float()

        # Determine image key
        if "observation.image" in all_data:
            self.image_key = "observation.image"
        elif "observation.rgb" in all_data:
            self.image_key = "observation.rgb"
        else:
            raise KeyError(
                "Dataset must contain 'observation.image' or 'observation.rgb'"
            )

        # Log cache sizes
        action_mb = (
            self.actions_cache.element_size()
            * self.actions_cache.nelement()
            / (1024**2)
        )
        state_mb = (
            self.states_cache.element_size() * self.states_cache.nelement() / (1024**2)
        )
        total_mb = action_mb + state_mb

        logger.info(
            f"Cache size: {total_mb:.1f} MB (states: {state_mb:.1f} MB, actions: {action_mb:.1f} MB)"
        )
        logger.info("Images will be loaded on-demand (not cached)")

        # Compute action statistics for normalization
        if self.normalize_actions:
            # Compute per-dimension statistics
            self.action_mean = self.actions_cache.mean(dim=0)
            self.action_std = (
                self.actions_cache.std(dim=0) + 1e-6
            )  # Avoid division by zero

            logger.info("Action normalization statistics:")
            logger.info(f"  Mean: {self.action_mean.numpy()}")
            logger.info(f"  Std:  {self.action_std.numpy()}")

            # Check for suspicious values
            arm_actions = self.actions_cache[:, :7]
            arm_mean_magnitude = arm_actions.abs().mean().item()
            logger.info(f"  Arm action mean magnitude: {arm_mean_magnitude:.4f}")

            if arm_mean_magnitude < 0.01:
                logger.warning(
                    "⚠️  ARM ACTIONS VERY SMALL! Your training data might have mostly zeros!"
                )
                logger.warning(
                    "⚠️  This suggests keyboard commands reset too quickly during collection"
                )
                logger.warning(
                    "⚠️  Consider collecting new data with longer action pulses"
                )

            # Normalize cached actions
            self.actions_cache = (
                self.actions_cache - self.action_mean
            ) / self.action_std
            logger.info("✓ Actions normalized to mean=0, std=1")
        else:
            self.action_mean = torch.zeros(self.actions_cache.shape[1])
            self.action_std = torch.ones(self.actions_cache.shape[1])

        # Build valid indices
        self.valid_indices = []
        for ep_idx in range(dataset.num_episodes):
            ep_length = (
                dataset.episode_data_index["to"][ep_idx]
                - dataset.episode_data_index["from"][ep_idx]
            )
            if ep_length >= chunk_size:
                ep_start = dataset.episode_data_index["from"][ep_idx]
                ep_end = dataset.episode_data_index["to"][ep_idx] - chunk_size + 1
                ep_indices = list(range(ep_start, ep_end, subsample))
                self.valid_indices.extend(ep_indices)

        logger.info(f"✓ Dataset ready with {len(self.valid_indices)} training samples")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        """
        Get a training sample.

        Returns:
            dict with:
                - 'observation.image': [C, H, W] float32 in [0, 1]
                - 'observation.state': [state_dim] float32
                - 'actions': [chunk_size, action_dim] float32
        """
        start_idx = self.valid_indices[idx]

        # Load image on-demand (from disk, but with HF caching it's fast)
        frame = self.dataset[start_idx]
        image = frame[self.image_key]

        # Convert image to float32 and normalize
        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        else:
            image = image.float()

        # Get cached actions/states (instant)
        state = self.states_cache[start_idx]
        actions = self.actions_cache[start_idx : start_idx + self.chunk_size]

        return {
            "observation.image": image,
            "observation.state": state,
            "actions": actions,
        }

    def denormalize_actions(self, normalized_actions):
        """Convert normalized actions back to original scale."""
        return normalized_actions * self.action_std + self.action_mean


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    """Main training loop."""

    # Setup
    logger.info("Starting ACT training")
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    device = get_device()
    logger.info(f"Using device: {device}")

    # WandB
    if cfg.wandb.enable:
        wandb.init(
            project=cfg.wandb.project,
            name=cfg.experiment_name,
            config=OmegaConf.to_container(cfg, resolve=True),
        )
        logger.info("Weights & Biases logging enabled")

    # Load dataset
    dataset_path = Path(f"datasets/{cfg.dataset.name}")
    logger.info(f"Loading dataset from: {dataset_path}")

    if not dataset_path.exists():
        logger.error(f"Dataset not found at {dataset_path}")
        logger.error("Please collect data first using: make collect-data")
        return

    try:
        lerobot_dataset = LeRobotDataset(repo_id=cfg.dataset.repo_id, root=dataset_path)
        logger.info(f"Loaded dataset with {lerobot_dataset.num_episodes} episodes")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return

    # Create ACT dataset wrapper(with normalization)
    train_dataset = ACTDataset(
        lerobot_dataset,
        chunk_size=cfg.policy.chunk_size,
        normalize_actions=True,  # ENABLED!
    )

    # Save normalization stats to checkpoint directory
    norm_stats = {
        "action_mean": train_dataset.action_mean.numpy(),
        "action_std": train_dataset.action_std.numpy(),
    }
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / "action_norm_stats.npz", **norm_stats)
    logger.info(f"Saved normalization stats to {output_dir / 'action_norm_stats.npz'}")

    # DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        pin_memory=(device.type != "cpu"),
        drop_last=True,
    )

    # Create policy
    logger.info("Creating ACT policy")
    policy = ACTPolicy(
        state_dim=cfg.policy.state_dim,
        action_dim=cfg.policy.action_dim,
        chunk_size=cfg.policy.chunk_size,
        hidden_dim=cfg.policy.hidden_dim,
        latent_dim=cfg.policy.latent_dim,
        num_encoder_layers=cfg.policy.num_encoder_layers,
        num_decoder_layers=cfg.policy.num_decoder_layers,
        nheads=cfg.policy.nheads,
        dim_feedforward=cfg.policy.dim_feedforward,
        dropout=cfg.policy.dropout,
        use_pretrained_vision=cfg.policy.use_pretrained_vision,
    ).to(device)

    num_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    logger.info(f"Policy has {num_params:,} trainable parameters")

    # Optimizer
    optimizer = optim.AdamW(
        policy.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )

    # Learning rate scheduler (cosine annealing)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.training.num_epochs,
        eta_min=cfg.training.lr * 0.01,
    )

    # Training loop
    logger.info(f"Starting training for {cfg.training.num_epochs} epochs")

    global_step = 0
    best_loss = float("inf")

    for epoch in range(cfg.training.num_epochs):
        policy.train()
        epoch_losses = {
            "total": 0.0,
            "recon": 0.0,
            "kl": 0.0,
        }

        # Progress bar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.training.num_epochs}")

        for batch_idx, batch in enumerate(pbar):
            # Move to device
            images = batch["observation.image"].to(device)
            states = batch["observation.state"].to(device)
            actions = batch["actions"].to(device)  # normalized

            # Forward pass
            predictions = policy(images, states, actions)

            # Compute loss
            losses = policy.compute_loss(
                predictions,
                actions,
                kl_weight=cfg.training.kl_weight,
            )

            # Backward pass
            optimizer.zero_grad()
            losses["total_loss"].backward()

            # Gradient clipping
            if cfg.training.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    policy.parameters(), cfg.training.grad_clip
                )

            optimizer.step()

            # Accumulate losses
            epoch_losses["total"] += losses["total_loss"].item()
            epoch_losses["recon"] += losses["recon_loss"].item()
            epoch_losses["kl"] += losses["kl_loss"].item()

            # Update progress bar
            pbar.set_postfix(
                {
                    "loss": f"{losses['total_loss'].item():.4f}",
                    "recon": f"{losses['recon_loss'].item():.4f}",
                    "kl": f"{losses['kl_loss'].item():.4f}",
                }
            )

            # Log to wandb
            if cfg.wandb.enable and global_step % cfg.training.log_freq == 0:
                wandb.log(
                    {
                        "train/total_loss": losses["total_loss"].item(),
                        "train/recon_loss": losses["recon_loss"].item(),
                        "train/kl_loss": losses["kl_loss"].item(),
                        "train/lr": optimizer.param_groups[0]["lr"],
                    },
                    step=global_step,
                )

            global_step += 1

        # Average epoch losses
        num_batches = len(train_loader)
        for key in epoch_losses:
            epoch_losses[key] /= num_batches

        # Step scheduler
        scheduler.step()

        # Log epoch summary
        logger.info(
            f"Epoch {epoch+1}/{cfg.training.num_epochs} - "
            f"Loss: {epoch_losses['total']:.4f} "
            f"(Recon: {epoch_losses['recon']:.4f}, KL: {epoch_losses['kl']:.4f}) "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

        if cfg.wandb.enable:
            wandb.log(
                {
                    "epoch": epoch + 1,
                    "train/epoch_loss": epoch_losses["total"],
                    # 'train/epoch_recon': epoch_losses['recon'],
                    # 'train/epoch_kl': epoch_losses['kl'],
                },
                step=global_step,
            )

        # Save checkpoint
        if (epoch + 1) % cfg.training.save_freq == 0:
            checkpoint_dir = Path(cfg.output_dir) / f"epoch_{epoch+1:04d}"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            checkpoint = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "model_state_dict": policy.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "loss": epoch_losses["total"],
                "config": OmegaConf.to_container(cfg, resolve=True),
                "action_mean": train_dataset.action_mean.numpy(),
                "action_std": train_dataset.action_std.numpy(),
            }

            checkpoint_path = checkpoint_dir / "checkpoint.pth"
            torch.save(checkpoint, checkpoint_path)
            logger.info(f"Saved checkpoint to {checkpoint_path}")

            # Save best model
            if epoch_losses["total"] < best_loss:
                best_loss = epoch_losses["total"]
                best_path = Path(cfg.output_dir) / "best_model.pth"
                torch.save(checkpoint, best_path)
                logger.info(f"New best model! Loss: {best_loss:.4f}")

    # Save final model
    final_dir = Path(cfg.output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_checkpoint = {
        "epoch": cfg.training.num_epochs,
        "global_step": global_step,
        "model_state_dict": policy.state_dict(),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "action_mean": train_dataset.action_mean.numpy(),
        "action_std": train_dataset.action_std.numpy(),
    }
    torch.save(final_checkpoint, final_dir / "final_model.pth")
    logger.info(f"Saved final model to {final_dir}")

    logger.info("✅ Training complete!")

    if cfg.wandb.enable:
        wandb.finish()


if __name__ == "__main__":
    main()
