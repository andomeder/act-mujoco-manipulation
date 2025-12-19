"""
Test dataset slicing capability.
"""

import hydra
from omegaconf import DictConfig
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    """Test if LeRobotDataset supports efficient slicing."""

    logger.info("=" * 70)
    logger.info("DATASET SLICING TEST")
    logger.info("=" * 70)

    dataset_path = Path(f"datasets/{cfg.dataset.name}")

    if not dataset_path.exists():
        logger.error(f"Dataset not found at {dataset_path}")
        return

    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

        dataset = LeRobotDataset(repo_id=cfg.dataset.repo_id, root=dataset_path)

        logger.info(f"\nDataset: {cfg.dataset.name}")
        logger.info(f"Episodes: {dataset.num_episodes}")
        logger.info(f"Total frames: {len(dataset)}")

        # Test 1: Single item
        logger.info("\n" + "-" * 70)
        logger.info("[Test 1] Single frame access: dataset[0]")
        logger.info("-" * 70)
        single = dataset[0]
        logger.info(f"Type: {type(single)}")
        logger.info(f"Keys: {list(single.keys())}")
        logger.info(f"Action shape: {single['action'].shape}")
        logger.info(f"Action dtype: {single['action'].dtype}")

        # Test 2: Slice
        logger.info("\n" + "-" * 70)
        logger.info("[Test 2] Slice access: dataset[0:10]")
        logger.info("-" * 70)

        try:
            import time

            start = time.time()
            batch = dataset[0:10]
            slice_time = time.time() - start

            logger.info(f"✅ SLICING WORKS! (took {slice_time:.4f}s)")
            logger.info(f"Type: {type(batch)}")
            logger.info(f"Keys: {list(batch.keys())}")
            logger.info(f"Action shape: {batch['action'].shape}")

            if batch["action"].shape[0] == 10:
                logger.info(f"\n{'=' * 70}")
                logger.info("✅ VERDICT: USE OPTIMIZED SLICING!")
                logger.info("=" * 70)
                logger.info("\nIn your ACTDataset.__getitem__, replace:")
                logger.info("  ❌ OLD (slow):")
                logger.info("     actions = []")
                logger.info("     for i in range(self.chunk_size):")
                logger.info("         action = self.dataset[start_idx + i]['action']")
                logger.info("         actions.append(action)")
                logger.info("     actions = torch.stack(actions, dim=0)")
                logger.info("\n  ✅ NEW (fast):")
                logger.info(
                    "     batch = self.dataset[start_idx : start_idx + self.chunk_size]"
                )
                logger.info("     actions = batch['action']")

                # Test speed difference
                logger.info("\n" + "-" * 70)
                logger.info("[Speed Test] Loop vs Slice (100 items)")
                logger.info("-" * 70)

                import torch

                # Loop method
                start = time.time()
                actions_loop = []
                for i in range(100):
                    actions_loop.append(dataset[i]["action"])
                actions_loop = torch.stack(actions_loop, dim=0)
                loop_time = time.time() - start

                # Slice method
                start = time.time()
                _ = dataset[0:100]["action"]  # Test slice access
                slice_time = time.time() - start

                logger.info(f"Loop method:  {loop_time:.4f}s")
                logger.info(f"Slice method: {slice_time:.4f}s")
                logger.info(f"Speedup: {loop_time / slice_time:.1f}x faster")

            else:
                logger.warning(f"⚠️  Unexpected batch shape: {batch['action'].shape}")

        except (TypeError, KeyError) as e:
            logger.error(f"❌ SLICING NOT SUPPORTED: {e}")
            logger.info(f"\n{'=' * 70}")
            logger.info("❌ VERDICT: SLICING NOT AVAILABLE")
            logger.info("=" * 70)
            logger.info("\nOptions:")
            logger.info("1. Keep the for-loop (works but slower)")
            logger.info("2. Implement pre-caching (fastest, uses more RAM)")

    except Exception as e:
        logger.error(f"Test failed with error: {e}", exc_info=True)

    logger.info("\n" + "=" * 70)


if __name__ == "__main__":
    main()
