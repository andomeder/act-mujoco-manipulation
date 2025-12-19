"""
Action Chunking Transformer (ACT) Policy Implementation

Based on: "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware"
Paper: https://arxiv.org/abs/2304.13705
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, Tuple, Optional
import numpy as np


class ACTPolicy(nn.Module):
    """
    Action Chunking Transformer with Conditional VAE.

    Predicts chunks of future actions using a transformer-based CVAE architecture.
    """

    def __init__(
        self,
        state_dim: int = 15,
        action_dim: int = 8,
        chunk_size: int = 100,
        hidden_dim: int = 512,
        latent_dim: int = 32,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 7,
        nheads: int = 8,
        dim_feedforward: int = 3200,
        dropout: float = 0.1,
        use_pretrained_vision: bool = True,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Vision encoder (ResNet-18)
        if use_pretrained_vision:
            resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        else:
            resnet = models.resnet18(weights=None)

        # Remove final FC layer, keep feature extractor
        self.vision_encoder = nn.Sequential(*list(resnet.children())[:-1])
        vision_feature_dim = 512  # ResNet-18 output

        # Freeze early layers for stability (optional)
        for param in list(self.vision_encoder.parameters())[:-10]:
            param.requires_grad = False

        # State encoder (MLP)
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )

        # Combined feature dimension
        combined_dim = vision_feature_dim + 256

        # Project to hidden_dim
        self.feature_projection = nn.Linear(combined_dim, hidden_dim)

        # Transformer Encoder (processes observations)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nheads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
        )

        # CVAE Encoder (training only)
        # Maps (observation, actions) -> latent distribution
        self.cvae_encoder = nn.Sequential(
            nn.Linear(hidden_dim + chunk_size * action_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
        )
        self.cvae_mu = nn.Linear(512, latent_dim)
        self.cvae_logvar = nn.Linear(512, latent_dim)

        # CVAE Decoder input projection
        # Maps (observation, latent) -> decoder input
        self.latent_projection = nn.Linear(latent_dim, hidden_dim)

        # Action queries (learnable embeddings)
        self.action_queries = nn.Parameter(torch.randn(chunk_size, hidden_dim))

        # Transformer Decoder (generates action chunk)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nheads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_decoder_layers,
        )

        # Action head (projects to action space)
        self.action_head = nn.Linear(hidden_dim, action_dim)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights."""
        for name, param in self.named_parameters():
            if "vision_encoder" in name:
                continue  # Skip pretrained ResNet weights
            if "weight" in name and param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0)

    def encode_observation(
        self, images: torch.Tensor, states: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode observation (image + state) into context representation.

        Args:
            images: [B, 3, H, W]
            states: [B, state_dim]

        Returns:
            context: [B, 1, hidden_dim]
        """
        # Vision encoding
        vision_feats = self.vision_encoder(images)  # [B, 512, 1, 1]
        vision_feats = vision_feats.flatten(1)  # [B, 512]

        # State encoding
        state_feats = self.state_encoder(states)  # [B, 256]

        # Combine features
        combined = torch.cat([vision_feats, state_feats], dim=1)  # [B, 768]

        # Project to hidden_dim
        features = self.feature_projection(combined)  # [B, hidden_dim]
        features = features.unsqueeze(1)  # [B, 1, hidden_dim]

        # Pass through transformer encoder
        context = self.transformer_encoder(features)  # [B, 1, hidden_dim]

        return context

    def encode_actions(
        self,
        context: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        CVAE encoder: encode (observation, actions) to latent distribution.

        Args:
            context: [B, 1, hidden_dim]
            actions: [B, chunk_size, action_dim]

        Returns:
            mu: [B, latent_dim]
            logvar: [B, latent_dim]
        """
        # Flatten actions
        actions_flat = actions.flatten(1)  # [B, chunk_size * action_dim]

        # Flatten context
        context_flat = context.squeeze(1)  # [B, hidden_dim]

        # Concatenate
        cvae_input = torch.cat([context_flat, actions_flat], dim=1)

        # Encode
        h = self.cvae_encoder(cvae_input)
        mu = self.cvae_mu(h)
        logvar = self.cvae_logvar(h)

        return mu, logvar

    def decode_actions(
        self,
        context: torch.Tensor,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        """
        CVAE decoder: generate action chunk from (observation, latent).

        Args:
            context: [B, 1, hidden_dim]
            latent: [B, latent_dim]

        Returns:
            actions: [B, chunk_size, action_dim]
        """
        batch_size = context.shape[0]

        # Project latent to hidden_dim
        latent_proj = self.latent_projection(latent)  # [B, hidden_dim]
        latent_proj = latent_proj.unsqueeze(1)  # [B, 1, hidden_dim]

        # Add latent information to context
        memory = context + latent_proj  # [B, 1, hidden_dim]

        # Prepare action queries
        queries = self.action_queries.unsqueeze(0).expand(
            batch_size, -1, -1
        )  # [B, chunk_size, hidden_dim]

        # Decode with transformer
        decoded = self.transformer_decoder(
            queries, memory
        )  # [B, chunk_size, hidden_dim]

        # Project to action space
        actions = self.action_head(decoded)  # [B, chunk_size, action_dim]

        return actions

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: sample from N(mu, var).

        Args:
            mu: [B, latent_dim]
            logvar: [B, latent_dim]

        Returns:
            z: [B, latent_dim]
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        images: torch.Tensor,
        states: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Training mode (actions provided):
            - Use CVAE encoder to get latent distribution
            - Sample latent
            - Decode to get predicted actions
            - Return predictions + KL divergence

        Inference mode (actions=None):
            - Sample latent from prior N(0, 1)
            - Decode to get predicted actions
            - Return predictions only

        Args:
            images: [B, 3, H, W]
            states: [B, state_dim]
            actions: [B, chunk_size, action_dim] (optional, for training)

        Returns:
            Dictionary with:
                - 'actions': [B, chunk_size, action_dim]
                - 'mu': [B, latent_dim] (training only)
                - 'logvar': [B, latent_dim] (training only)
        """
        batch_size = images.shape[0]

        # Encode observation
        context = self.encode_observation(images, states)

        if actions is not None:
            # Training mode: use CVAE encoder
            mu, logvar = self.encode_actions(context, actions)
            latent = self.reparameterize(mu, logvar)

            # Decode
            pred_actions = self.decode_actions(context, latent)

            return {
                "actions": pred_actions,
                "mu": mu,
                "logvar": logvar,
            }
        else:
            # Inference mode: sample from prior
            latent = torch.randn(batch_size, self.latent_dim, device=images.device)

            # Decode
            pred_actions = self.decode_actions(context, latent)

            return {
                "actions": pred_actions,
            }

    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        target_actions: torch.Tensor,
        kl_weight: float = 10.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute ACT loss (reconstruction + KL divergence).

        Args:
            predictions: Output from forward() in training mode
            target_actions: [B, chunk_size, action_dim]
            kl_weight: Weight for KL divergence term

        Returns:
            Dictionary with:
                - 'total_loss': scalar
                - 'recon_loss': scalar
                - 'kl_loss': scalar
        """
        pred_actions = predictions["actions"]
        mu = predictions["mu"]
        logvar = predictions["logvar"]

        # Reconstruction loss (L2)
        recon_loss = F.mse_loss(pred_actions, target_actions)

        # KL divergence: KL(q(z|x,a) || p(z))
        # p(z) = N(0, 1)
        # KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss / mu.shape[0]  # Average over batch

        # Total loss
        total_loss = recon_loss + kl_weight * kl_loss

        return {
            "total_loss": total_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
        }


class TemporalEnsemble:
    """
    Temporal ensemble for smoother action execution.

    Maintains a queue of predicted action chunks and blends them
    for smoother execution.
    """

    def __init__(self, chunk_size: int, action_dim: int, num_queries: int = 10):
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.num_queries = num_queries
        self.action_queue = []

    def update(self, new_actions: np.ndarray):
        """
        Add new action chunk to queue.

        Args:
            new_actions: [chunk_size, action_dim]
        """
        self.action_queue.append(new_actions)
        if len(self.action_queue) > self.num_queries:
            self.action_queue.pop(0)

    def get_action(self, timestep: int) -> np.ndarray:
        """
        Get action for current timestep using temporal ensemble.

        Args:
            timestep: Current timestep

        Returns:
            action: [action_dim]
        """
        if len(self.action_queue) == 0:
            raise ValueError("Action queue is empty")

        # Collect all predictions for this timestep
        actions_for_timestep = []
        for i, chunk in enumerate(self.action_queue):
            # Chunk i was predicted i steps ago
            # So its prediction for current timestep is chunk[i]
            if i < len(chunk):
                actions_for_timestep.append(chunk[i])

        if len(actions_for_timestep) == 0:
            # Use last action from most recent chunk
            return self.action_queue[-1][0]

        # Average all predictions
        action = np.mean(actions_for_timestep, axis=0)
        return action

    def reset(self):
        """Clear action queue."""
        self.action_queue = []
