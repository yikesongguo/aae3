"""
Supervised High-Dimensional AAE Architecture
Based on youhua.md optimization strategy
"""

import torch
import torch.nn as nn
from typing import Optional


class Encoder(nn.Module):
    """
    Encoder with Split Latent Space:
    - First 2 dims: UMAP coordinates (no GMM constraint)
    - Last 14 dims: Biological features (with GMM constraint)
    """
    
    def __init__(self, input_dim: int = 2000, latent_dim: int = 16):
        super(Encoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, latent_dim)
        )
    
    def forward(self, x: torch.Tensor):
        """
        Args:
            x: Gene expression (batch_size, input_dim)
        
        Returns:
            z_umap: 2D UMAP coordinates (batch_size, 2)
            z_style: 14D biological features (batch_size, 14)
        """
        z = self.encoder(x)
        z_umap = z[:, :2]  # First 2 dims for UMAP
        z_style = z[:, 2:]  # Last 14 dims for biological features
        return z_umap, z_style


class Decoder(nn.Module):
    """
    Reconstructs gene expression from split latent space.
    Concatenates z_umap and z_style before decoding.
    """
    
    def __init__(self, latent_dim: int = 16, output_dim: int = 2000):
        super(Decoder, self).__init__()
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, output_dim)
        )
    
    def forward(self, z_umap: torch.Tensor, z_style: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_umap: 2D UMAP coordinates (batch_size, 2)
            z_style: 14D biological features (batch_size, 14)
        
        Returns:
            x_recon: Reconstructed gene expression (batch_size, output_dim)
        """
        z = torch.cat([z_umap, z_style], dim=1)  # Concatenate to 16D
        return self.decoder(z)


class Discriminator(nn.Module):
    """
    Discriminator for 14D biological features (z_style only).
    Does NOT judge UMAP coordinates - allows them to be free.
    """
    
    def __init__(self, latent_dim: int = 14):
        super(Discriminator, self).__init__()
        
        self.discriminator = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, z_style: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_style: 14D biological features (batch_size, 14)
        
        Returns:
            prob: Probability of being real (batch_size, 1)
        """
        return self.discriminator(z_style)


def count_parameters(model):
    """Count trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def weights_init(m):
    """Initialize weights with orthogonal initialization for stable training"""
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
