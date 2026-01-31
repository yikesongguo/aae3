import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Optional, Dict


class ScAAE_Dataset(Dataset):
    """
    PyTorch Dataset for scAAE training and inference.
    
    Supports both Reference (with prior coordinates) and Query (without prior) modes.
    """
    
    def __init__(
        self,
        expression_matrix: np.ndarray,
        prior_coords: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None
    ):
        """
        Args:
            expression_matrix: Gene expression data (n_cells, n_genes)
            prior_coords: UMAP coordinates (n_cells, 2) - only for Reference
            labels: Cell type labels (n_cells,) - optional for supervised learning
        """
        self.expression_matrix = torch.FloatTensor(expression_matrix)
        
        if prior_coords is not None:
            self.prior_coords = torch.FloatTensor(prior_coords)
        else:
            self.prior_coords = None
        
        if labels is not None:
            self.labels = torch.LongTensor(labels)
        else:
            self.labels = None

        assert len(self.expression_matrix) > 0, "Expression matrix is empty"
        
        if self.prior_coords is not None:
            assert len(self.expression_matrix) == len(self.prior_coords), \
                "Expression and prior coordinates must have same length"
        
        if self.labels is not None:
            assert len(self.expression_matrix) == len(self.labels), \
                "Expression and labels must have same length"
    
    def __len__(self) -> int:
        return len(self.expression_matrix)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns:
            Dictionary with keys:
                - 'x': expression tensor
                - 'z_prior': prior coordinates (or dummy tensor if None)
                - 'label': cell type label (or -1 if None)
                - 'idx': cell index
        """
        item = {
            'x': self.expression_matrix[idx],
            'idx': torch.tensor(idx, dtype=torch.long)
        }
        
        if self.prior_coords is not None:
            item['z_prior'] = self.prior_coords[idx]
        else:
            item['z_prior'] = torch.zeros(2, dtype=torch.float32)
        
        if self.labels is not None:
            item['label'] = self.labels[idx]
        else:
            item['label'] = torch.tensor(-1, dtype=torch.long)
        
        return item


class ReferenceLatentPool:
    """
    Memory-efficient storage and sampling of reference latent codes.
    Used in Phase 2 training as 'real samples' for the Critic.
    """
    
    def __init__(self, latent_pool: np.ndarray):
        """
        Args:
            latent_pool: Reference latent codes (n_ref_cells, latent_dim)
        """
        self.latent_pool = torch.FloatTensor(latent_pool)
        self.n_samples = len(self.latent_pool)
    
    def sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Randomly sample a batch from the pool.
        
        Args:
            batch_size: Number of samples to draw
            device: Target device (cuda/cpu)
        
        Returns:
            Sampled latent codes (batch_size, latent_dim)
        """
        indices = torch.randint(0, self.n_samples, (batch_size,))
        samples = self.latent_pool[indices].to(device)
        return samples
    
    def to(self, device: torch.device):
        """Move the entire pool to device (use cautiously with large pools)."""
        self.latent_pool = self.latent_pool.to(device)
        return self
