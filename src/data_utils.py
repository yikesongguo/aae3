import numpy as np
import scanpy as sc
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle
from pathlib import Path
from typing import Tuple, Optional, List

def process_reference(
    dataset_name_or_path: str,
    label_column: Optional[str] = None,
    save_dir: Optional[str] = None
) -> Tuple[sc.AnnData, List[str], np.ndarray, np.ndarray, np.ndarray, StandardScaler, Optional[np.ndarray], Optional[dict]]:
    """
    Load and process reference dataset in read-only mode.
    No HVG calculation, no UMAP recomputation - trust the reference.
    
    Args:
        dataset_name_or_path: Path to .h5ad file
        label_column: Column name for cell type labels
        save_dir: Directory to save reference statistics
        
    Returns:
        adata, gene_list, mean, std, z_prior, prior_scaler, labels, label_dict
    """
    print(f"[1/5] Loading reference dataset from: {dataset_name_or_path}")
    adata = sc.read_h5ad(dataset_name_or_path)
    print(f"    Loaded: {adata.shape[0]} cells × {adata.shape[1]} genes")
    
    # Critical validation: UMAP must exist
    print("[2/5] Validating reference data...")
    if 'X_umap' not in adata.obsm:
        raise ValueError(
            "Reference data MUST contain pre-computed UMAP coordinates in adata.obsm['X_umap']. "
            "This is required for the AAE projection head training."
        )
    print(f"    ✓ Found X_umap: {adata.obsm['X_umap'].shape}")
    
    # Convert to dense if sparse
    print("[3/5] Preprocessing expression matrix...")
    if hasattr(adata.X, 'toarray'):
        X = adata.X.toarray()
    else:
        X = adata.X.copy()
    
    # Apply log1p if data is raw counts
    if np.max(X) > 20:
        print("    Applying log1p transformation...")
        X = np.log1p(X)
    
    # Z-score normalization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Clip extreme values to prevent numerical issues from low-variance genes
    # This is critical for stable training
    X_scaled = np.clip(X_scaled, -10, 10)
    adata.X = X_scaled
    
    # Extract gene list
    gene_list = adata.var_names.tolist()
    print(f"    Gene list: {len(gene_list)} genes")
    
    # Extract statistics
    mean = scaler.mean_
    std = scaler.scale_
    
    print(f"    ✓ Scaled data range: [{X_scaled.min():.2f}, {X_scaled.max():.2f}] (clipped to [-10, 10])")
    
    # Extract UMAP prior (scale by 10 for better training)
    # CRITICAL: This 10x scaling must be reversed during inference!
    # Formula: z_prior = (raw - mean) / std * 10.0
    # Inverse: raw = (z_prior / 10.0) * std + mean
    print("[4/5] Preparing UMAP prior...")
    z_prior_raw = adata.obsm['X_umap']
    prior_scaler = StandardScaler()
    z_prior_norm = prior_scaler.fit_transform(z_prior_raw)
    z_prior = z_prior_norm * 10.0
    print(f"    UMAP scaled by 10x: range [{z_prior.min():.2f}, {z_prior.max():.2f}]")
    
    # Extract labels
    print("[5/5] Extracting labels...")
    if label_column is None:
        for candidate in ['celltype.l2', 'celltype.l1', 'cell_type', 'louvain']:
            if candidate in adata.obs.columns:
                label_column = candidate
                break
    
    if label_column is None or label_column not in adata.obs.columns:
        raise ValueError(f"Label column '{label_column}' not found in adata.obs")
    
    from sklearn.preprocessing import LabelEncoder
    labels_str = adata.obs[label_column].values
    le = LabelEncoder()
    labels_int = le.fit_transform(labels_str)
    labels_tensor = labels_int.astype(np.int64)
    label_dict = {i: label for i, label in enumerate(le.classes_)}
    print(f"    Found {len(label_dict)} unique cell types")
    print(f"    Label encoder: {label_dict}")
    
    # Save reference statistics
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        with open(save_dir / 'ref_gene_list.pkl', 'wb') as f:
            pickle.dump(gene_list, f)
        np.save(save_dir / 'ref_mean.npy', mean)
        np.save(save_dir / 'ref_std.npy', std)
        with open(save_dir / 'ref_label_dict.pkl', 'wb') as f:
            pickle.dump(label_dict, f)
        
        print(f"    Saved reference statistics to: {save_dir}")
    
    return adata, gene_list, mean, std, z_prior, prior_scaler, labels_tensor, label_dict


def process_query(
    path: str,
    ref_genes: List[str],
    ref_mean: np.ndarray,
    ref_std: np.ndarray,
    label_column: Optional[str] = None
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Process query data with zero-padding alignment to reference.
    
    Args:
        path: Path to query .h5ad file
        ref_genes: List of reference gene names
        ref_mean: Reference mean for normalization
        ref_std: Reference std for normalization
        label_column: Column name for labels (optional)
        
    Returns:
        X_aligned_scaled, query_labels (or None)
    """
    print(f"[Query Processing] Loading query data from: {path}")
    adata_query = sc.read_h5ad(path)
    n_cells = adata_query.shape[0]
    print(f"    Query shape: {n_cells} cells × {adata_query.shape[1]} genes")
    
    # Convert to dense
    if hasattr(adata_query.X, 'toarray'):
        X_query = adata_query.X.toarray()
    else:
        X_query = adata_query.X.copy()
    
    # Apply log1p if needed
    if np.max(X_query) > 20:
        print("    Applying log1p transformation...")
        X_query = np.log1p(X_query)
    
    # Zero-padding alignment
    print(f"    Aligning to {len(ref_genes)} reference genes...")
    query_genes = adata_query.var_names.tolist()
    
    # Create zero matrix
    X_aligned = np.zeros((n_cells, len(ref_genes)), dtype=np.float32)
    
    # Fill in existing genes
    matched_count = 0
    for i, ref_gene in enumerate(ref_genes):
        if ref_gene in query_genes:
            query_idx = query_genes.index(ref_gene)
            X_aligned[:, i] = X_query[:, query_idx]
            matched_count += 1
    
    match_rate = matched_count / len(ref_genes)
    print(f"    Matched {matched_count}/{len(ref_genes)} genes ({match_rate:.1%})")
    
    if match_rate < 0.7:
        print("    ⚠️  WARNING: Gene match rate < 70%. Results may be unreliable.")
    
    # Normalize using reference statistics
    print("    Normalizing with reference mean/std...")
    X_aligned_scaled = (X_aligned - ref_mean) / ref_std
    
    # CRITICAL: Apply the same clipping as in training to ensure consistency
    X_aligned_scaled = np.clip(X_aligned_scaled, -10, 10)
    print(f"    ✓ Normalized and clipped to [-10, 10]: range [{X_aligned_scaled.min():.2f}, {X_aligned_scaled.max():.2f}]")
    
    # Extract labels if available
    query_labels = None
    if label_column and label_column in adata_query.obs.columns:
        query_labels = adata_query.obs[label_column].values
        print(f"    Extracted query labels from column: {label_column}")
    
    return X_aligned_scaled, query_labels


def load_reference_stats(checkpoint_dir: str) -> Tuple[List[str], np.ndarray, np.ndarray, dict]:
    """
    Load saved reference statistics.
    
    Args:
        checkpoint_dir: Directory containing saved statistics
        
    Returns:
        gene_list, mean, std, label_dict
    """
    checkpoint_dir = Path(checkpoint_dir)
    
    with open(checkpoint_dir / 'ref_gene_list.pkl', 'rb') as f:
        gene_list = pickle.load(f)
    
    mean = np.load(checkpoint_dir / 'ref_mean.npy')
    std = np.load(checkpoint_dir / 'ref_std.npy')
    
    with open(checkpoint_dir / 'ref_label_dict.pkl', 'rb') as f:
        label_dict = pickle.load(f)
    
    print(f"Loaded reference statistics:")
    print(f"  - Genes: {len(gene_list)}")
    print(f"  - Cell types: {len(label_dict)}")
    
    return gene_list, mean, std, label_dict
