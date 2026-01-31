#!/usr/bin/env python3
"""
诊断脚本：检查 10k 和 68k 数据的质量和兼容性
在训练前必须运行此脚本，确保数据可用
"""

import scanpy as sc
import numpy as np
import pandas as pd
from scipy.sparse import issparse

print("=" * 80)
print("数据质量诊断：10k vs 68k")
print("=" * 80)

# 1. 加载原始数据
print("\n[1] 加载原始数据...")
adata_10k = sc.read_h5ad("data/raw/pbmc10k_annotated_final.h5ad")
adata_68k = sc.read_10x_mtx("data/filtered_matrices_mex/hg19/", var_names='gene_symbols', cache=True)

print(f"\n10k 数据:")
print(f"  细胞数: {adata_10k.n_obs}")
print(f"  基因数: {adata_10k.n_vars}")
print(f"  是否有 UMAP: {'X_umap' in adata_10k.obsm}")
print(f"  是否有细胞类型: {'celltype' in adata_10k.obs}")
print(f"  数据类型: {type(adata_10k.X)}")

if 'celltype' in adata_10k.obs:
    print(f"\n  细胞类型分布:")
    print(adata_10k.obs['celltype'].value_counts())

if 'X_umap' in adata_10k.obsm:
    umap_10k = adata_10k.obsm['X_umap']
    print(f"\n  原始 UMAP 范围:")
    print(f"    X: [{umap_10k[:, 0].min():.2f}, {umap_10k[:, 0].max():.2f}]")
    print(f"    Y: [{umap_10k[:, 1].min():.2f}, {umap_10k[:, 1].max():.2f}]")

print(f"\n68k 数据:")
print(f"  细胞数: {adata_68k.n_obs}")
print(f"  基因数: {adata_68k.n_vars}")
print(f"  数据类型: {type(adata_68k.X)}")

# 2. 检查基因重叠
print("\n[2] 检查基因重叠...")
genes_10k = set(adata_10k.var_names)
genes_68k = set(adata_68k.var_names)
genes_common = genes_10k & genes_68k

print(f"  10k 基因数: {len(genes_10k)}")
print(f"  68k 基因数: {len(genes_68k)}")
print(f"  共同基因数: {len(genes_common)}")
print(f"  重叠率 (对 10k): {len(genes_common)/len(genes_10k)*100:.1f}%")
print(f"  重叠率 (对 68k): {len(genes_common)/len(genes_68k)*100:.1f}%")

if len(genes_common) < 1000:
    print(f"  ⚠️  警告：共同基因数太少！")
else:
    print(f"  ✅ 共同基因数充足")

# 3. 检查数据质量
print("\n[3] 检查数据质量...")

# 10k 数据质量
if issparse(adata_10k.X):
    X_10k = adata_10k.X.toarray()
else:
    X_10k = adata_10k.X

print(f"\n10k 数据质量:")
print(f"  数据范围: [{X_10k.min():.2f}, {X_10k.max():.2f}]")
print(f"  是否有 NaN: {np.isnan(X_10k).any()}")
print(f"  是否有 Inf: {np.isinf(X_10k).any()}")
print(f"  零值比例: {(X_10k == 0).sum() / X_10k.size * 100:.1f}%")

# 68k 数据质量
if issparse(adata_68k.X):
    X_68k = adata_68k.X.toarray()
else:
    X_68k = adata_68k.X

print(f"\n68k 数据质量:")
print(f"  数据范围: [{X_68k.min():.2f}, {X_68k.max():.2f}]")
print(f"  是否有 NaN: {np.isnan(X_68k).any()}")
print(f"  是否有 Inf: {np.isinf(X_68k).any()}")
print(f"  零值比例: {(X_68k == 0).sum() / X_68k.size * 100:.1f}%")

# 4. 关键诊断：10k 是否适合做 Reference
print("\n[4] 关键诊断：10k 是否适合做 Reference？")

print(f"\n  细胞数量对比:")
print(f"    10k: {adata_10k.n_obs:,} cells")
print(f"    68k: {adata_68k.n_obs:,} cells")
print(f"    比例: 1:{adata_68k.n_obs/adata_10k.n_obs:.1f}")

if adata_10k.n_obs < 5000:
    print(f"  ⚠️  警告：10k 细胞数太少，可能无法充分学习 UMAP 分布")
elif adata_10k.n_obs < 10000:
    print(f"  ⚠️  注意：10k 细胞数偏少，建议增加训练 epoch")
else:
    print(f"  ✅ 10k 细胞数充足")

# 5. 建议
print("\n[5] 建议:")

if 'X_umap' in adata_10k.obsm:
    print("  ✅ 10k 已有预计算的 UMAP，应该直接使用而不是重新计算")
    print("  ⚠️  当前脚本重新计算了 UMAP，这可能导致结果不一致")
else:
    print("  ⚠️  10k 没有预计算的 UMAP，需要重新计算")

if len(genes_common) >= 1500:
    print("  ✅ 共同基因数充足，可以进行投射")
else:
    print("  ⚠️  共同基因数不足，可能影响投射质量")

if adata_10k.n_obs >= 8000:
    print("  ✅ 10k 细胞数充足，可以作为 Reference")
else:
    print("  ⚠️  10k 细胞数偏少，建议:")
    print("     - 增加训练 epoch 到 200-300")
    print("     - 减小 batch size 到 128-256")
    print("     - 增加 projection loss 权重到 20.0")

print("\n" + "=" * 80)
print("诊断完成！")
print("=" * 80)
