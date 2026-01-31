#!/usr/bin/env python3
"""
修复坐标系对齐问题并重新评估投射质量
"""

import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import os

MODEL_DIR = "checkpoints/pbmc68k_reference"
OUTPUT_DIR = "results/pbmc68k_to_10k"

print("=" * 80)
print("修复坐标系对齐问题")
print("=" * 80)

# 1. 加载数据
print("\n[1/4] 加载数据...")
adata_ref = sc.read_h5ad(f"{MODEL_DIR}/pbmc68k_reference_with_aae.h5ad")
adata_query_projected = sc.read_h5ad(f"{OUTPUT_DIR}/pbmc10k_query_projected.h5ad")
adata_query_original = sc.read_h5ad("data/raw/pbmc10k_annotated_final.h5ad")

print(f"  Reference: {adata_ref.n_obs} cells")
print(f"  Query (projected): {adata_query_projected.n_obs} cells")
print(f"  Query (original): {adata_query_original.n_obs} cells")

# 2. 使用 ingest 对齐 Query 的真实 UMAP 到 Reference 坐标系
print("\n[2/4] 使用 ingest 对齐 Query 的 UMAP 到 Reference 坐标系...")

# 准备 Query 数据（需要与 Reference 完全相同的基因）
adata_query_for_ingest = adata_query_original.copy()

# 必须使用 Reference 的基因列表（顺序也要一致）
ref_genes = adata_ref.var_names.tolist()
print(f"  Reference 基因数: {len(ref_genes)}")

# 只保留 Reference 的基因，并按相同顺序排列
adata_query_for_ingest = adata_query_for_ingest[:, ref_genes].copy()
print(f"  Query 对齐后基因数: {adata_query_for_ingest.n_vars}")

# 使用 ingest 将 Query 映射到 Reference 的 UMAP 空间
print("  执行 ingest...")
sc.tl.ingest(adata_query_for_ingest, adata_ref, obs=None)

Y_query_aligned = adata_query_for_ingest.obsm['X_umap']
print(f"  对齐后 Query UMAP 范围: X=[{Y_query_aligned[:, 0].min():.2f}, {Y_query_aligned[:, 0].max():.2f}], Y=[{Y_query_aligned[:, 1].min():.2f}, {Y_query_aligned[:, 1].max():.2f}]")

# 3. 重新评估投射质量
print("\n[3/4] 重新评估投射质量...")
Z_query_pred = adata_query_projected.obsm['X_umap_projected']

mse = np.mean((Z_query_pred - Y_query_aligned)**2)
corr_x = pearsonr(Z_query_pred[:, 0], Y_query_aligned[:, 0])[0]
corr_y = pearsonr(Z_query_pred[:, 1], Y_query_aligned[:, 1])[0]

print(f"  MSE: {mse:.4f}")
print(f"  相关性 X: {corr_x:.4f}")
print(f"  相关性 Y: {corr_y:.4f}")

if mse < 10.0 and corr_x > 0.85 and corr_y > 0.85:
    print(f"  ✅✅ 优秀！跨平台投射成功")
elif mse < 50.0 and corr_x > 0.70 and corr_y > 0.70:
    print(f"  ✅ 良好！投射质量可接受")
else:
    print(f"  ⚠️  投射质量一般")

# 4. 生成修正后的可视化
print("\n[4/4] 生成修正后的可视化...")

fig, axes = plt.subplots(2, 2, figsize=(16, 16))

# 1. Reference Ground Truth
axes[0, 0].scatter(adata_ref.obsm['X_umap'][:, 0], adata_ref.obsm['X_umap'][:, 1],
                  c='lightgray', s=1, alpha=0.3)
axes[0, 0].set_title('Reference 68k: Ground Truth UMAP')
axes[0, 0].set_xlabel('UMAP 1')
axes[0, 0].set_ylabel('UMAP 2')
axes[0, 0].grid(True, alpha=0.3)

# 2. Query 对齐后的参考 UMAP
axes[0, 1].scatter(Y_query_aligned[:, 0], Y_query_aligned[:, 1],
                  c='green', s=10, alpha=0.5)
axes[0, 1].set_title('Query 10k: Aligned Reference UMAP (via ingest)')
axes[0, 1].set_xlabel('UMAP 1')
axes[0, 1].set_ylabel('UMAP 2')
axes[0, 1].grid(True, alpha=0.3)

# 3. Query AAE 投射结果
axes[1, 0].scatter(Z_query_pred[:, 0], Z_query_pred[:, 1],
                  c='red', s=10, alpha=0.5)
axes[1, 0].set_title('Query 10k: AAE Projection')
axes[1, 0].set_xlabel('UMAP 1')
axes[1, 0].set_ylabel('UMAP 2')
axes[1, 0].grid(True, alpha=0.3)

# 4. 关键对比：AAE vs Aligned Reference
axes[1, 1].scatter(Y_query_aligned[:, 0], Y_query_aligned[:, 1],
                  c='green', s=10, alpha=0.3, label='Aligned Reference')
axes[1, 1].scatter(Z_query_pred[:, 0], Z_query_pred[:, 1],
                  c='red', s=10, alpha=0.3, label='AAE Projection')
axes[1, 1].set_title(f'Query: AAE vs Reference (MSE={mse:.2f}, Corr=({corr_x:.2f}, {corr_y:.2f}))')
axes[1, 1].set_xlabel('UMAP 1')
axes[1, 1].set_ylabel('UMAP 2')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
fig_path = f"{OUTPUT_DIR}/fixed_projection_comparison.png"
plt.savefig(fig_path, dpi=150, bbox_inches='tight')
print(f"  ✅ 修正后的可视化已保存: {fig_path}")

# 保存对齐后的参考 UMAP
adata_query_projected.obsm['X_umap_aligned_reference'] = Y_query_aligned
adata_query_projected.write_h5ad(f"{OUTPUT_DIR}/pbmc10k_query_projected_fixed.h5ad")
print(f"  ✅ 修正后的数据已保存")

print("\n" + "=" * 80)
print("修复完成！")
print("=" * 80)
