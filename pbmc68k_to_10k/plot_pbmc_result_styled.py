#!/usr/bin/env python3
"""
生成 Pancreas 风格的 PBMC 68k→10k 投射结果图
"""

import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

MODEL_DIR = "checkpoints/pbmc68k_reference"
OUTPUT_DIR = "results/pbmc68k_to_10k"

print("=" * 80)
print("生成 Pancreas 风格的 PBMC 投射结果图")
print("=" * 80)

# 加载数据
print("\n加载数据...")
adata_ref = sc.read_h5ad(f"{MODEL_DIR}/pbmc68k_reference_with_aae.h5ad")
adata_query = sc.read_h5ad(f"{OUTPUT_DIR}/pbmc10k_query_projected_fixed.h5ad")

print(f"  Reference: {adata_ref.n_obs} cells")
print(f"  Query: {adata_query.n_obs} cells")

# 为 Query 添加聚类（用于着色）
print("\n为 Query 计算 Leiden 聚类...")
if 'leiden' not in adata_query.obs:
    # 使用投射后的坐标计算邻居和聚类
    adata_query_temp = adata_query.copy()
    adata_query_temp.obsm['X_pca'] = adata_query.obsm['X_umap_projected']  # 用投射坐标
    sc.pp.neighbors(adata_query_temp, use_rep='X_pca', n_neighbors=15)
    sc.tl.leiden(adata_query_temp, resolution=0.5)
    adata_query.obs['leiden'] = adata_query_temp.obs['leiden']

print(f"  Query Leiden 聚类数: {adata_query.obs['leiden'].nunique()}")

# 提取数据
Y_ref_true = adata_ref.obsm['X_umap']
Z_ref_pred = adata_ref.obsm['X_aae']
Y_query_aligned = adata_query.obsm['X_umap_aligned_reference']
Z_query_pred = adata_query.obsm['X_umap_projected']

# 计算指标
ref_mse = np.mean((Z_ref_pred - Y_ref_true)**2)
ref_corr_x = pearsonr(Z_ref_pred[:, 0], Y_ref_true[:, 0])[0]
ref_corr_y = pearsonr(Z_ref_pred[:, 1], Y_ref_true[:, 1])[0]

query_mse = np.mean((Z_query_pred - Y_query_aligned)**2)
query_corr_x = pearsonr(Z_query_pred[:, 0], Y_query_aligned[:, 0])[0]
query_corr_y = pearsonr(Z_query_pred[:, 1], Y_query_aligned[:, 1])[0]

print(f"\nReference 指标: MSE={ref_mse:.2f}, Corr=({ref_corr_x:.2f}, {ref_corr_y:.2f})")
print(f"Query 指标: MSE={query_mse:.2f}, Corr=({query_corr_x:.2f}, {query_corr_y:.2f})")

# ==========================================
# 生成 2x3 布局图
# ==========================================
print("\n生成可视化...")

fig, axes = plt.subplots(2, 3, figsize=(21, 14))

# 获取颜色映射
ref_clusters = adata_ref.obs['leiden'].astype('category')
query_clusters = adata_query.obs['leiden'].astype('category')

# 为 Reference 和 Query 使用一致的颜色方案
n_ref_clusters = ref_clusters.nunique()
n_query_clusters = query_clusters.nunique()

# 使用 scanpy 的默认颜色
ref_colors = plt.cm.tab20(np.linspace(0, 1, n_ref_clusters))
query_colors = plt.cm.tab20(np.linspace(0, 1, n_query_clusters))

# ==========================================
# 第一行：Reference (Train)
# ==========================================

# 1. Reference Ground Truth UMAP
ax = axes[0, 0]
for i, cluster in enumerate(ref_clusters.cat.categories):
    mask = ref_clusters == cluster
    ax.scatter(Y_ref_true[mask, 0], Y_ref_true[mask, 1],
              c=[ref_colors[i]], s=5, alpha=0.7, label=cluster)
ax.set_title('Train: Ground Truth UMAP', fontsize=14, fontweight='bold')
ax.set_xlabel('X_umap1')
ax.set_ylabel('X_umap2')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, markerscale=2)
ax.grid(True, alpha=0.2)

# 2. Reference AAE Prediction
ax = axes[0, 1]
for i, cluster in enumerate(ref_clusters.cat.categories):
    mask = ref_clusters == cluster
    ax.scatter(Z_ref_pred[mask, 0], Z_ref_pred[mask, 1],
              c=[ref_colors[i]], s=5, alpha=0.7, label=cluster)
ax.set_title('Train: AAE Prediction', fontsize=14, fontweight='bold')
ax.set_xlabel('X_aae1')
ax.set_ylabel('X_aae2')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, markerscale=2)
ax.grid(True, alpha=0.2)

# 3. Reference Overlay
ax = axes[0, 2]
ax.scatter(Y_ref_true[:, 0], Y_ref_true[:, 1],
          c='lightgray', s=3, alpha=0.3, label='Ground Truth')
ax.scatter(Z_ref_pred[:, 0], Z_ref_pred[:, 1],
          c='blue', s=3, alpha=0.5, label='AAE Prediction')
ax.set_title(f'Train: Overlay (MSE={ref_mse:.2f}, Corr=({ref_corr_x:.2f}, {ref_corr_y:.2f}))',
            fontsize=14, fontweight='bold')
ax.set_xlabel('UMAP/AAE 1')
ax.set_ylabel('UMAP/AAE 2')
ax.legend(fontsize=10, markerscale=3)
ax.grid(True, alpha=0.2)

# ==========================================
# 第二行：Query (Test - Zero-shot)
# ==========================================

# 4. Query Reference UMAP (aligned)
ax = axes[1, 0]
for i, cluster in enumerate(query_clusters.cat.categories):
    mask = query_clusters == cluster
    ax.scatter(Y_query_aligned[mask, 0], Y_query_aligned[mask, 1],
              c=[query_colors[i]], s=15, alpha=0.7, label=cluster)
ax.set_title('Test: Reference UMAP', fontsize=14, fontweight='bold')
ax.set_xlabel('X_umap1')
ax.set_ylabel('X_umap2')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, markerscale=2)
ax.grid(True, alpha=0.2)

# 5. Query AAE Projection (Zero-shot)
ax = axes[1, 1]
for i, cluster in enumerate(query_clusters.cat.categories):
    mask = query_clusters == cluster
    ax.scatter(Z_query_pred[mask, 0], Z_query_pred[mask, 1],
              c=[query_colors[i]], s=15, alpha=0.7, label=cluster)
ax.set_title('Test: AAE Projection (Zero-shot)', fontsize=14, fontweight='bold')
ax.set_xlabel('X_aae1')
ax.set_ylabel('X_aae2')
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, markerscale=2)
ax.grid(True, alpha=0.2)

# 6. Query Overlay
ax = axes[1, 2]
ax.scatter(Y_query_aligned[:, 0], Y_query_aligned[:, 1],
          c='lightgray', s=10, alpha=0.3, label='Reference')
ax.scatter(Z_query_pred[:, 0], Z_query_pred[:, 1],
          c='red', s=10, alpha=0.5, label='AAE Projection')
ax.set_title(f'Test: Overlay (MSE={query_mse:.2f}, Corr=({query_corr_x:.2f}, {query_corr_y:.2f}))',
            fontsize=14, fontweight='bold')
ax.set_xlabel('UMAP/AAE 1')
ax.set_ylabel('UMAP/AAE 2')
ax.legend(fontsize=10, markerscale=3)
ax.grid(True, alpha=0.2)

# 总标题
fig.suptitle('PBMC 68k (Reference) → 10k (Query) Cross-Platform Projection\n'
             'Target-Distribution AAE with Zero-shot Learning',
             fontsize=18, fontweight='bold', y=0.995)

plt.tight_layout(rect=[0, 0, 1, 0.99])

# 保存
output_path = f"{OUTPUT_DIR}/pbmc_aae_result.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n✅ 结果图已保存: {output_path}")

print("\n" + "=" * 80)
print("完成！")
print("=" * 80)
