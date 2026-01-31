#!/usr/bin/env python3
"""
诊断：为什么单核细胞投射到 NK 细胞区域？
"""

import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cdist

MODEL_DIR = "checkpoints/pbmc68k_reference"
OUTPUT_DIR = "results/pbmc68k_to_10k"

print("=" * 80)
print("诊断：单核细胞 → NK 细胞区域的错配问题")
print("=" * 80)

# ==========================================
# [1] 加载数据
# ==========================================
print("\n[1/6] 加载数据...")
adata_ref = sc.read_h5ad(f"{MODEL_DIR}/pbmc68k_reference_with_aae.h5ad")
adata_query = sc.read_h5ad(f"{OUTPUT_DIR}/pbmc10k_query_projected_fixed.h5ad")

# 为 Query 计算 leiden 聚类（如果没有）
if 'leiden' not in adata_query.obs:
    print("  计算 Query 的 Leiden 聚类...")
    adata_query_temp = adata_query.copy()
    adata_query_temp.obsm['X_pca'] = adata_query.obsm['X_umap_projected']
    sc.pp.neighbors(adata_query_temp, use_rep='X_pca', n_neighbors=15)
    sc.tl.leiden(adata_query_temp, resolution=0.5)
    adata_query.obs['leiden'] = adata_query_temp.obs['leiden']

print(f"  Reference: {adata_ref.n_obs} cells")
print(f"  Query: {adata_query.n_obs} cells")

# ==========================================
# [2] 识别细胞类型
# ==========================================
print("\n[2/6] 识别细胞类型...")

marker_genes = {
    'CD4+ T cell': ['CD3D', 'CD3E', 'IL7R', 'CD4'],
    'CD8+ T cell': ['CD3D', 'CD3E', 'CD8A', 'CD8B'],
    'NK cell': ['GNLY', 'NKG7', 'NCAM1'],
    'B cell': ['MS4A1', 'CD79A', 'CD79B'],
    'Plasma cell': ['MZB1', 'JCHAIN', 'IGHG1'],
    'Mono CD14+': ['CD14', 'LYZ', 'S100A8'],
    'Mono FCGR3A+': ['FCGR3A', 'MS4A7', 'CDKN1C'],
    'Dendritic': ['FCER1A', 'CST3', 'CLEC10A'],
    'Megakaryocyte': ['PPBP', 'PF4']
}

all_markers = []
for genes in marker_genes.values():
    all_markers.extend(genes)
all_markers = list(set(all_markers))

ref_available = [g for g in all_markers if g in adata_ref.var_names]
query_available = [g for g in all_markers if g in adata_query.var_names]
common_markers = list(set(ref_available) & set(query_available))

def calculate_marker_expression(adata, markers):
    expr_dict = {}
    for cluster in sorted(adata.obs['leiden'].unique()):
        mask = adata.obs['leiden'] == cluster
        cluster_data = adata[mask]
        expr_dict[cluster] = {}
        for marker in markers:
            if marker in adata.var_names:
                expr = cluster_data[:, marker].X
                if hasattr(expr, 'toarray'):
                    expr = expr.toarray()
                expr_dict[cluster][marker] = float(np.mean(expr))
            else:
                expr_dict[cluster][marker] = 0.0
    return pd.DataFrame(expr_dict).T

ref_expr = calculate_marker_expression(adata_ref, common_markers)
query_expr = calculate_marker_expression(adata_query, common_markers)

def assign_cell_type(expr_df, marker_genes_dict):
    cell_type_scores = {}
    for cluster in expr_df.index:
        scores = {}
        for cell_type, genes in marker_genes_dict.items():
            available_genes = [g for g in genes if g in expr_df.columns]
            if available_genes:
                score = expr_df.loc[cluster, available_genes].mean()
                scores[cell_type] = score
            else:
                scores[cell_type] = 0.0
        best_type = max(scores, key=scores.get)
        cell_type_scores[cluster] = best_type
    return cell_type_scores

ref_types = assign_cell_type(ref_expr, marker_genes)
query_types = assign_cell_type(query_expr, marker_genes)

adata_ref.obs['cell_type'] = adata_ref.obs['leiden'].map(ref_types)
adata_query.obs['cell_type'] = adata_query.obs['leiden'].map(query_types)

print("  Reference 细胞类型分布:")
print(adata_ref.obs['cell_type'].value_counts())
print("\n  Query 细胞类型分布:")
print(adata_query.obs['cell_type'].value_counts())

# ==========================================
# [3] 定位问题：哪些单核细胞投射到了 NK 区域？
# ==========================================
print("\n[3/6] 定位问题细胞...")

Y_ref = adata_ref.obsm['X_umap']
Z_query = adata_query.obsm['X_umap_projected']

# 找出 Reference 中的 NK 细胞和单核细胞区域
ref_nk_mask = adata_ref.obs['cell_type'] == 'NK cell'
ref_mono_mask = (adata_ref.obs['cell_type'] == 'Mono CD14+') | (adata_ref.obs['cell_type'] == 'Mono FCGR3A+')

ref_nk_center = Y_ref[ref_nk_mask].mean(axis=0)
ref_mono_center = Y_ref[ref_mono_mask].mean(axis=0)

print(f"  Reference NK 中心: ({ref_nk_center[0]:.2f}, {ref_nk_center[1]:.2f})")
print(f"  Reference Monocyte 中心: ({ref_mono_center[0]:.2f}, {ref_mono_center[1]:.2f})")

# 找出 Query 中的单核细胞
query_mono_mask = (adata_query.obs['cell_type'] == 'Mono CD14+') | (adata_query.obs['cell_type'] == 'Mono FCGR3A+')
query_mono_coords = Z_query[query_mono_mask]

print(f"\n  Query 单核细胞数量: {query_mono_mask.sum()}")

# 计算每个 Query 单核细胞到 Reference NK/Mono 中心的距离
dist_to_nk = np.linalg.norm(query_mono_coords - ref_nk_center, axis=1)
dist_to_mono = np.linalg.norm(query_mono_coords - ref_mono_center, axis=1)

# 找出投射到 NK 区域的单核细胞（距离 NK 中心更近）
misplaced_mask = dist_to_nk < dist_to_mono
n_misplaced = misplaced_mask.sum()
misplaced_ratio = n_misplaced / len(dist_to_nk)

print(f"  投射到 NK 区域的单核细胞: {n_misplaced} / {len(dist_to_nk)} ({misplaced_ratio:.1%})")

# ==========================================
# [4] 分析原因：检查这些细胞的基因表达
# ==========================================
print("\n[4/6] 分析错配单核细胞的基因表达...")

# 获取错配单核细胞的索引
query_mono_indices = np.where(query_mono_mask)[0]
misplaced_indices = query_mono_indices[misplaced_mask]

if len(misplaced_indices) > 0:
    # 提取错配细胞的表达数据
    misplaced_cells = adata_query[misplaced_indices]
    
    # 检查关键 Marker 基因
    key_markers = {
        'Monocyte markers': ['CD14', 'LYZ', 'S100A8', 'FCGR3A'],
        'NK markers': ['GNLY', 'NKG7', 'NCAM1'],
        'T cell markers': ['CD3D', 'CD3E']
    }
    
    print("\n  错配单核细胞的 Marker 基因表达:")
    for category, genes in key_markers.items():
        available = [g for g in genes if g in adata_query.var_names]
        if available:
            expr = misplaced_cells[:, available].X
            if hasattr(expr, 'toarray'):
                expr = expr.toarray()
            mean_expr = expr.mean(axis=0)
            print(f"\n  {category}:")
            for i, gene in enumerate(available):
                print(f"    {gene}: {mean_expr[i]:.3f}")

# ==========================================
# [5] 检查 Reference 的问题
# ==========================================
print("\n[5/6] 检查 Reference 68k 的 NK/Monocyte 分布...")

# 检查 Reference 中 NK 和 Monocyte 的空间分布
ref_nk_coords = Y_ref[ref_nk_mask]
ref_mono_coords = Y_ref[ref_mono_mask]

# 计算两个群体的重叠程度
from scipy.spatial import ConvexHull

def calculate_overlap(coords1, coords2):
    """计算两个点云的重叠程度"""
    # 简单方法：计算最近邻距离
    from sklearn.neighbors import NearestNeighbors
    knn = NearestNeighbors(n_neighbors=1)
    knn.fit(coords2)
    distances, _ = knn.kneighbors(coords1)
    mean_dist = distances.mean()
    return mean_dist

overlap_nk_to_mono = calculate_overlap(ref_nk_coords, ref_mono_coords)
overlap_mono_to_nk = calculate_overlap(ref_mono_coords, ref_nk_coords)

print(f"  NK → Monocyte 平均距离: {overlap_nk_to_mono:.2f}")
print(f"  Monocyte → NK 平均距离: {overlap_mono_to_nk:.2f}")

# 检查是否有 Reference 聚类被错误标注
print("\n  Reference 各聚类的细胞类型:")
for cluster in sorted(adata_ref.obs['leiden'].unique()):
    mask = adata_ref.obs['leiden'] == cluster
    cell_type = ref_types[cluster]
    n_cells = mask.sum()
    print(f"    Cluster {cluster}: {cell_type} ({n_cells} cells)")

# ==========================================
# [6] 生成诊断可视化
# ==========================================
print("\n[6/6] 生成诊断可视化...")

fig = plt.figure(figsize=(24, 16))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. Reference UMAP：标注 NK 和 Monocyte
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(Y_ref[:, 0], Y_ref[:, 1], c='lightgray', s=1, alpha=0.3, label='Other')
ax1.scatter(Y_ref[ref_nk_mask, 0], Y_ref[ref_nk_mask, 1], c='red', s=5, alpha=0.6, label='NK cell')
ax1.scatter(Y_ref[ref_mono_mask, 0], Y_ref[ref_mono_mask, 1], c='green', s=5, alpha=0.6, label='Monocyte')
ax1.scatter(*ref_nk_center, c='darkred', s=200, marker='*', edgecolors='black', linewidth=2, label='NK center', zorder=10)
ax1.scatter(*ref_mono_center, c='darkgreen', s=200, marker='*', edgecolors='black', linewidth=2, label='Mono center', zorder=10)
ax1.set_title('Reference 68k: NK vs Monocyte Distribution', fontsize=14, fontweight='bold')
ax1.set_xlabel('UMAP 1')
ax1.set_ylabel('UMAP 2')
ax1.legend()
ax1.grid(True, alpha=0.2)

# 2. Query 投射：标注正确和错配的单核细胞
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(Y_ref[:, 0], Y_ref[:, 1], c='lightgray', s=1, alpha=0.2, label='Ref (background)')
correctly_placed_mask = ~misplaced_mask
if correctly_placed_mask.sum() > 0:
    correct_indices = query_mono_indices[correctly_placed_mask]
    ax2.scatter(Z_query[correct_indices, 0], Z_query[correct_indices, 1], 
               c='green', s=20, alpha=0.7, label=f'Correct Mono ({correctly_placed_mask.sum()})', edgecolors='black', linewidth=0.3)
if misplaced_mask.sum() > 0:
    ax2.scatter(Z_query[misplaced_indices, 0], Z_query[misplaced_indices, 1], 
               c='orange', s=20, alpha=0.9, label=f'Misplaced Mono ({misplaced_mask.sum()})', 
               edgecolors='red', linewidth=0.5, marker='^')
ax2.scatter(*ref_nk_center, c='darkred', s=200, marker='*', edgecolors='black', linewidth=2, label='NK center', zorder=10)
ax2.scatter(*ref_mono_center, c='darkgreen', s=200, marker='*', edgecolors='black', linewidth=2, label='Mono center', zorder=10)
ax2.set_title(f'Query Monocytes Projection\n{misplaced_ratio:.1%} misplaced to NK region', 
             fontsize=14, fontweight='bold')
ax2.set_xlabel('UMAP 1')
ax2.set_ylabel('UMAP 2')
ax2.legend()
ax2.grid(True, alpha=0.2)

# 3. 距离分布
ax3 = fig.add_subplot(gs[0, 2])
ax3.hist(dist_to_mono, bins=30, alpha=0.6, color='green', label='Dist to Mono center')
ax3.hist(dist_to_nk, bins=30, alpha=0.6, color='red', label='Dist to NK center')
ax3.axvline(dist_to_mono.mean(), color='darkgreen', linestyle='--', linewidth=2, label=f'Mean Mono: {dist_to_mono.mean():.2f}')
ax3.axvline(dist_to_nk.mean(), color='darkred', linestyle='--', linewidth=2, label=f'Mean NK: {dist_to_nk.mean():.2f}')
ax3.set_title('Query Monocytes: Distance to Centers', fontsize=14, fontweight='bold')
ax3.set_xlabel('Distance')
ax3.set_ylabel('Count')
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')

# 4. Reference 聚类分布
ax4 = fig.add_subplot(gs[1, 0])
for cluster in sorted(adata_ref.obs['leiden'].unique()):
    mask = adata_ref.obs['leiden'] == cluster
    cell_type = ref_types[cluster]
    color = 'red' if cell_type == 'NK cell' else ('green' if 'Mono' in cell_type else 'lightgray')
    ax4.scatter(Y_ref[mask, 0], Y_ref[mask, 1], s=5, alpha=0.5, c=color, label=f'{cluster}: {cell_type}')
ax4.set_title('Reference: Cluster-level Cell Types', fontsize=14, fontweight='bold')
ax4.set_xlabel('UMAP 1')
ax4.set_ylabel('UMAP 2')
ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, ncol=2)
ax4.grid(True, alpha=0.2)

# 5. Marker 基因表达热图（错配细胞 vs 正确细胞）
ax5 = fig.add_subplot(gs[1, 1])
if len(misplaced_indices) > 0 and correctly_placed_mask.sum() > 0:
    correct_indices = query_mono_indices[correctly_placed_mask]
    
    key_genes = ['CD14', 'LYZ', 'GNLY', 'NKG7', 'CD3D']
    available_genes = [g for g in key_genes if g in adata_query.var_names]
    
    if available_genes:
        # 提取表达数据
        misplaced_expr = adata_query[misplaced_indices, available_genes].X
        correct_expr = adata_query[correct_indices[:min(len(correct_indices), len(misplaced_indices))], available_genes].X
        
        if hasattr(misplaced_expr, 'toarray'):
            misplaced_expr = misplaced_expr.toarray()
        if hasattr(correct_expr, 'toarray'):
            correct_expr = correct_expr.toarray()
        
        # 计算平均表达
        misplaced_mean = misplaced_expr.mean(axis=0)
        correct_mean = correct_expr.mean(axis=0)
        
        # 绘制条形图
        x = np.arange(len(available_genes))
        width = 0.35
        ax5.bar(x - width/2, correct_mean, width, label='Correct Mono', color='green', alpha=0.7)
        ax5.bar(x + width/2, misplaced_mean, width, label='Misplaced Mono', color='orange', alpha=0.7)
        ax5.set_xticks(x)
        ax5.set_xticklabels(available_genes, rotation=45, ha='right')
        ax5.set_title('Marker Expression: Correct vs Misplaced', fontsize=14, fontweight='bold')
        ax5.set_ylabel('Mean Expression')
        ax5.legend()
        ax5.grid(True, alpha=0.3, axis='y')

# 6. Reference NK 和 Monocyte 的 Marker 表达
ax6 = fig.add_subplot(gs[1, 2])
ref_nk_cells = adata_ref[ref_nk_mask]
ref_mono_cells = adata_ref[ref_mono_mask]

key_genes = ['CD14', 'LYZ', 'GNLY', 'NKG7', 'FCGR3A']
available_genes = [g for g in key_genes if g in adata_ref.var_names]

if available_genes:
    nk_expr = ref_nk_cells[:, available_genes].X
    mono_expr = ref_mono_cells[:, available_genes].X
    
    if hasattr(nk_expr, 'toarray'):
        nk_expr = nk_expr.toarray()
    if hasattr(mono_expr, 'toarray'):
        mono_expr = mono_expr.toarray()
    
    nk_mean = nk_expr.mean(axis=0)
    mono_mean = mono_expr.mean(axis=0)
    
    x = np.arange(len(available_genes))
    width = 0.35
    ax6.bar(x - width/2, nk_mean, width, label='Ref NK', color='red', alpha=0.7)
    ax6.bar(x + width/2, mono_mean, width, label='Ref Mono', color='green', alpha=0.7)
    ax6.set_xticks(x)
    ax6.set_xticklabels(available_genes, rotation=45, ha='right')
    ax6.set_title('Reference: NK vs Mono Marker Expression', fontsize=14, fontweight='bold')
    ax6.set_ylabel('Mean Expression')
    ax6.legend()
    ax6.grid(True, alpha=0.3, axis='y')

# 7-9. 诊断摘要
ax7 = fig.add_subplot(gs[2, :])
ax7.axis('off')

summary_text = f"""
诊断摘要
{'=' * 80}

问题：{n_misplaced}/{len(dist_to_nk)} ({misplaced_ratio:.1%}) 的 Query 单核细胞投射到了 NK 区域

可能原因分析：

1. Reference 空间分布问题
   - NK → Monocyte 平均距离: {overlap_nk_to_mono:.2f}
   - Monocyte → NK 平均距离: {overlap_mono_to_nk:.2f}
   - 如果距离较近，说明 Reference 中这两类细胞本身就有重叠

2. 细胞类型标注问题
   - 检查 Reference 的聚类标注是否准确
   - 某些 Reference 聚类可能被错误标注为 NK 或 Monocyte

3. 基因表达特征重叠
   - 某些单核细胞亚群可能高表达 NK marker（如 GNLY, NKG7）
   - 这些是"激活态"单核细胞，具有细胞毒性功能

4. AAE 模型学习的特征
   - 模型可能学习到了基因表达模式而非细胞谱系
   - 如果 Reference 中 NK 和 Monocyte 在 UMAP 上接近，模型会复制这种模式

建议解决方案：

1. 检查 Reference 标注：使用更多 Marker 基因重新验证 Reference 的细胞类型标注
2. 增加谱系特异性 Marker：在训练时强化谱系差异（Myeloid vs Lymphoid）
3. 调整 UMAP 参数：重新计算 Reference UMAP，增加 NK/Monocyte 的分离度
4. 使用更高分辨率的 Reference：v1 技术可能无法区分某些亚群
"""

ax7.text(0.05, 0.5, summary_text, ha='left', va='center', fontsize=10,
        family='monospace',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

fig.suptitle('Diagnostic Report: Why Monocytes Project to NK Region?',
            fontsize=18, fontweight='bold', y=0.995)

plt.savefig(f"{OUTPUT_DIR}/monocyte_nk_diagnostic.png", dpi=300, bbox_inches='tight')
print(f"\n✅ 诊断报告已保存: {OUTPUT_DIR}/monocyte_nk_diagnostic.png")

print("\n" + "=" * 80)
print("诊断完成！")
print("=" * 80)
