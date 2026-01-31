#!/usr/bin/env python3
"""
生成带有真实标签的 UMAP 对比图
图一：68k 和 10k 的大类对齐（看是否完美重叠）
图二：68k 大类背景 + 10k 亚型前景（看亚型是否落在正确的大类领地）
"""

import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

MODEL_DIR = "checkpoints/pbmc68k_reference"
OUTPUT_DIR = "results/pbmc68k_to_10k"

print("=" * 80)
print("生成带有真实标签的 UMAP 对比图")
print("=" * 80)

# ==========================================
# 加载数据
# ==========================================
print("\n[1/4] 加载数据...")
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

print(f"  Reference: {adata_ref.n_obs} cells, {adata_ref.obs['leiden'].nunique()} clusters")
print(f"  Query: {adata_query.n_obs} cells, {adata_query.obs['leiden'].nunique()} clusters")

# ==========================================
# [2/4] 为每个聚类分配细胞类型标签
# ==========================================
print("\n[2/4] 为各聚类分配细胞类型标签...")

# 定义 Marker 基因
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

# 展平为列表
all_markers = []
for cell_type, genes in marker_genes.items():
    all_markers.extend(genes)
all_markers = list(set(all_markers))

# 检查可用的 marker
ref_available_markers = [g for g in all_markers if g in adata_ref.var_names]
query_available_markers = [g for g in all_markers if g in adata_query.var_names]
common_markers = list(set(ref_available_markers) & set(query_available_markers))

print(f"  共同可用的 Marker: {len(common_markers)}")

# 计算表达矩阵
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

# 分配细胞类型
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

# 将细胞类型添加到 obs
adata_ref.obs['cell_type'] = adata_ref.obs['leiden'].map(ref_types)
adata_query.obs['cell_type'] = adata_query.obs['leiden'].map(query_types)

print("  Reference 聚类身份:")
for cluster in sorted(ref_types.keys()):
    print(f"    Cluster {cluster}: {ref_types[cluster]}")

print("\n  Query 聚类身份:")
for cluster in sorted(query_types.keys()):
    print(f"    Cluster {cluster}: {query_types[cluster]}")

# ==========================================
# [3/4] 定义大类映射（合并细分类型）
# ==========================================
print("\n[3/4] 定义大类映射...")

# 将细分类型合并为大类
cell_type_to_major = {
    'CD4+ T cell': 'T cell',
    'CD8+ T cell': 'T cell',
    'NK cell': 'NK cell',
    'B cell': 'B cell',
    'Plasma cell': 'B cell',  # 浆细胞归为 B 细胞大类
    'Mono CD14+': 'Monocyte',
    'Mono FCGR3A+': 'Monocyte',
    'Dendritic': 'Dendritic',
    'Megakaryocyte': 'Megakaryocyte'
}

adata_ref.obs['major_type'] = adata_ref.obs['cell_type'].map(cell_type_to_major)
adata_query.obs['major_type'] = adata_query.obs['cell_type'].map(cell_type_to_major)

# 统计
print(f"  Reference 大类分布:")
print(adata_ref.obs['major_type'].value_counts())
print(f"\n  Query 大类分布:")
print(adata_query.obs['major_type'].value_counts())

# ==========================================
# [4/4] 生成可视化
# ==========================================
print("\n[4/4] 生成可视化...")

# 提取坐标
Y_ref = adata_ref.obsm['X_umap']
Z_query = adata_query.obsm['X_umap_projected']

# 定义颜色方案
major_type_colors = {
    'T cell': '#1f77b4',      # 蓝色
    'B cell': '#ff7f0e',      # 橙色
    'Monocyte': '#2ca02c',    # 绿色
    'NK cell': '#d62728',     # 红色
    'Dendritic': '#9467bd',   # 紫色
    'Megakaryocyte': '#8c564b' # 棕色
}

# 细分类型颜色（更丰富的调色板）
subtype_colors = {
    'CD4+ T cell': '#4292c6',
    'CD8+ T cell': '#084594',
    'NK cell': '#d62728',
    'B cell': '#fd8d3c',
    'Plasma cell': '#e6550d',
    'Mono CD14+': '#74c476',
    'Mono FCGR3A+': '#238b45',
    'Dendritic': '#9467bd',
    'Megakaryocyte': '#8c564b'
}

# ==========================================
# 图一：大类对齐（68k 和 10k 的大类是否完美重叠）
# ==========================================
print("\n  生成图一：大类对齐...")

fig1 = plt.figure(figsize=(20, 8))
gs1 = fig1.add_gridspec(1, 3, wspace=0.3)

# 1.1 Reference 大类
ax1 = fig1.add_subplot(gs1[0, 0])
for major_type in sorted(adata_ref.obs['major_type'].unique()):
    mask = adata_ref.obs['major_type'] == major_type
    ax1.scatter(Y_ref[mask, 0], Y_ref[mask, 1], 
               s=5, alpha=0.6, 
               c=major_type_colors.get(major_type, 'gray'),
               label=major_type, rasterized=True)
ax1.set_title('Reference 68k (v1)\nMajor Cell Types', fontsize=14, fontweight='bold')
ax1.set_xlabel('UMAP 1')
ax1.set_ylabel('UMAP 2')
ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
ax1.grid(True, alpha=0.2)

# 1.2 Query 大类
ax2 = fig1.add_subplot(gs1[0, 1])
for major_type in sorted(adata_query.obs['major_type'].unique()):
    mask = adata_query.obs['major_type'] == major_type
    ax2.scatter(Z_query[mask, 0], Z_query[mask, 1], 
               s=10, alpha=0.6, 
               c=major_type_colors.get(major_type, 'gray'),
               label=major_type, rasterized=True)
ax2.set_title('Query 10k (v3)\nMajor Cell Types (Projected)', fontsize=14, fontweight='bold')
ax2.set_xlabel('UMAP 1')
ax2.set_ylabel('UMAP 2')
ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
ax2.grid(True, alpha=0.2)

# 1.3 叠加图（看重叠程度）
ax3 = fig1.add_subplot(gs1[0, 2])
# 先画 Reference（浅色背景）
for major_type in sorted(adata_ref.obs['major_type'].unique()):
    mask = adata_ref.obs['major_type'] == major_type
    ax3.scatter(Y_ref[mask, 0], Y_ref[mask, 1], 
               s=3, alpha=0.3, 
               c=major_type_colors.get(major_type, 'gray'),
               rasterized=True)
# 再画 Query（深色前景）
for major_type in sorted(adata_query.obs['major_type'].unique()):
    mask = adata_query.obs['major_type'] == major_type
    ax3.scatter(Z_query[mask, 0], Z_query[mask, 1], 
               s=10, alpha=0.7, 
               c=major_type_colors.get(major_type, 'gray'),
               edgecolors='black', linewidth=0.3,
               label=f'{major_type} (Query)', rasterized=True)
ax3.set_title('Overlay: Query on Reference\n(Do Major Types Align?)', fontsize=14, fontweight='bold')
ax3.set_xlabel('UMAP 1')
ax3.set_ylabel('UMAP 2')
ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
ax3.grid(True, alpha=0.2)

fig1.suptitle('Figure 1: Major Cell Type Alignment (68k Reference vs 10k Query)\n'
             'Question: Do Query cells project to the correct major cell type regions?',
             fontsize=16, fontweight='bold', y=0.98)

plt.savefig(f"{OUTPUT_DIR}/true_label_major_type_alignment.png", dpi=300, bbox_inches='tight')
print(f"  ✅ 图一已保存: {OUTPUT_DIR}/true_label_major_type_alignment.png")
plt.close()

# ==========================================
# 图二：亚型分辨（68k 大类背景 + 10k 精细亚型前景）
# ==========================================
print("\n  生成图二：亚型分辨...")

fig2 = plt.figure(figsize=(24, 8))
gs2 = fig2.add_gridspec(1, 3, wspace=0.3)

# 2.1 Reference 大类（作为背景参考）
ax4 = fig2.add_subplot(gs2[0, 0])
for major_type in sorted(adata_ref.obs['major_type'].unique()):
    mask = adata_ref.obs['major_type'] == major_type
    ax4.scatter(Y_ref[mask, 0], Y_ref[mask, 1], 
               s=5, alpha=0.6, 
               c=major_type_colors.get(major_type, 'gray'),
               label=major_type, rasterized=True)
ax4.set_title('Reference 68k (v1)\nMajor Cell Types (Background)', fontsize=14, fontweight='bold')
ax4.set_xlabel('UMAP 1')
ax4.set_ylabel('UMAP 2')
ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
ax4.grid(True, alpha=0.2)

# 2.2 Query 精细亚型
ax5 = fig2.add_subplot(gs2[0, 1])
for subtype in sorted(adata_query.obs['cell_type'].unique()):
    mask = adata_query.obs['cell_type'] == subtype
    ax5.scatter(Z_query[mask, 0], Z_query[mask, 1], 
               s=10, alpha=0.7, 
               c=subtype_colors.get(subtype, 'gray'),
               label=subtype, rasterized=True)
ax5.set_title('Query 10k (v3)\nFine-grained Subtypes (Projected)', fontsize=14, fontweight='bold')
ax5.set_xlabel('UMAP 1')
ax5.set_ylabel('UMAP 2')
ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
ax5.grid(True, alpha=0.2)

# 2.3 叠加图：68k 大类背景 + 10k 亚型前景
ax6 = fig2.add_subplot(gs2[0, 2])
# 背景：Reference 大类（浅色大点）
for major_type in sorted(adata_ref.obs['major_type'].unique()):
    mask = adata_ref.obs['major_type'] == major_type
    ax6.scatter(Y_ref[mask, 0], Y_ref[mask, 1], 
               s=8, alpha=0.2, 
               c=major_type_colors.get(major_type, 'gray'),
               label=f'{major_type} (Ref)', rasterized=True)
# 前景：Query 亚型（深色小点）
for subtype in sorted(adata_query.obs['cell_type'].unique()):
    mask = adata_query.obs['cell_type'] == subtype
    ax6.scatter(Z_query[mask, 0], Z_query[mask, 1], 
               s=15, alpha=0.8, 
               c=subtype_colors.get(subtype, 'gray'),
               edgecolors='black', linewidth=0.3,
               label=f'{subtype} (Query)', rasterized=True)
ax6.set_title('Overlay: Query Subtypes on Reference Major Types\n'
             '(Do Subtypes Fall into Correct Major Type Territories?)', 
             fontsize=14, fontweight='bold')
ax6.set_xlabel('UMAP 1')
ax6.set_ylabel('UMAP 2')
ax6.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, ncol=2)
ax6.grid(True, alpha=0.2)

fig2.suptitle('Figure 2: Subtype Resolution (68k Major Types vs 10k Fine-grained Subtypes)\n'
             'Question: Do Query subtypes correctly localize within Reference major type regions?',
             fontsize=16, fontweight='bold', y=0.98)

plt.savefig(f"{OUTPUT_DIR}/true_label_subtype_resolution.png", dpi=300, bbox_inches='tight')
print(f"  ✅ 图二已保存: {OUTPUT_DIR}/true_label_subtype_resolution.png")
plt.close()

# ==========================================
# 生成统计摘要
# ==========================================
print("\n[5/5] 生成统计摘要...")

# 计算每个 Query 亚型在 Reference 大类中的分布
summary_data = []
for query_subtype in sorted(adata_query.obs['cell_type'].unique()):
    mask = adata_query.obs['cell_type'] == query_subtype
    query_major = adata_query.obs.loc[mask, 'major_type'].iloc[0]
    n_cells = mask.sum()
    
    # 计算这个亚型的细胞在 Reference 各大类区域的分布
    # 使用 KNN 找最近的 Reference 细胞
    from sklearn.neighbors import NearestNeighbors
    knn = NearestNeighbors(n_neighbors=50, metric='euclidean')
    knn.fit(Y_ref)
    _, indices = knn.kneighbors(Z_query[mask])
    
    # 统计最近邻的大类分布
    neighbor_major_types = []
    for idx_list in indices:
        neighbor_major_types.extend(adata_ref.obs['major_type'].iloc[idx_list].values)
    
    from collections import Counter
    major_type_counts = Counter(neighbor_major_types)
    total_neighbors = len(neighbor_major_types)
    
    # 主要大类
    main_major = max(major_type_counts, key=major_type_counts.get)
    main_ratio = major_type_counts[main_major] / total_neighbors
    
    is_correct = (main_major == query_major)
    
    summary_data.append({
        'Query_Subtype': query_subtype,
        'Query_Major_Type': query_major,
        'N_Cells': n_cells,
        'Projected_to_Major': main_major,
        'Projection_Confidence': main_ratio,
        'Correct': '✅' if is_correct else '❌'
    })

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv(f"{OUTPUT_DIR}/true_label_projection_summary.csv", index=False)

print("\n投射准确性摘要:")
print("=" * 100)
print(f"{'Query亚型':<20} {'应属大类':<15} {'投射到大类':<15} {'置信度':<10} {'正确':<6}")
print("=" * 100)
for _, row in summary_df.iterrows():
    print(f"{row['Query_Subtype']:<20} {row['Query_Major_Type']:<15} "
          f"{row['Projected_to_Major']:<15} {row['Projection_Confidence']:<10.2%} {row['Correct']:<6}")

correct_count = summary_df['Correct'].str.contains('✅').sum()
total_count = len(summary_df)
accuracy = correct_count / total_count

print("\n" + "=" * 100)
print(f"大类投射准确率: {correct_count}/{total_count} = {accuracy:.2%}")
print("=" * 100)

print(f"\n✅ 统计摘要已保存: {OUTPUT_DIR}/true_label_projection_summary.csv")

print("\n" + "=" * 80)
print("✅ 所有可视化完成！")
print("=" * 80)
print("\n生成的文件:")
print(f"  1. {OUTPUT_DIR}/true_label_major_type_alignment.png")
print(f"  2. {OUTPUT_DIR}/true_label_subtype_resolution.png")
print(f"  3. {OUTPUT_DIR}/true_label_projection_summary.csv")
