#!/usr/bin/env python3
"""
验证 10k 的 27 个亚群是否正确落在 68k 的 14 个大类中
"""

import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from collections import Counter
import seaborn as sns

MODEL_DIR = "checkpoints/pbmc68k_reference"
OUTPUT_DIR = "results/pbmc68k_to_10k"

print("=" * 80)
print("验证 10k 亚群 → 68k 大类的映射关系")
print("=" * 80)

# 加载数据
print("\n[1/5] 加载数据...")
adata_ref = sc.read_h5ad(f"{MODEL_DIR}/pbmc68k_reference_with_aae.h5ad")
adata_query = sc.read_h5ad(f"{OUTPUT_DIR}/pbmc10k_query_projected_fixed.h5ad")

print(f"  Reference 68k: {adata_ref.n_obs} cells, {adata_ref.obs['leiden'].nunique()} clusters")

# 为 Query 计算 leiden 聚类（如果没有）
if 'leiden' not in adata_query.obs:
    print("  计算 Query 的 Leiden 聚类...")
    adata_query_temp = adata_query.copy()
    adata_query_temp.obsm['X_pca'] = adata_query.obsm['X_umap_projected']
    sc.pp.neighbors(adata_query_temp, use_rep='X_pca', n_neighbors=15)
    sc.tl.leiden(adata_query_temp, resolution=0.5)
    adata_query.obs['leiden'] = adata_query_temp.obs['leiden']

print(f"  Query 10k: {adata_query.n_obs} cells, {adata_query.obs['leiden'].nunique()} clusters")

# 提取坐标
Z_query_pred = adata_query.obsm['X_umap_projected']  # Query 的 AAE 投射坐标
Y_ref_true = adata_ref.obsm['X_umap']  # Reference 的真实 UMAP 坐标

# ==========================================
# [2/5] 计算每个 Query 细胞的最近邻 Reference 大类
# ==========================================
print("\n[2/5] 计算 Query 细胞在 Reference 空间中的最近邻...")

# 使用 KNN 找到每个 Query 细胞最近的 Reference 细胞
knn = NearestNeighbors(n_neighbors=50, metric='euclidean')
knn.fit(Y_ref_true)
distances, indices = knn.kneighbors(Z_query_pred)

# 对每个 Query 细胞，统计其 50 个最近邻中最常见的 Reference 大类
query_assigned_ref_cluster = []
query_assignment_confidence = []

for i in range(len(adata_query)):
    neighbor_clusters = adata_ref.obs['leiden'].iloc[indices[i]].values
    cluster_counts = Counter(neighbor_clusters)
    most_common_cluster, count = cluster_counts.most_common(1)[0]
    confidence = count / 50  # 最常见大类的占比
    
    query_assigned_ref_cluster.append(most_common_cluster)
    query_assignment_confidence.append(confidence)

adata_query.obs['assigned_ref_cluster'] = query_assigned_ref_cluster
adata_query.obs['assignment_confidence'] = query_assignment_confidence

print(f"  ✅ 完成！平均置信度: {np.mean(query_assignment_confidence):.2%}")

# ==========================================
# [3/5] 分析亚群-大类映射关系
# ==========================================
print("\n[3/5] 分析 10k 亚群 → 68k 大类的映射关系...")

# 创建映射表
mapping_data = []
for query_cluster in sorted(adata_query.obs['leiden'].unique()):
    mask = adata_query.obs['leiden'] == query_cluster
    n_cells = mask.sum()
    
    # 统计这个亚群被分配到哪些大类
    assigned_clusters = adata_query.obs.loc[mask, 'assigned_ref_cluster']
    cluster_distribution = assigned_clusters.value_counts()
    
    # 主要大类（占比最高）
    main_ref_cluster = cluster_distribution.index[0]
    main_ratio = cluster_distribution.values[0] / n_cells
    
    # 次要大类（如果存在）
    secondary_ref_cluster = cluster_distribution.index[1] if len(cluster_distribution) > 1 else None
    secondary_ratio = cluster_distribution.values[1] / n_cells if len(cluster_distribution) > 1 else 0
    
    mapping_data.append({
        'Query_Subtype': query_cluster,
        'N_Cells': n_cells,
        'Main_Ref_Cluster': main_ref_cluster,
        'Main_Ratio': main_ratio,
        'Secondary_Ref_Cluster': secondary_ref_cluster,
        'Secondary_Ratio': secondary_ratio,
        'Purity': main_ratio  # 纯度：主要大类占比
    })

mapping_df = pd.DataFrame(mapping_data)
mapping_df = mapping_df.sort_values('Query_Subtype')

print("\n亚群 → 大类映射表:")
print("=" * 100)
print(f"{'Query亚群':<12} {'细胞数':<8} {'主要大类':<12} {'占比':<8} {'次要大类':<12} {'占比':<8} {'纯度':<8}")
print("=" * 100)
for _, row in mapping_df.iterrows():
    secondary = row['Secondary_Ref_Cluster'] if row['Secondary_Ref_Cluster'] else '-'
    print(f"{row['Query_Subtype']:<12} {row['N_Cells']:<8} "
          f"{row['Main_Ref_Cluster']:<12} {row['Main_Ratio']:<8.2%} "
          f"{secondary:<12} {row['Secondary_Ratio']:<8.2%} "
          f"{row['Purity']:<8.2%}")

# 保存映射表
mapping_df.to_csv(f"{OUTPUT_DIR}/subtype_to_cluster_mapping.csv", index=False)
print(f"\n✅ 映射表已保存: {OUTPUT_DIR}/subtype_to_cluster_mapping.csv")

# ==========================================
# [4/5] 统计分析
# ==========================================
print("\n[4/5] 统计分析...")

# 1. 纯度分布
high_purity = (mapping_df['Purity'] > 0.8).sum()
medium_purity = ((mapping_df['Purity'] > 0.6) & (mapping_df['Purity'] <= 0.8)).sum()
low_purity = (mapping_df['Purity'] <= 0.6).sum()

print(f"\n亚群纯度分布:")
print(f"  高纯度 (>80%): {high_purity} 个亚群")
print(f"  中纯度 (60-80%): {medium_purity} 个亚群")
print(f"  低纯度 (<60%): {low_purity} 个亚群")
print(f"  平均纯度: {mapping_df['Purity'].mean():.2%}")

# 2. 每个大类包含多少个亚群
ref_cluster_to_subtypes = mapping_df.groupby('Main_Ref_Cluster')['Query_Subtype'].apply(list).to_dict()
print(f"\n每个 Reference 大类包含的 Query 亚群数:")
for ref_cluster in sorted(ref_cluster_to_subtypes.keys()):
    subtypes = ref_cluster_to_subtypes[ref_cluster]
    print(f"  大类 {ref_cluster}: {len(subtypes)} 个亚群 {subtypes}")

# ==========================================
# [5/5] 可视化
# ==========================================
print("\n[5/5] 生成可视化...")

fig = plt.figure(figsize=(24, 18))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# 1. Query 亚群在 Reference 空间中的分布（按分配的大类着色）
ax1 = fig.add_subplot(gs[0, 0])
for ref_cluster in sorted(adata_ref.obs['leiden'].unique()):
    mask = adata_query.obs['assigned_ref_cluster'] == ref_cluster
    if mask.sum() > 0:
        ax1.scatter(Z_query_pred[mask, 0], Z_query_pred[mask, 1],
                   s=10, alpha=0.6, label=f'Ref {ref_cluster}')
ax1.set_title('Query Cells: Colored by Assigned Ref Cluster', fontsize=12, fontweight='bold')
ax1.set_xlabel('UMAP 1')
ax1.set_ylabel('UMAP 2')
ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, ncol=2)
ax1.grid(True, alpha=0.2)

# 2. Reference 大类分布（背景参考）
ax2 = fig.add_subplot(gs[0, 1])
for ref_cluster in sorted(adata_ref.obs['leiden'].unique()):
    mask = adata_ref.obs['leiden'] == ref_cluster
    ax2.scatter(Y_ref_true[mask, 0], Y_ref_true[mask, 1],
               s=3, alpha=0.5, label=f'{ref_cluster}')
ax2.set_title('Reference 68k: Ground Truth Clusters', fontsize=12, fontweight='bold')
ax2.set_xlabel('UMAP 1')
ax2.set_ylabel('UMAP 2')
ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, ncol=2)
ax2.grid(True, alpha=0.2)

# 3. 置信度分布
ax3 = fig.add_subplot(gs[0, 2])
ax3.hist(query_assignment_confidence, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
ax3.axvline(np.mean(query_assignment_confidence), color='red', linestyle='--', 
           linewidth=2, label=f'Mean={np.mean(query_assignment_confidence):.2%}')
ax3.set_title('Assignment Confidence Distribution', fontsize=12, fontweight='bold')
ax3.set_xlabel('Confidence (% of 50 neighbors)')
ax3.set_ylabel('Number of Cells')
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')

# 4. 亚群纯度条形图
ax4 = fig.add_subplot(gs[1, :])
colors = ['green' if p > 0.8 else 'orange' if p > 0.6 else 'red' 
          for p in mapping_df['Purity']]
bars = ax4.bar(range(len(mapping_df)), mapping_df['Purity'], color=colors, alpha=0.7, edgecolor='black')
ax4.axhline(0.8, color='green', linestyle='--', linewidth=1, alpha=0.5, label='High Purity (>80%)')
ax4.axhline(0.6, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='Medium Purity (>60%)')
ax4.set_title('Query Subtype Purity (% cells assigned to main Ref cluster)', 
             fontsize=14, fontweight='bold')
ax4.set_xlabel('Query Subtype ID')
ax4.set_ylabel('Purity')
ax4.set_xticks(range(len(mapping_df)))
ax4.set_xticklabels(mapping_df['Query_Subtype'], rotation=45, ha='right')
ax4.legend()
ax4.grid(True, alpha=0.3, axis='y')

# 5. 混淆矩阵：Query 亚群 vs Reference 大类
ax5 = fig.add_subplot(gs[2, :2])
confusion_matrix = pd.crosstab(
    adata_query.obs['leiden'], 
    adata_query.obs['assigned_ref_cluster'],
    normalize='index'  # 按行归一化
)
sns.heatmap(confusion_matrix, annot=False, cmap='YlOrRd', ax=ax5, cbar_kws={'label': 'Proportion'})
ax5.set_title('Confusion Matrix: Query Subtype → Ref Cluster Assignment', 
             fontsize=14, fontweight='bold')
ax5.set_xlabel('Reference Cluster (68k)')
ax5.set_ylabel('Query Subtype (10k)')

# 6. 统计摘要
ax6 = fig.add_subplot(gs[2, 2])
ax6.axis('off')
summary_text = (
    "Mapping Summary\n"
    "=" * 40 + "\n\n"
    f"Query Subtypes: {len(mapping_df)}\n"
    f"Reference Clusters: {adata_ref.obs['leiden'].nunique()}\n\n"
    f"Purity Distribution:\n"
    f"  High (>80%): {high_purity} subtypes\n"
    f"  Medium (60-80%): {medium_purity} subtypes\n"
    f"  Low (<60%): {low_purity} subtypes\n\n"
    f"Average Purity: {mapping_df['Purity'].mean():.2%}\n"
    f"Average Confidence: {np.mean(query_assignment_confidence):.2%}\n\n"
    "Interpretation:\n"
    "  ✓ High purity: Subtype cleanly\n"
    "    maps to one major cluster\n"
    "  ⚠ Low purity: Subtype spans\n"
    "    multiple major clusters\n"
    "    (may indicate transition state\n"
    "    or technical artifact)"
)
ax6.text(0.1, 0.5, summary_text, ha='left', va='center', fontsize=11,
        family='monospace',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

fig.suptitle('Validation: Query Subtypes (10k, v3) → Reference Clusters (68k, v1)\n'
            'Do fine-grained subtypes correctly map to coarse-grained clusters?',
            fontsize=16, fontweight='bold', y=0.995)

plt.savefig(f"{OUTPUT_DIR}/subtype_validation.png", dpi=300, bbox_inches='tight')
print(f"✅ 可视化已保存: {OUTPUT_DIR}/subtype_validation.png")

# ==========================================
# 生成详细报告
# ==========================================
print("\n" + "=" * 80)
print("🎯 验证结论")
print("=" * 80)

if mapping_df['Purity'].mean() > 0.75:
    print("\n✅✅✅ 优秀！")
    print(f"  平均纯度 {mapping_df['Purity'].mean():.2%} > 75%")
    print("  大部分 10k 亚群都正确地落在了对应的 68k 大类中")
    print("  这证明了 AAE 投射的生物学准确性")
elif mapping_df['Purity'].mean() > 0.60:
    print("\n✅✅ 良好！")
    print(f"  平均纯度 {mapping_df['Purity'].mean():.2%} > 60%")
    print("  多数 10k 亚群正确映射到 68k 大类")
    print("  少数亚群可能是过渡态或技术差异导致")
else:
    print("\n⚠️  需要进一步分析")
    print(f"  平均纯度 {mapping_df['Purity'].mean():.2%} < 60%")
    print("  建议检查低纯度亚群的生物学意义")

print("\n关键发现:")
print(f"  1. {high_purity}/{len(mapping_df)} 个亚群纯度 >80% (高质量映射)")
print(f"  2. 平均每个 Reference 大类包含 {len(mapping_df)/adata_ref.obs['leiden'].nunique():.1f} 个 Query 亚群")
print(f"  3. 这符合预期：v3 技术分辨率更高，能在 v1 的大类中发现更细的亚群")

print("\n" + "=" * 80)
print("✅ 验证完成！")
print("=" * 80)
