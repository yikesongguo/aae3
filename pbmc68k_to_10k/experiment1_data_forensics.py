#!/usr/bin/env python3
"""
实验一：数据取证
证明"错配"是数据问题（双细胞 Doublets）还是模型问题
"""

import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

MODEL_DIR = "checkpoints/pbmc68k_reference"
OUTPUT_DIR = "results/pbmc68k_to_10k"

print("=" * 80)
print("实验一：数据取证 - 双细胞检测")
print("=" * 80)

# ==========================================
# [1] 加载数据
# ==========================================
print("\n[1/5] 加载数据...")
adata_query = sc.read_h5ad(f"{OUTPUT_DIR}/pbmc10k_query_projected_fixed.h5ad")

# 计算 leiden 聚类
if 'leiden' not in adata_query.obs:
    print("  计算 Query 的 Leiden 聚类...")
    adata_query_temp = adata_query.copy()
    adata_query_temp.obsm['X_pca'] = adata_query.obsm['X_umap_projected']
    sc.pp.neighbors(adata_query_temp, use_rep='X_pca', n_neighbors=15)
    sc.tl.leiden(adata_query_temp, resolution=0.5)
    adata_query.obs['leiden'] = adata_query_temp.obs['leiden']

print(f"  Query: {adata_query.n_obs} cells, {adata_query.obs['leiden'].nunique()} clusters")

# ==========================================
# [2] 锁定目标聚类（投射到 NK 区的单核细胞）
# ==========================================
print("\n[2/5] 识别投射到 NK 区域的单核细胞聚类...")

# 定义关键 Marker
monocyte_markers = ['CD14', 'LYZ', 'S100A8', 'FCGR3A']
nk_markers = ['GNLY', 'NKG7', 'NCAM1']
t_markers = ['CD3D', 'CD3E']

# 检查可用性
available_mono = [g for g in monocyte_markers if g in adata_query.var_names]
available_nk = [g for g in nk_markers if g in adata_query.var_names]
available_t = [g for g in t_markers if g in adata_query.var_names]

print(f"  可用 Monocyte markers: {available_mono}")
print(f"  可用 NK markers: {available_nk}")
print(f"  可用 T cell markers: {available_t}")

# 计算每个聚类的 Marker 表达
def calculate_cluster_markers(adata, cluster_col='leiden'):
    results = []
    for cluster in sorted(adata.obs[cluster_col].unique()):
        mask = adata.obs[cluster_col] == cluster
        cluster_data = adata[mask]
        
        # Monocyte score
        mono_expr = []
        for gene in available_mono:
            expr = cluster_data[:, gene].X
            if hasattr(expr, 'toarray'):
                expr = expr.toarray()
            mono_expr.append(expr.mean())
        mono_score = np.mean(mono_expr) if mono_expr else 0
        
        # NK score
        nk_expr = []
        for gene in available_nk:
            expr = cluster_data[:, gene].X
            if hasattr(expr, 'toarray'):
                expr = expr.toarray()
            nk_expr.append(expr.mean())
        nk_score = np.mean(nk_expr) if nk_expr else 0
        
        # T cell score
        t_expr = []
        for gene in available_t:
            expr = cluster_data[:, gene].X
            if hasattr(expr, 'toarray'):
                expr = expr.toarray()
            t_expr.append(expr.mean())
        t_score = np.mean(t_expr) if t_expr else 0
        
        results.append({
            'Cluster': cluster,
            'N_cells': mask.sum(),
            'Mono_score': mono_score,
            'NK_score': nk_score,
            'T_score': t_score,
            'Mono_NK_ratio': mono_score / (nk_score + 1e-6)
        })
    
    return pd.DataFrame(results)

cluster_scores = calculate_cluster_markers(adata_query)
print("\n聚类 Marker 得分:")
print(cluster_scores.to_string(index=False))

# 识别"可疑聚类"：同时高表达 Monocyte 和 NK markers
threshold_mono = cluster_scores['Mono_score'].quantile(0.5)
threshold_nk = cluster_scores['NK_score'].quantile(0.5)

suspicious_clusters = cluster_scores[
    (cluster_scores['Mono_score'] > threshold_mono) & 
    (cluster_scores['NK_score'] > threshold_nk)
]['Cluster'].tolist()

print(f"\n可疑聚类（同时高表达 Mono + NK）: {suspicious_clusters}")

# ==========================================
# [3] 单细胞级别的双细胞检测
# ==========================================
print("\n[3/5] 单细胞级别的双细胞检测...")

# 计算每个细胞的 Marker 表达
cell_mono_scores = []
cell_nk_scores = []
cell_t_scores = []

for i in range(adata_query.n_obs):
    cell = adata_query[i]
    
    # Monocyte score
    mono_expr = []
    for gene in available_mono:
        expr = cell[:, gene].X
        if hasattr(expr, 'toarray'):
            expr = expr.toarray()
        mono_expr.append(float(expr))
    cell_mono_scores.append(np.mean(mono_expr) if mono_expr else 0)
    
    # NK score
    nk_expr = []
    for gene in available_nk:
        expr = cell[:, gene].X
        if hasattr(expr, 'toarray'):
            expr = expr.toarray()
        nk_expr.append(float(expr))
    cell_nk_scores.append(np.mean(nk_expr) if nk_expr else 0)
    
    # T score
    t_expr = []
    for gene in available_t:
        expr = cell[:, gene].X
        if hasattr(expr, 'toarray'):
            expr = expr.toarray()
        t_expr.append(float(expr))
    cell_t_scores.append(np.mean(t_expr) if t_expr else 0)

adata_query.obs['mono_score'] = cell_mono_scores
adata_query.obs['nk_score'] = cell_nk_scores
adata_query.obs['t_score'] = cell_t_scores

# 定义双细胞：同时高表达两类互斥的 Marker
# 使用 75th percentile 作为"高表达"阈值
mono_high_threshold = np.percentile(cell_mono_scores, 75)
nk_high_threshold = np.percentile(cell_nk_scores, 75)
t_high_threshold = np.percentile(cell_t_scores, 75)

# 检测不同类型的双细胞
doublet_mono_nk = (adata_query.obs['mono_score'] > mono_high_threshold) & \
                  (adata_query.obs['nk_score'] > nk_high_threshold)

doublet_mono_t = (adata_query.obs['mono_score'] > mono_high_threshold) & \
                 (adata_query.obs['t_score'] > t_high_threshold)

doublet_nk_t = (adata_query.obs['nk_score'] > nk_high_threshold) & \
               (adata_query.obs['t_score'] > t_high_threshold)

adata_query.obs['doublet_type'] = 'Singlet'
adata_query.obs.loc[doublet_mono_nk, 'doublet_type'] = 'Mono+NK'
adata_query.obs.loc[doublet_mono_t, 'doublet_type'] = 'Mono+T'
adata_query.obs.loc[doublet_nk_t, 'doublet_type'] = 'NK+T'

print(f"\n双细胞检测结果:")
print(adata_query.obs['doublet_type'].value_counts())

doublet_rate = (adata_query.obs['doublet_type'] != 'Singlet').sum() / adata_query.n_obs
print(f"\n总双细胞率: {doublet_rate:.2%}")

# ==========================================
# [4] 针对可疑聚类的深入分析
# ==========================================
print("\n[4/5] 分析可疑聚类的双细胞比例...")

if suspicious_clusters:
    for cluster in suspicious_clusters:
        mask = adata_query.obs['leiden'] == str(cluster)
        n_cells = mask.sum()
        n_doublets = (adata_query.obs.loc[mask, 'doublet_type'] != 'Singlet').sum()
        doublet_ratio = n_doublets / n_cells
        
        print(f"\n  Cluster {cluster}:")
        print(f"    总细胞数: {n_cells}")
        print(f"    双细胞数: {n_doublets} ({doublet_ratio:.1%})")
        print(f"    双细胞类型分布:")
        print(adata_query.obs.loc[mask, 'doublet_type'].value_counts())

# ==========================================
# [5] 生成可视化
# ==========================================
print("\n[5/5] 生成可视化...")

fig = plt.figure(figsize=(24, 18))
gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.35)

Z_query = adata_query.obsm['X_umap_projected']

# 1. UMAP：按双细胞类型着色
ax1 = fig.add_subplot(gs[0, 0])
doublet_colors = {
    'Singlet': 'lightgray',
    'Mono+NK': 'red',
    'Mono+T': 'orange',
    'NK+T': 'purple'
}
for doublet_type, color in doublet_colors.items():
    mask = adata_query.obs['doublet_type'] == doublet_type
    if mask.sum() > 0:
        ax1.scatter(Z_query[mask, 0], Z_query[mask, 1],
                   s=10, alpha=0.6, c=color, label=doublet_type,
                   edgecolors='black' if doublet_type != 'Singlet' else 'none',
                   linewidth=0.3)
ax1.set_title(f'Doublet Detection\nDoublet Rate: {doublet_rate:.2%}', 
             fontsize=14, fontweight='bold')
ax1.set_xlabel('UMAP 1')
ax1.set_ylabel('UMAP 2')
ax1.legend()
ax1.grid(True, alpha=0.2)

# 2. 散点图：Monocyte score vs NK score
ax2 = fig.add_subplot(gs[0, 1])
scatter = ax2.scatter(adata_query.obs['mono_score'], 
                     adata_query.obs['nk_score'],
                     c=adata_query.obs['doublet_type'].map({
                         'Singlet': 0, 'Mono+NK': 1, 'Mono+T': 2, 'NK+T': 3
                     }),
                     s=5, alpha=0.5, cmap='Set1')
ax2.axhline(nk_high_threshold, color='red', linestyle='--', linewidth=1, label='NK threshold')
ax2.axvline(mono_high_threshold, color='green', linestyle='--', linewidth=1, label='Mono threshold')
ax2.set_title('Monocyte vs NK Marker Expression', fontsize=14, fontweight='bold')
ax2.set_xlabel('Monocyte Score')
ax2.set_ylabel('NK Score')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. 聚类级别的 Marker 得分
ax3 = fig.add_subplot(gs[0, 2])
x = np.arange(len(cluster_scores))
width = 0.25
ax3.bar(x - width, cluster_scores['Mono_score'], width, label='Monocyte', color='green', alpha=0.7)
ax3.bar(x, cluster_scores['NK_score'], width, label='NK', color='red', alpha=0.7)
ax3.bar(x + width, cluster_scores['T_score'], width, label='T cell', color='blue', alpha=0.7)
ax3.set_xticks(x)
ax3.set_xticklabels(cluster_scores['Cluster'], rotation=45, ha='right')
ax3.set_title('Cluster-level Marker Scores', fontsize=14, fontweight='bold')
ax3.set_xlabel('Cluster')
ax3.set_ylabel('Mean Expression')
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')

# 4. 每个聚类的双细胞比例
ax4 = fig.add_subplot(gs[1, 0])
cluster_doublet_rates = []
for cluster in sorted(adata_query.obs['leiden'].unique()):
    mask = adata_query.obs['leiden'] == cluster
    doublet_rate_cluster = (adata_query.obs.loc[mask, 'doublet_type'] != 'Singlet').sum() / mask.sum()
    cluster_doublet_rates.append(doublet_rate_cluster)

bars = ax4.bar(range(len(cluster_doublet_rates)), cluster_doublet_rates, 
              color=['red' if str(i) in map(str, suspicious_clusters) else 'steelblue' 
                     for i in sorted(adata_query.obs['leiden'].unique())],
              alpha=0.7, edgecolor='black')
ax4.axhline(doublet_rate, color='red', linestyle='--', linewidth=2, label=f'Overall: {doublet_rate:.1%}')
ax4.set_xticks(range(len(cluster_doublet_rates)))
ax4.set_xticklabels(sorted(adata_query.obs['leiden'].unique()), rotation=45, ha='right')
ax4.set_title('Doublet Rate by Cluster', fontsize=14, fontweight='bold')
ax4.set_xlabel('Cluster')
ax4.set_ylabel('Doublet Rate')
ax4.legend()
ax4.grid(True, alpha=0.3, axis='y')

# 5. 关键基因表达小提琴图（可疑聚类 vs 其他）
ax5 = fig.add_subplot(gs[1, 1:])
if suspicious_clusters:
    adata_query.obs['is_suspicious'] = adata_query.obs['leiden'].isin(map(str, suspicious_clusters))
    
    key_genes = available_mono + available_nk
    if len(key_genes) > 6:
        key_genes = key_genes[:6]
    
    expr_data = []
    for gene in key_genes:
        for is_susp in [False, True]:
            mask = adata_query.obs['is_suspicious'] == is_susp
            expr = adata_query[mask, gene].X
            if hasattr(expr, 'toarray'):
                expr = expr.toarray().flatten()
            else:
                expr = expr.flatten()
            
            for val in expr:
                expr_data.append({
                    'Gene': gene,
                    'Group': 'Suspicious' if is_susp else 'Normal',
                    'Expression': val
                })
    
    expr_df = pd.DataFrame(expr_data)
    
    # 使用 seaborn 绘制小提琴图
    sns.violinplot(data=expr_df, x='Gene', y='Expression', hue='Group', 
                   split=True, ax=ax5, palette={'Normal': 'lightblue', 'Suspicious': 'orange'})
    ax5.set_title('Marker Expression: Suspicious vs Normal Clusters', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Gene')
    ax5.set_ylabel('Expression')
    ax5.tick_params(axis='x', rotation=45)
    ax5.grid(True, alpha=0.3, axis='y')

# 6. 结论文本
ax6 = fig.add_subplot(gs[2, :])
ax6.axis('off')

# 判断结论
if doublet_rate > 0.15:
    verdict = "⚠️  高双细胞率！数据质量问题"
    explanation = (
        f"检测到 {doublet_rate:.1%} 的细胞为双细胞（Doublets）。\n"
        "这些细胞同时高表达两类互斥的 Marker 基因，说明它们是两个细胞粘在一起的技术假象。\n"
        "结论：错配主要是数据问题，不是模型问题。"
    )
elif doublet_rate > 0.05:
    verdict = "⚠️  中等双细胞率"
    explanation = (
        f"检测到 {doublet_rate:.1%} 的细胞为双细胞。\n"
        "这在单细胞数据中是常见的，但可能影响投射质量。\n"
        "建议：使用 Scrublet 或 DoubletFinder 进行更严格的双细胞过滤。"
    )
else:
    verdict = "✅ 低双细胞率 - 数据质量良好"
    explanation = (
        f"仅检测到 {doublet_rate:.1%} 的双细胞，数据质量良好。\n"
        "如果仍有错配，可能是模型或 Reference 标注的问题。"
    )

summary_text = f"""
实验一：数据取证结果
{'=' * 80}

{verdict}

检测统计：
  总细胞数: {adata_query.n_obs}
  双细胞数: {(adata_query.obs['doublet_type'] != 'Singlet').sum()}
  双细胞率: {doublet_rate:.2%}
  
双细胞类型分布：
  Mono+NK: {(adata_query.obs['doublet_type'] == 'Mono+NK').sum()} cells
  Mono+T:  {(adata_query.obs['doublet_type'] == 'Mono+T').sum()} cells
  NK+T:    {(adata_query.obs['doublet_type'] == 'NK+T').sum()} cells

可疑聚类（同时高表达 Mono + NK）: {suspicious_clusters}

{explanation}

科学解释：
双细胞（Doublets）是单细胞测序中常见的技术假象，发生在两个细胞被错误地捕获到同一个液滴中。
这些细胞会同时表达两种细胞类型的 Marker 基因，导致：
  1. 聚类分析时形成"假亚群"
  2. 投射时产生"错配"（因为它们确实不属于任何单一细胞类型）
  3. 生物学解释困难（因为它们不是真实的细胞状态）

推荐操作：
  1. 使用 Scrublet 或 DoubletFinder 重新过滤数据
  2. 移除双细胞后重新训练模型
  3. 对比过滤前后的投射质量
"""

ax6.text(0.05, 0.5, summary_text, ha='left', va='center', fontsize=10,
        family='monospace',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

fig.suptitle('Experiment 1: Data Forensics - Doublet Detection\n'
            'Are "misplaced" cells actually doublets (data issue) or model errors?',
            fontsize=16, fontweight='bold', y=0.995)

plt.savefig(f"{OUTPUT_DIR}/experiment1_doublet_detection.png", dpi=300, bbox_inches='tight')
print(f"\n✅ 实验一报告已保存: {OUTPUT_DIR}/experiment1_doublet_detection.png")

# 保存结果
adata_query.write_h5ad(f"{OUTPUT_DIR}/pbmc10k_query_with_doublet_scores.h5ad")
print(f"✅ 带双细胞标注的数据已保存: {OUTPUT_DIR}/pbmc10k_query_with_doublet_scores.h5ad")

print("\n" + "=" * 80)
print("实验一完成！")
print("=" * 80)
print(f"\n最终判断: {verdict}")
