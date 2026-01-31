#!/usr/bin/env python3
"""
PBMC 10k→3k 投射实验 - 投射脚本
使用 marker 基因分配细胞类型（与 pbmc10k_to_68k 一致）
"""

import torch
import torch.nn as nn
import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import os

# ==========================================
# 配置
# ==========================================
MODEL_DIR = "checkpoints/pbmc10k_to_3k"
OUTPUT_DIR = "results/pbmc10k_to_3k"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 与 pbmc68k_to_10k 保持一致的配色
MAJOR_TYPE_COLORS = {
    'T cell': '#1f77b4',
    'B cell': '#ff7f0e',
    'Monocyte': '#2ca02c',
    'NK cell': '#d62728',
    'Dendritic': '#9467bd',
    'Megakaryocyte': '#8c564b'
}

CELLTYPE_TO_MAJOR = {
    'CD4+ T cell': 'T cell',
    'CD8+ T cell': 'T cell',
    'NK cell': 'NK cell',
    'B cell': 'B cell',
    'Plasma cell': 'B cell',
    'Mono CD14+': 'Monocyte',
    'Mono FCGR3A+': 'Monocyte',
    'Dendritic': 'Dendritic',
    'Megakaryocyte': 'Megakaryocyte'
}

# Marker 基因定义
MARKER_GENES = {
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


# ==========================================
# 模型定义
# ==========================================
class Encoder(nn.Module):
    def __init__(self, input_dim=2000, latent_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(128, latent_dim)
        )
    
    def forward(self, x):
        return self.net(x)


def calculate_marker_expression(adata, markers):
    """计算每个聚类的 marker 基因表达"""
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


def assign_cell_type(expr_df, marker_genes_dict):
    """基于 marker 基因表达分配细胞类型"""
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


def project_query():
    print("=" * 80)
    print("阶段3: Zero-shot 投射 3k Query 到 10k 地图")
    print("=" * 80)
    
    # 1. 加载预处理好的数据
    print("\n[3.1] 加载预处理数据...")
    adata_ref = sc.read_h5ad(f"{MODEL_DIR}/pbmc10k_reference_with_aae.h5ad")
    adata_query = sc.read_h5ad(f"{MODEL_DIR}/pbmc3k_query_processed.h5ad")
    
    # 加载原始 3k 数据以获取 louvain 标注
    adata_3k_original = sc.read_h5ad("data/pbmc3k_processed.h5ad")
    
    print(f"  Reference (10k): {adata_ref.n_obs} cells × {adata_ref.n_vars} genes")
    print(f"  Query (3k): {adata_query.n_obs} cells × {adata_query.n_vars} genes")
    print(f"  原始 3k 标注: {adata_3k_original.n_obs} cells")
    
    # 2. 加载模型和归一化参数
    print("\n[3.2] 加载训练好的模型...")
    Y_mean = np.load(f"{MODEL_DIR}/Y_mean.npy")
    Y_std = np.load(f"{MODEL_DIR}/Y_std.npy")
    
    input_dim = adata_query.n_vars
    encoder = Encoder(input_dim=input_dim, latent_dim=2).to(DEVICE)
    encoder.load_state_dict(torch.load(f"{MODEL_DIR}/encoder.pth", map_location=DEVICE, weights_only=False))
    encoder.eval()
    
    print(f"  ✅ Encoder 加载成功")
    
    # 3. Zero-shot 投射
    print("\n[3.3] 执行 Zero-shot 投射...")
    X_query = torch.FloatTensor(adata_query.X).to(DEVICE)
    
    with torch.no_grad():
        Z_query_pred_norm = encoder(X_query).cpu().numpy()
    
    Z_query_pred = Z_query_pred_norm * Y_std + Y_mean
    adata_query.obsm['X_umap_projected'] = Z_query_pred
    
    print(f"  ✅ 投射完成")
    
    # 4. 使用原始 3k louvain 标注（因为 3k 缺失关键 marker 基因）
    print("\n[3.4] 使用原始 3k louvain 标注...")
    
    # 映射 louvain 标注到标准细胞类型
    louvain_to_celltype = {
        'CD4 T cells': 'CD4+ T cell',
        'CD8 T cells': 'CD8+ T cell',
        'NK cells': 'NK cell',
        'B cells': 'B cell',
        'CD14+ Monocytes': 'Mono CD14+',
        'FCGR3A+ Monocytes': 'Mono FCGR3A+',
        'Dendritic cells': 'Dendritic',
        'Megakaryocytes': 'Megakaryocyte'
    }
    
    # 将原始标注转移到处理后的数据
    # 注意：需要确保细胞顺序一致
    if len(adata_3k_original) == len(adata_query):
        adata_query.obs['louvain'] = adata_3k_original.obs['louvain'].values
        adata_query.obs['cell_type'] = adata_query.obs['louvain'].map(louvain_to_celltype)
        adata_query.obs['major_type'] = adata_query.obs['cell_type'].map(CELLTYPE_TO_MAJOR)
        
        print(f"  ✅ 成功转移原始标注")
        print(f"\n  Query 细胞类型分布:")
        print(adata_query.obs['cell_type'].value_counts())
        print(f"\n  Query 大类分布:")
        print(adata_query.obs['major_type'].value_counts())
    else:
        print(f"  ⚠️  警告：细胞数量不匹配 ({len(adata_3k_original)} vs {len(adata_query)})")
        raise ValueError("细胞数量不匹配，无法转移标注")
    
    # 5. 为 Reference 也分配细胞类型（如果没有）
    if 'cell_type' not in adata_ref.obs:
        print("\n[3.5] 为 Reference 计算聚类并分配细胞类型...")
        
        # 检查可用的 marker
        all_markers = []
        for genes in MARKER_GENES.values():
            all_markers.extend(genes)
        all_markers = list(set(all_markers))
        
        ref_available_markers = [g for g in all_markers if g in adata_ref.var_names]
        print(f"  Reference 可用 Marker: {len(ref_available_markers)}/{len(all_markers)}")
        
        ref_expr = calculate_marker_expression(adata_ref, ref_available_markers)
        ref_types = assign_cell_type(ref_expr, MARKER_GENES)
        
        adata_ref.obs['cell_type'] = adata_ref.obs['leiden'].map(ref_types)
        adata_ref.obs['major_type'] = adata_ref.obs['cell_type'].map(CELLTYPE_TO_MAJOR)
        
        print(f"\n  Reference 大类分布:")
        print(adata_ref.obs['major_type'].value_counts())
    
    return adata_ref, adata_query


def check_projection_quality(adata_ref, adata_query):
    print("\n" + "=" * 80)
    print("阶段4: 投射质量检查")
    print("=" * 80)
    
    Y_ref = adata_ref.obsm['X_umap']
    Z_ref_pred = adata_ref.obsm['X_aae']
    Z_query_pred = adata_query.obsm['X_umap_projected']
    
    mse_ref = np.mean((Z_ref_pred - Y_ref)**2)
    corr_x_ref = pearsonr(Z_ref_pred[:, 0], Y_ref[:, 0])[0]
    corr_y_ref = pearsonr(Z_ref_pred[:, 1], Y_ref[:, 1])[0]
    
    print(f"\n[4.1] Reference 重建质量:")
    print(f"  MSE: {mse_ref:.4f}")
    print(f"  相关性 X: {corr_x_ref:.4f}")
    print(f"  相关性 Y: {corr_y_ref:.4f}")
    
    if mse_ref < 5.0 and corr_x_ref > 0.90 and corr_y_ref > 0.90:
        print(f"  ✅✅✅ 完美！")
        return "EXCELLENT"
    elif mse_ref < 10.0 and corr_x_ref > 0.85 and corr_y_ref > 0.85:
        print(f"  ✅✅ 优秀！")
        return "GOOD"
    else:
        print(f"  ⚠️  一般")
        return "POOR"


def generate_visualization(adata_ref, adata_query):
    print("\n" + "=" * 80)
    print("阶段5: 生成可视化")
    print("=" * 80)
    
    print("\n[5.1] 生成视觉重合图...")
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))
    
    def plot_major(ax, coords, labels, title, point_size=6, alpha=0.7, edge=False):
        for major_type in sorted(labels.unique()):
            mask = labels == major_type
            color = MAJOR_TYPE_COLORS.get(major_type, '#999999')
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       s=point_size, alpha=alpha, c=color,
                       edgecolors='black' if edge else 'none',
                       linewidth=0.3 if edge else 0,
                       label=major_type, rasterized=True)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    
    # 第一行：Reference (10k)
    plot_major(axes[0, 0], adata_ref.obsm['X_umap'], adata_ref.obs['major_type'],
               'Reference 10k (v3)\nMajor Cell Types', point_size=5, alpha=0.6)
    plot_major(axes[0, 1], adata_ref.obsm['X_aae'], adata_ref.obs['major_type'],
               'Reference 10k: AAE Prediction', point_size=5, alpha=0.6)
    
    # Overlay
    axes[0, 2].scatter(adata_ref.obsm['X_umap'][:, 0], adata_ref.obsm['X_umap'][:, 1],
                      s=3, alpha=0.3, c='lightgray', rasterized=True)
    for major_type in sorted(adata_ref.obs['major_type'].unique()):
        mask = adata_ref.obs['major_type'] == major_type
        color = MAJOR_TYPE_COLORS.get(major_type, '#999999')
        axes[0, 2].scatter(adata_ref.obsm['X_aae'][mask, 0], adata_ref.obsm['X_aae'][mask, 1],
                          s=10, alpha=0.7, c=color,
                          edgecolors='black', linewidth=0.3,
                          label=f'{major_type} (AAE)', rasterized=True)
    axes[0, 2].set_title('Overlay: AAE on Reference\n(Do Major Types Align?)', fontsize=12, fontweight='bold')
    axes[0, 2].set_xlabel('UMAP 1')
    axes[0, 2].set_ylabel('UMAP 2')
    axes[0, 2].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    axes[0, 2].grid(True, alpha=0.3)
    
    # 第二行：Query 投射 (3k → 10k)
    plot_major(axes[1, 0], adata_query.obsm['X_umap_projected'], adata_query.obs['major_type'],
               'Query 3k\nMajor Cell Types (Projected)', point_size=10, alpha=0.6)
    
    # Overlay
    axes[1, 1].scatter(adata_ref.obsm['X_umap'][:, 0], adata_ref.obsm['X_umap'][:, 1],
                      s=3, alpha=0.3, c='lightgray', rasterized=True)
    for major_type in sorted(adata_query.obs['major_type'].unique()):
        mask = adata_query.obs['major_type'] == major_type
        color = MAJOR_TYPE_COLORS.get(major_type, '#999999')
        axes[1, 1].scatter(adata_query.obsm['X_umap_projected'][mask, 0],
                          adata_query.obsm['X_umap_projected'][mask, 1],
                          s=10, alpha=0.7, c=color,
                          edgecolors='black', linewidth=0.3,
                          label=f'{major_type} (Query)', rasterized=True)
    axes[1, 1].set_title('Overlay: Query on Reference\n(Do Major Types Align?)', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('UMAP 1')
    axes[1, 1].set_ylabel('UMAP 2')
    axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    axes[1, 1].grid(True, alpha=0.3)
    
    # 密度图
    axes[1, 2].hexbin(adata_query.obsm['X_umap_projected'][:, 0],
                     adata_query.obsm['X_umap_projected'][:, 1],
                     gridsize=30, cmap='Oranges', mincnt=1, alpha=0.7)
    axes[1, 2].set_title('Query 3k Density Heatmap', fontsize=12, fontweight='bold')
    axes[1, 2].set_xlabel('UMAP 1')
    axes[1, 2].set_ylabel('UMAP 2')
    axes[1, 2].grid(True, alpha=0.3)
    
    fig.suptitle('Figure: Major Cell Type Alignment (10k Reference vs 3k Query)\n'
                 'Question: Do Query cells project to the correct major cell type regions?',
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    fig_path = f"{OUTPUT_DIR}/visual_overlay_3k_to_10k.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✅ 视觉重合图已保存: {fig_path}")
    
    return fig_path


if __name__ == '__main__':
    adata_ref, adata_query = project_query()
    quality = check_projection_quality(adata_ref, adata_query)
    
    if quality in ["EXCELLENT", "GOOD"]:
        fig_path = generate_visualization(adata_ref, adata_query)
        
        print("\n[5.2] 保存最终结果...")
        adata_query.write_h5ad(f"{OUTPUT_DIR}/pbmc3k_query_projected_to_10k.h5ad")
        print(f"  ✅ Query 投射结果已保存")
        
        print("\n" + "=" * 80)
        print("🎉 3k→10k 投射实验完成！")
        print("=" * 80)
    else:
        print("\n⚠️⚠️⚠️ 警告：投射质量不佳")
        exit(1)
