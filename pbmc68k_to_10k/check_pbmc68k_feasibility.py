#!/usr/bin/env python3
"""
检查 pbmc68k 作为 Reference，pbmc10k 作为 Query 的可行性
"""

import scanpy as sc
import numpy as np
import pandas as pd
from pathlib import Path

print("=" * 80)
print("检查 pbmc68k → pbmc10k 投射可行性")
print("=" * 80)

# 1. 加载 pbmc68k
print("\n[1/4] 加载 pbmc68k 数据...")
pbmc68k_path = "data/filtered_matrices_mex/hg19/"
adata_68k = sc.read_10x_mtx(pbmc68k_path, var_names='gene_symbols', cache=True)
print(f"  pbmc68k: {adata_68k.n_obs} cells × {adata_68k.n_vars} genes")

# 2. 加载 pbmc10k
print("\n[2/4] 加载 pbmc10k 数据...")
adata_10k = sc.read_h5ad("data/raw/pbmc10k_annotated_final.h5ad")
print(f"  pbmc10k: {adata_10k.n_obs} cells × {adata_10k.n_vars} genes")

# 检查细胞类型
if 'celltype' in adata_10k.obs:
    print(f"  pbmc10k 细胞类型: {adata_10k.obs['celltype'].nunique()} 种")
    print(f"  类型分布:\n{adata_10k.obs['celltype'].value_counts()}")

# 3. 检查基因交集
print("\n[3/4] 检查基因交集...")
genes_68k = set(adata_68k.var_names)
genes_10k = set(adata_10k.var_names)
genes_common = genes_68k & genes_10k

print(f"  pbmc68k 基因数: {len(genes_68k)}")
print(f"  pbmc10k 基因数: {len(genes_10k)}")
print(f"  共同基因数: {len(genes_common)}")
print(f"  重叠率: {len(genes_common)/len(genes_10k)*100:.1f}% (相对于 10k)")

# 4. 可行性评估
print("\n[4/4] 可行性评估...")
print("=" * 80)

overlap_ratio = len(genes_common) / len(genes_10k)

if overlap_ratio > 0.95:
    print("✅✅✅ 优秀！基因重叠率 > 95%")
    print("  建议: 非常适合作为 Reference-Query 对")
    print("  预期: 投射质量应该很高 (MSE < 5, Corr > 0.95)")
elif overlap_ratio > 0.80:
    print("✅✅ 良好！基因重叠率 > 80%")
    print("  建议: 适合作为 Reference-Query 对")
    print("  预期: 投射质量应该较好 (MSE < 10, Corr > 0.90)")
elif overlap_ratio > 0.50:
    print("✅ 可行！基因重叠率 > 50%")
    print("  建议: 可以尝试，但需要仔细处理基因对齐")
    print("  预期: 投射质量中等 (MSE < 20, Corr > 0.80)")
else:
    print("⚠️  警告！基因重叠率 < 50%")
    print("  建议: 不推荐，基因差异太大")
    print("  预期: 投射质量可能较差")

print("\n关键建议:")
print("  1. 训练时只使用共同基因的交集（不要零填充）")
print("  2. 确保 pbmc68k 有细胞类型标注（用于监督学习）")
print("  3. 如果 68k 没有 UMAP，需要先计算标准 UMAP 作为 Ground Truth")
print("  4. 使用相同的预处理流程（HVG → scale → PCA → neighbors → UMAP）")

# 检查 68k 是否有细胞类型标注
print("\n检查 pbmc68k 细胞类型标注...")
if 'celltype' in adata_68k.obs or 'cell_type' in adata_68k.obs or 'louvain' in adata_68k.obs:
    print("  ✅ 找到细胞类型标注")
else:
    print("  ⚠️  未找到细胞类型标注")
    print("  建议: 需要先对 68k 进行聚类或使用无监督方法")

# 检查 68k 是否有 UMAP
print("\n检查 pbmc68k UMAP 坐标...")
if 'X_umap' in adata_68k.obsm:
    print("  ✅ 找到 UMAP 坐标")
else:
    print("  ⚠️  未找到 UMAP 坐标")
    print("  建议: 需要先计算 UMAP（PCA → neighbors → UMAP）")

print("\n" + "=" * 80)
print("检查完成！")
print("=" * 80)
