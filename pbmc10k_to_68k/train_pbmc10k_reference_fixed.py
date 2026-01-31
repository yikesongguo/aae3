#!/usr/bin/env python3
"""
修正版：PBMC 10k→68k 反向投射实验
核心修正：
1. 使用 10k 的原始预计算 UMAP（不重新计算）
2. 正确处理已经 normalized 的 10k 数据
3. 参考成功的 68k→10k 流程
"""

import torch
import torch.nn as nn
import torch.optim as optim
import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import issparse
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import pearsonr
import os
import pickle

# ==========================================
# 配置
# ==========================================
REF_10K_PATH = "data/raw/pbmc10k_annotated_final.h5ad"
QUERY_68K_PATH = "data/filtered_matrices_mex/hg19/"
SAVE_DIR = "checkpoints/pbmc10k_reference"
BATCH_SIZE = 256  # 10k 数据量适中
LR = 0.0002
EPOCHS = 200  # 增加 epoch 确保充分学习
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

os.makedirs(SAVE_DIR, exist_ok=True)

# ==========================================
# 阶段1: 数据同一度量衡
# ==========================================
def harmonize_data():
    """
    核心修正：
    1. 使用 10k 的原始 UMAP（不重新计算）
    2. 正确处理已经 normalized 的数据
    """
    print("=" * 80)
    print("阶段1: 数据同一度量衡 (修正版)")
    print("核心：使用 10k 的原始高质量 UMAP")
    print("=" * 80)
    
    # 1.1 加载原始数据
    print("\n[1.1] 加载原始数据...")
    adata_ref = sc.read_h5ad(REF_10K_PATH)
    adata_query = sc.read_10x_mtx(QUERY_68K_PATH, var_names='gene_symbols', cache=True)
    
    print(f"  Reference (10k v3): {adata_ref.n_obs} cells × {adata_ref.n_vars} genes")
    print(f"  Query (68k v1): {adata_query.n_obs} cells × {adata_query.n_vars} genes")
    
    # 检查 10k 是否有预计算的 UMAP
    if 'X_umap' not in adata_ref.obsm:
        raise ValueError("10k 数据没有预计算的 UMAP！")
    
    Y_ref_original = adata_ref.obsm['X_umap'].copy()
    print(f"  ✅ 10k 原始 UMAP 范围: X=[{Y_ref_original[:, 0].min():.2f}, {Y_ref_original[:, 0].max():.2f}], Y=[{Y_ref_original[:, 1].min():.2f}, {Y_ref_original[:, 1].max():.2f}]")
    
    # 1.2 基因取交集
    print("\n[1.2] 基因取交集...")
    genes_ref = set(adata_ref.var_names)
    genes_query = set(adata_query.var_names)
    genes_common = sorted(list(genes_ref & genes_query))
    
    print(f"  Reference 基因数: {len(genes_ref)}")
    print(f"  Query 基因数: {len(genes_query)}")
    print(f"  共同基因数: {len(genes_common)}")
    print(f"  重叠率: {len(genes_common)/len(genes_ref)*100:.1f}%")
    
    # 只保留共同基因
    adata_ref = adata_ref[:, genes_common].copy()
    adata_query = adata_query[:, genes_common].copy()
    
    print(f"  ✅ 对齐后 Reference: {adata_ref.n_obs} cells × {adata_ref.n_vars} genes")
    print(f"  ✅ 对齐后 Query: {adata_query.n_obs} cells × {adata_query.n_vars} genes")
    
    # 1.3 检查 10k 数据状态
    print("\n[1.3] 检查 10k 数据预处理状态...")
    if issparse(adata_ref.X):
        X_ref_raw = adata_ref.X.toarray()
    else:
        X_ref_raw = adata_ref.X.copy()
    
    print(f"  10k 数据范围: [{X_ref_raw.min():.2f}, {X_ref_raw.max():.2f}]")
    
    # 判断是否已经 log-normalized
    if X_ref_raw.max() < 20:
        print(f"  ✅ 10k 数据已经过 log-normalization，直接使用")
        adata_ref.X = X_ref_raw
    else:
        print(f"  ⚠️  10k 数据未归一化，执行标准化...")
        sc.pp.normalize_total(adata_ref, target_sum=1e4)
        sc.pp.log1p(adata_ref)
    
    # 1.4 预处理 Query (68k)
    print("\n[1.4] 预处理 Query (68k)...")
    sc.pp.filter_cells(adata_query, min_genes=200)
    sc.pp.filter_genes(adata_query, min_cells=3)
    
    if issparse(adata_query.X):
        adata_query.X = adata_query.X.toarray()
    
    sc.pp.normalize_total(adata_query, target_sum=1e4)
    sc.pp.log1p(adata_query)
    
    print(f"  Query 数据范围: [{adata_query.X.min():.2f}, {adata_query.X.max():.2f}]")
    
    # 1.5 在 Reference 上计算 HVG
    print("\n[1.5] 在 Reference (10k) 上计算 Top 2000 HVG...")
    sc.pp.highly_variable_genes(adata_ref, n_top_genes=2000, subset=False)
    hvg_genes_candidate = adata_ref.var_names[adata_ref.var['highly_variable']].tolist()
    
    # 确保 HVG 在 Query 中也存在
    hvg_genes = [g for g in hvg_genes_candidate if g in adata_query.var_names]
    
    print(f"  候选 HVG: {len(hvg_genes_candidate)} 个")
    print(f"  ✅ 选定 {len(hvg_genes)} 个高变基因（在两个数据集中都存在）")
    
    # 强制对齐
    adata_ref = adata_ref[:, hvg_genes].copy()
    adata_query = adata_query[:, hvg_genes].copy()
    
    print(f"  ✅ HVG 对齐后 Reference: {adata_ref.n_obs} cells × {adata_ref.n_vars} genes")
    print(f"  ✅ HVG 对齐后 Query: {adata_query.n_obs} cells × {adata_query.n_vars} genes")
    
    # 1.6 Z-score 标准化：使用 Reference 的统计量
    print("\n[1.6] Z-score 标准化（使用 Reference 的均值/方差）...")
    
    # 计算 Reference 的统计量
    ref_mean = adata_ref.X.mean(axis=0)
    ref_std = adata_ref.X.std(axis=0)
    ref_std[ref_std == 0] = 1.0
    
    # 标准化 Reference
    X_ref_scaled = (adata_ref.X - ref_mean) / ref_std
    X_ref_scaled = np.clip(X_ref_scaled, -10, 10)
    adata_ref.X = X_ref_scaled
    
    # 标准化 Query（使用 Reference 的统计量）
    X_query_scaled = (adata_query.X - ref_mean) / ref_std
    X_query_scaled = np.clip(X_query_scaled, -10, 10)
    adata_query.X = X_query_scaled
    
    print(f"  Reference 缩放范围: [{X_ref_scaled.min():.2f}, {X_ref_scaled.max():.2f}]")
    print(f"  Query 缩放范围: [{X_query_scaled.min():.2f}, {X_query_scaled.max():.2f}]")
    
    # 1.7 使用原始 UMAP（关键修正）
    print("\n[1.7] 使用 10k 的原始 UMAP 地图...")
    Y_ref = Y_ref_original  # 直接使用原始 UMAP
    print(f"  ✅ 使用原始 UMAP: X=[{Y_ref[:, 0].min():.2f}, {Y_ref[:, 0].max():.2f}], Y=[{Y_ref[:, 1].min():.2f}, {Y_ref[:, 1].max():.2f}]")
    
    # 归一化 UMAP
    Y_mean = Y_ref.mean(0)
    Y_std = Y_ref.std(0)
    Y_ref_norm = (Y_ref - Y_mean) / Y_std
    
    print(f"  归一化后: X=[{Y_ref_norm[:, 0].min():.2f}, {Y_ref_norm[:, 0].max():.2f}], Y=[{Y_ref_norm[:, 1].min():.2f}, {Y_ref_norm[:, 1].max():.2f}]")
    
    # 保存原始 UMAP 到 adata_ref
    adata_ref.obsm['X_umap'] = Y_ref
    
    # 1.8 保存预处理参数
    print("\n[1.8] 保存预处理参数...")
    np.save(f"{SAVE_DIR}/ref_mean.npy", ref_mean)
    np.save(f"{SAVE_DIR}/ref_std.npy", ref_std)
    np.save(f"{SAVE_DIR}/Y_mean.npy", Y_mean)
    np.save(f"{SAVE_DIR}/Y_std.npy", Y_std)
    
    with open(f"{SAVE_DIR}/hvg_genes.pkl", 'wb') as f:
        pickle.dump(hvg_genes, f)
    
    # 保存处理后的数据
    adata_ref.write_h5ad(f"{SAVE_DIR}/pbmc10k_reference_processed.h5ad")
    adata_query.write_h5ad(f"{SAVE_DIR}/pbmc68k_query_processed.h5ad")
    
    print(f"  ✅ 参数已保存到: {SAVE_DIR}")
    
    return (
        torch.FloatTensor(adata_ref.X), torch.FloatTensor(Y_ref_norm),
        torch.FloatTensor(adata_query.X),
        adata_ref, adata_query, (Y_mean, Y_std)
    )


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


class Decoder(nn.Module):
    def __init__(self, latent_dim=2, output_dim=2000):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, output_dim)
        )
    
    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, latent_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, z):
        return self.net(z)


# ==========================================
# 阶段2: 训练 AAE
# ==========================================
def train():
    print("\n" + "=" * 80)
    print("阶段2: 在 10k Reference 上训练 Target-Distribution AAE")
    print("=" * 80)
    
    # 1. 数据同一度量衡
    X_ref, Y_ref, X_query, adata_ref, adata_query, (Y_mean, Y_std) = harmonize_data()
    
    # 2. 创建 DataLoader
    print("\n[2.1] 创建 DataLoader...")
    train_dataset = TensorDataset(X_ref, Y_ref)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    print(f"  训练批次数: {len(train_loader)}")
    print(f"  ⚠️  Query (68k) 数据不参与训练，仅用于最终验证")
    
    # 3. 初始化模型
    print("\n[2.2] 初始化模型...")
    input_dim = X_ref.shape[1]
    print(f"  实际输入维度: {input_dim}")
    encoder = Encoder(input_dim=input_dim).to(DEVICE)
    decoder = Decoder(output_dim=input_dim).to(DEVICE)
    discriminator = Discriminator().to(DEVICE)
    
    opt_enc = optim.Adam(encoder.parameters(), lr=LR)
    opt_dec = optim.Adam(decoder.parameters(), lr=LR)
    opt_disc = optim.Adam(discriminator.parameters(), lr=LR)
    
    criterion_mse = nn.MSELoss()
    criterion_bce = nn.BCELoss()
    
    print(f"  Device: {DEVICE}")
    print(f"  Input dim: {input_dim}")
    print(f"  Latent dim: 2")
    
    # 4. 训练循环
    print("\n[2.3] 开始训练...")
    print("=" * 80)
    
    for epoch in range(EPOCHS):
        encoder.train()
        decoder.train()
        discriminator.train()
        
        epoch_loss_recon = 0
        epoch_loss_adv = 0
        epoch_loss_proj = 0
        epoch_loss_disc = 0
        
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            
            # Train Discriminator
            opt_disc.zero_grad()
            z_fake = encoder(x_batch).detach()
            
            real_labels = torch.ones(BATCH_SIZE, 1).to(DEVICE)
            fake_labels = torch.zeros(BATCH_SIZE, 1).to(DEVICE)
            
            loss_d_real = criterion_bce(discriminator(y_batch), real_labels)
            loss_d_fake = criterion_bce(discriminator(z_fake), fake_labels)
            
            loss_d = (loss_d_real + loss_d_fake) / 2
            loss_d.backward()
            opt_disc.step()
            
            epoch_loss_disc += loss_d.item()
            
            # Train Generator
            opt_enc.zero_grad()
            opt_dec.zero_grad()
            
            z_pred = encoder(x_batch)
            x_recon = decoder(z_pred)
            
            loss_recon = criterion_mse(x_recon, x_batch)
            loss_adv = criterion_bce(discriminator(z_pred), real_labels)
            loss_proj = criterion_mse(z_pred, y_batch)
            
            # 增加 projection loss 权重
            total_loss = loss_recon * 1.0 + loss_adv * 0.1 + loss_proj * 20.0
            
            total_loss.backward()
            opt_enc.step()
            opt_dec.step()
            
            epoch_loss_recon += loss_recon.item()
            epoch_loss_adv += loss_adv.item()
            epoch_loss_proj += loss_proj.item()
        
        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            avg_recon = epoch_loss_recon / len(train_loader)
            avg_adv = epoch_loss_adv / len(train_loader)
            avg_proj = epoch_loss_proj / len(train_loader)
            avg_disc = epoch_loss_disc / len(train_loader)
            
            print(f"Epoch {epoch:3d}/{EPOCHS}: "
                  f"Recon={avg_recon:.4f} | "
                  f"Adv={avg_adv:.4f} | "
                  f"Proj={avg_proj:.4f} | "
                  f"Disc={avg_disc:.4f}")
    
    print("\n" + "=" * 80)
    print("✅ 训练完成！模型已冻结")
    print("=" * 80)
    
    # 5. 保存模型
    print("\n[2.4] 保存模型...")
    torch.save(encoder.state_dict(), f"{SAVE_DIR}/encoder.pth")
    torch.save(decoder.state_dict(), f"{SAVE_DIR}/decoder.pth")
    torch.save(discriminator.state_dict(), f"{SAVE_DIR}/discriminator.pth")
    print(f"  ✅ 模型已保存到: {SAVE_DIR}")
    
    # 6. 验证 Reference 学习效果
    print("\n[2.5] 验证 Reference 学习效果...")
    encoder.eval()
    with torch.no_grad():
        Z_ref_pred_norm = encoder(X_ref.to(DEVICE)).cpu().numpy()
        Z_ref_pred = Z_ref_pred_norm * Y_std + Y_mean
    
    Y_ref_original = Y_ref.numpy() * Y_std + Y_mean
    
    mse = np.mean((Z_ref_pred - Y_ref_original)**2)
    corr_x = pearsonr(Z_ref_pred[:, 0], Y_ref_original[:, 0])[0]
    corr_y = pearsonr(Z_ref_pred[:, 1], Y_ref_original[:, 1])[0]
    
    print(f"  Reference 重建质量:")
    print(f"    MSE: {mse:.4f}")
    print(f"    相关性 X: {corr_x:.4f}")
    print(f"    相关性 Y: {corr_y:.4f}")
    
    if mse < 5.0 and corr_x > 0.90 and corr_y > 0.90:
        print(f"  ✅✅✅ 完美！Reference 地图已建立")
        quality_flag = "EXCELLENT"
    elif mse < 10.0 and corr_x > 0.85 and corr_y > 0.85:
        print(f"  ✅✅ 优秀！Reference 学习效果很好")
        quality_flag = "GOOD"
    else:
        print(f"  ⚠️  警告：Reference 学习效果一般，可能需要调整超参数")
        quality_flag = "POOR"
    
    # 保存 Reference 预测结果
    adata_ref.obsm['X_aae'] = Z_ref_pred
    adata_ref.write_h5ad(f"{SAVE_DIR}/pbmc10k_reference_with_aae.h5ad")
    
    # 保存质量标记
    with open(f"{SAVE_DIR}/training_quality.txt", 'w') as f:
        f.write(f"MSE: {mse:.4f}\n")
        f.write(f"Corr_X: {corr_x:.4f}\n")
        f.write(f"Corr_Y: {corr_y:.4f}\n")
        f.write(f"Quality: {quality_flag}\n")
    
    print(f"\n✅ 阶段2完成！准备进入阶段3（Zero-shot投射 68k → 10k）")
    print("=" * 80)
    
    return quality_flag


if __name__ == '__main__':
    quality = train()
    
    if quality == "POOR":
        print("\n⚠️⚠️⚠️ 警告：训练质量不佳，请检查参数或数据！")
        exit(1)
