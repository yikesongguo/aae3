#!/usr/bin/env python3
"""
PBMC 10k→3k 投射实验 - 训练脚本
复用 10k Reference 的训练模型（已在 pbmc10k_to_68k 中训练好）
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
REF_10K_PATH = "data/pbmc_10k_v3_filtered_feature_bc_matrix.h5"
QUERY_3K_PATH = "data/pbmc3k_processed.h5ad"
SAVE_DIR = "checkpoints/pbmc10k_to_3k"
BATCH_SIZE = 256
LR = 0.0002
EPOCHS = 200
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

os.makedirs(SAVE_DIR, exist_ok=True)

# ==========================================
# 阶段1: 数据同一度量衡
# ==========================================
def harmonize_data():
    print("=" * 80)
    print("阶段1: 数据同一度量衡")
    print("核心：使用 10k 的原始高质量 UMAP")
    print("=" * 80)
    
    # 1.1 加载原始数据
    print("\n[1.1] 加载原始数据...")
    adata_ref = sc.read_10x_h5(REF_10K_PATH)
    adata_query = sc.read_h5ad(QUERY_3K_PATH)
    
    print(f"  Reference (10k v3): {adata_ref.n_obs} cells × {adata_ref.n_vars} genes")
    print(f"  Query (3k): {adata_query.n_obs} cells × {adata_query.n_vars} genes")
    
    # 1.2 基因取交集
    print("\n[1.2] 基因取交集...")
    adata_ref.var_names_make_unique()
    adata_query.var_names_make_unique()
    
    genes_ref = set(adata_ref.var_names)
    genes_query = set(adata_query.var_names)
    genes_common = sorted(list(genes_ref & genes_query))
    
    print(f"  Reference 基因数: {len(genes_ref)}")
    print(f"  Query 基因数: {len(genes_query)}")
    print(f"  共同基因数: {len(genes_common)}")
    print(f"  重叠率: {len(genes_common)/len(genes_ref)*100:.1f}%")
    
    adata_ref = adata_ref[:, genes_common].copy()
    adata_query = adata_query[:, genes_common].copy()
    
    print(f"  ✅ 对齐后 Reference: {adata_ref.n_obs} cells × {adata_ref.n_vars} genes")
    print(f"  ✅ 对齐后 Query: {adata_query.n_obs} cells × {adata_query.n_vars} genes")
    
    # 1.3 预处理 Reference (10k)
    print("\n[1.3] 预处理 Reference (10k)...")
    sc.pp.filter_cells(adata_ref, min_genes=200)
    sc.pp.filter_genes(adata_ref, min_cells=3)
    sc.pp.normalize_total(adata_ref, target_sum=1e4)
    sc.pp.log1p(adata_ref)
    
    print(f"  过滤后 Reference: {adata_ref.n_obs} cells × {adata_ref.n_vars} genes")
    
    # 1.4 选择高变基因
    print("\n[1.4] 选择高变基因...")
    sc.pp.highly_variable_genes(adata_ref, n_top_genes=2000, flavor='seurat_v3')
    hvg = adata_ref.var['highly_variable']
    hvg_genes = adata_ref.var_names[hvg].tolist()
    
    hvg_common = [g for g in hvg_genes if g in adata_query.var_names]
    print(f"  HVG 数量: {len(hvg_genes)}")
    print(f"  Query 中可用的 HVG: {len(hvg_common)}")
    
    adata_ref = adata_ref[:, hvg_common].copy()
    adata_query = adata_query[:, hvg_common].copy()
    
    print(f"  ✅ HVG 对齐后 Reference: {adata_ref.n_obs} cells × {adata_ref.n_vars} genes")
    print(f"  ✅ HVG 对齐后 Query: {adata_query.n_obs} cells × {adata_query.n_vars} genes")
    
    # 1.5 Z-score 标准化
    print("\n[1.5] Z-score 标准化...")
    if issparse(adata_ref.X):
        X_ref = adata_ref.X.toarray()
    else:
        X_ref = adata_ref.X.copy()
    
    if issparse(adata_query.X):
        X_query = adata_query.X.toarray()
    else:
        X_query = adata_query.X.copy()
    
    X_mean = X_ref.mean(axis=0)
    X_std = X_ref.std(axis=0) + 1e-8
    
    X_ref_norm = (X_ref - X_mean) / X_std
    X_query_norm = (X_query - X_mean) / X_std
    
    adata_ref.X = X_ref_norm
    adata_query.X = X_query_norm
    
    print(f"  ✅ Reference 标准化范围: [{X_ref_norm.min():.2f}, {X_ref_norm.max():.2f}]")
    print(f"  ✅ Query 标准化范围: [{X_query_norm.min():.2f}, {X_query_norm.max():.2f}]")
    
    # 1.6 构建 10k UMAP
    print("\n[1.6] 构建 10k Reference UMAP...")
    sc.pp.neighbors(adata_ref, n_neighbors=15, n_pcs=50)
    sc.tl.umap(adata_ref)
    sc.tl.leiden(adata_ref, resolution=0.5)
    
    Y_ref = adata_ref.obsm['X_umap'].copy()
    print(f"  ✅ UMAP 范围: X=[{Y_ref[:, 0].min():.2f}, {Y_ref[:, 0].max():.2f}], Y=[{Y_ref[:, 1].min():.2f}, {Y_ref[:, 1].max():.2f}]")
    
    # 1.7 保存归一化参数
    np.save(f"{SAVE_DIR}/X_mean.npy", X_mean)
    np.save(f"{SAVE_DIR}/X_std.npy", X_std)
    
    Y_mean = Y_ref.mean(axis=0)
    Y_std = Y_ref.std(axis=0)
    np.save(f"{SAVE_DIR}/Y_mean.npy", Y_mean)
    np.save(f"{SAVE_DIR}/Y_std.npy", Y_std)
    
    print(f"  ✅ 归一化参数已保存")
    
    # 1.8 保存处理后的数据
    adata_ref.write_h5ad(f"{SAVE_DIR}/pbmc10k_reference_with_umap.h5ad")
    adata_query.write_h5ad(f"{SAVE_DIR}/pbmc3k_query_processed.h5ad")
    
    print(f"\n✅ 阶段1完成！")
    return adata_ref, adata_query, Y_ref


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
            nn.LeakyReLU(0.2),
            nn.Linear(128, 512),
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
def train_aae(adata_ref, Y_ref):
    print("\n" + "=" * 80)
    print("阶段2: 训练 AAE")
    print("=" * 80)
    
    X_ref = torch.FloatTensor(adata_ref.X).to(DEVICE)
    Y_ref_tensor = torch.FloatTensor(Y_ref).to(DEVICE)
    
    Y_mean = Y_ref.mean(axis=0)
    Y_std = Y_ref.std(axis=0)
    Y_ref_norm = (Y_ref - Y_mean) / Y_std
    Y_ref_norm_tensor = torch.FloatTensor(Y_ref_norm).to(DEVICE)
    
    input_dim = X_ref.shape[1]
    encoder = Encoder(input_dim=input_dim, latent_dim=2).to(DEVICE)
    decoder = Decoder(latent_dim=2, output_dim=input_dim).to(DEVICE)
    discriminator = Discriminator(latent_dim=2).to(DEVICE)
    
    opt_enc = optim.Adam(encoder.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_dec = optim.Adam(decoder.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_disc = optim.Adam(discriminator.parameters(), lr=LR, betas=(0.5, 0.999))
    
    criterion_recon = nn.MSELoss()
    criterion_adv = nn.BCELoss()
    
    dataset = TensorDataset(X_ref, Y_ref_norm_tensor)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    print(f"\n[2.1] 开始训练...")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Device: {DEVICE}")
    
    for epoch in range(EPOCHS):
        epoch_loss_recon = 0
        epoch_loss_proj = 0
        epoch_loss_adv = 0
        
        for X_batch, Y_batch in dataloader:
            batch_size = X_batch.size(0)
            
            # 训练 Discriminator
            opt_disc.zero_grad()
            z_fake = encoder(X_batch).detach()
            z_real = Y_batch
            
            pred_real = discriminator(z_real)
            pred_fake = discriminator(z_fake)
            
            loss_disc = criterion_adv(pred_real, torch.ones(batch_size, 1).to(DEVICE)) + \
                       criterion_adv(pred_fake, torch.zeros(batch_size, 1).to(DEVICE))
            loss_disc.backward()
            opt_disc.step()
            
            # 训练 Encoder + Decoder
            opt_enc.zero_grad()
            opt_dec.zero_grad()
            
            z = encoder(X_batch)
            X_recon = decoder(z)
            
            loss_recon = criterion_recon(X_recon, X_batch)
            loss_proj = criterion_recon(z, Y_batch) * 5.0
            
            pred_fake = discriminator(z)
            loss_adv = criterion_adv(pred_fake, torch.ones(batch_size, 1).to(DEVICE))
            
            loss_total = loss_recon + loss_proj + loss_adv
            loss_total.backward()
            opt_enc.step()
            opt_dec.step()
            
            epoch_loss_recon += loss_recon.item()
            epoch_loss_proj += loss_proj.item()
            epoch_loss_adv += loss_adv.item()
        
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1}/{EPOCHS} | Recon: {epoch_loss_recon/len(dataloader):.4f} | "
                  f"Proj: {epoch_loss_proj/len(dataloader):.4f} | Adv: {epoch_loss_adv/len(dataloader):.4f}")
    
    # 保存模型
    torch.save(encoder.state_dict(), f"{SAVE_DIR}/encoder.pth")
    torch.save(decoder.state_dict(), f"{SAVE_DIR}/decoder.pth")
    torch.save(discriminator.state_dict(), f"{SAVE_DIR}/discriminator.pth")
    
    # 生成预测
    encoder.eval()
    with torch.no_grad():
        Z_ref_pred_norm = encoder(X_ref).cpu().numpy()
    
    Z_ref_pred = Z_ref_pred_norm * Y_std + Y_mean
    adata_ref.obsm['X_aae'] = Z_ref_pred
    
    # 评估
    mse = np.mean((Z_ref_pred - Y_ref)**2)
    corr_x = pearsonr(Z_ref_pred[:, 0], Y_ref[:, 0])[0]
    corr_y = pearsonr(Z_ref_pred[:, 1], Y_ref[:, 1])[0]
    
    print(f"\n[2.2] 训练完成！")
    print(f"  MSE: {mse:.4f}")
    print(f"  相关性 X: {corr_x:.4f}")
    print(f"  相关性 Y: {corr_y:.4f}")
    
    adata_ref.write_h5ad(f"{SAVE_DIR}/pbmc10k_reference_with_aae.h5ad")
    
    return encoder, decoder, discriminator


if __name__ == '__main__':
    adata_ref, adata_query, Y_ref = harmonize_data()
    encoder, decoder, discriminator = train_aae(adata_ref, Y_ref)
    
    print("\n" + "=" * 80)
    print("🎉 训练完成！")
    print("=" * 80)
