#!/usr/bin/env python3
"""
Target-Distribution AAE for Pancreas Dataset
核心创新：
1. Discriminator 使用真实 UMAP 分布作为先验（不是 GMM）
2. 80/20 Train/Test Split 验证 Zero-shot Projection 能力
"""

import torch
import torch.nn as nn
import torch.optim as optim
import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import issparse
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr
import os

# ==========================================
# 配置
# ==========================================
DATA_PATH = "data/human_pancreas_norm_complexBatch.h5ad"
BATCH_SIZE = 256
LR = 0.0002
EPOCHS = 200
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==========================================
# 数据处理
# ==========================================
def load_and_split_pancreas(path, test_size=0.2):
    """
    加载 Pancreas 数据并进行 80/20 划分
    关键：只在训练集上计算 UMAP 和归一化统计量
    """
    print(f"{'='*80}")
    print(f"🔄 加载 Pancreas 数据: {path}")
    print(f"{'='*80}")
    
    adata = sc.read_h5ad(path)
    print(f"原始数据: {adata.n_obs} cells × {adata.n_vars} genes")
    
    # 处理稀疏矩阵
    if issparse(adata.X):
        print("转换稀疏矩阵...")
        adata.X = adata.X.toarray()
    
    # 筛选高变基因
    print("✂️ 筛选 Top 2000 高变基因...")
    sc.pp.highly_variable_genes(adata, n_top_genes=2000, subset=True)
    print(f"筛选后: {adata.n_obs} cells × {adata.n_vars} genes")
    
    # Z-score 标准化
    print("📊 标准化表达矩阵...")
    sc.pp.scale(adata, max_value=10)
    
    # 80/20 划分
    print(f"\n🔀 划分数据集 (Train: {int((1-test_size)*100)}%, Test: {int(test_size*100)}%)...")
    indices = np.arange(adata.n_obs)
    train_idx, test_idx = train_test_split(
        indices, 
        test_size=test_size, 
        random_state=42,
        stratify=adata.obs['celltype'] if 'celltype' in adata.obs else None
    )
    
    adata_train = adata[train_idx].copy()
    adata_test = adata[test_idx].copy()
    
    print(f"训练集: {adata_train.n_obs} cells")
    print(f"测试集: {adata_test.n_obs} cells")
    
    # 只在训练集上计算标准 UMAP（关键！）
    print("\n🗺️ 在训练集上构建标准 UMAP 参考系...")
    sc.pp.pca(adata_train)
    sc.pp.neighbors(adata_train)
    sc.tl.umap(adata_train)
    
    # 提取训练集的 UMAP 并归一化
    Y_train = adata_train.obsm['X_umap']
    Y_mean = Y_train.mean(0)
    Y_std = Y_train.std(0)
    Y_train_norm = (Y_train - Y_mean) / Y_std
    
    print(f"训练集 UMAP 范围: X=[{Y_train[:, 0].min():.2f}, {Y_train[:, 0].max():.2f}], Y=[{Y_train[:, 1].min():.2f}, {Y_train[:, 1].max():.2f}]")
    print(f"归一化后: X=[{Y_train_norm[:, 0].min():.2f}, {Y_train_norm[:, 0].max():.2f}], Y=[{Y_train_norm[:, 1].min():.2f}, {Y_train_norm[:, 1].max():.2f}]")
    
    # 提取表达矩阵
    X_train = adata_train.X
    X_test = adata_test.X
    
    # 测试集：在真实场景中，测试集没有 UMAP
    # 为了验证，我们使用 ingest 方法将测试集投射到训练集的 UMAP 空间
    print("\n🔮 使用 ingest 将测试集投射到训练集的 UMAP 空间（仅用于验证）...")
    
    # 使用 scanpy 的 ingest 功能：将测试集映射到训练集的坐标系
    sc.tl.ingest(adata_test, adata_train, obs='celltype')
    
    Y_test = adata_test.obsm['X_umap']  # 现在测试集的 UMAP 在训练集的坐标系中
    Y_test_norm = (Y_test - Y_mean) / Y_std
    
    print(f"测试集参考 UMAP 范围: X=[{Y_test[:, 0].min():.2f}, {Y_test[:, 0].max():.2f}], Y=[{Y_test[:, 1].min():.2f}, {Y_test[:, 1].max():.2f}]")
    print(f"✅ 测试集现在在训练集的坐标系中，Mirror Bug 已修复")
    
    # 检查细胞类型分布
    if 'celltype' in adata.obs:
        print(f"\n📊 细胞类型分布:")
        print(f"训练集: {adata_train.obs['celltype'].value_counts().to_dict()}")
        print(f"测试集: {adata_test.obs['celltype'].value_counts().to_dict()}")
    
    return (
        torch.FloatTensor(X_train), torch.FloatTensor(Y_train_norm),
        torch.FloatTensor(X_test), torch.FloatTensor(Y_test_norm),
        adata_train, adata_test, (Y_mean, Y_std)
    )


# ==========================================
# 模型定义
# ==========================================
class Encoder(nn.Module):
    """Encoder: Gene Expression (2000D) -> UMAP Coordinates (2D)"""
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
    """Decoder: UMAP Coordinates (2D) -> Gene Expression (2000D)"""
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
    """
    Discriminator: 区分 Encoder 输出 vs 真实 UMAP 分布
    关键：Real samples 来自真实 UMAP，不是 GMM
    """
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
# 训练
# ==========================================
def train():
    # 1. 加载数据
    X_train, Y_train, X_test, Y_test, adata_train, adata_test, (Y_mean, Y_std) = \
        load_and_split_pancreas(DATA_PATH)
    
    # 创建 DataLoader
    train_dataset = TensorDataset(X_train, Y_train)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    # 2. 初始化模型
    input_dim = X_train.shape[1]
    encoder = Encoder(input_dim=input_dim).to(DEVICE)
    decoder = Decoder(output_dim=input_dim).to(DEVICE)
    discriminator = Discriminator().to(DEVICE)
    
    # 优化器
    opt_enc = optim.Adam(encoder.parameters(), lr=LR)
    opt_dec = optim.Adam(decoder.parameters(), lr=LR)
    opt_disc = optim.Adam(discriminator.parameters(), lr=LR)
    
    criterion_mse = nn.MSELoss()
    criterion_bce = nn.BCELoss()
    
    print(f"\n{'='*80}")
    print(f"🚀 开始 Target-Distribution AAE 训练")
    print(f"{'='*80}")
    print(f"Device: {DEVICE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LR}")
    print(f"{'='*80}\n")
    
    # 训练循环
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
            
            # ================================================================
            # Train Discriminator
            # ================================================================
            opt_disc.zero_grad()
            
            # Real samples: 真实 UMAP 坐标（Target-Distribution Prior）
            z_fake = encoder(x_batch).detach()
            
            real_labels = torch.ones(BATCH_SIZE, 1).to(DEVICE)
            fake_labels = torch.zeros(BATCH_SIZE, 1).to(DEVICE)
            
            loss_d_real = criterion_bce(discriminator(y_batch), real_labels)
            loss_d_fake = criterion_bce(discriminator(z_fake), fake_labels)
            
            loss_d = (loss_d_real + loss_d_fake) / 2
            loss_d.backward()
            opt_disc.step()
            
            epoch_loss_disc += loss_d.item()
            
            # ================================================================
            # Train Generator (Encoder + Decoder)
            # ================================================================
            opt_enc.zero_grad()
            opt_dec.zero_grad()
            
            z_pred = encoder(x_batch)
            x_recon = decoder(z_pred)
            
            # Reconstruction loss
            loss_recon = criterion_mse(x_recon, x_batch)
            
            # Adversarial loss (欺骗 Discriminator)
            loss_adv = criterion_bce(discriminator(z_pred), real_labels)
            
            # Projection loss (强监督)
            loss_proj = criterion_mse(z_pred, y_batch)
            
            # Total loss
            # 权重策略：Pancreas 聚类清晰，平衡三个 loss
            total_loss = loss_recon * 1.0 + loss_adv * 0.1 + loss_proj * 10.0
            
            total_loss.backward()
            opt_enc.step()
            opt_dec.step()
            
            epoch_loss_recon += loss_recon.item()
            epoch_loss_adv += loss_adv.item()
            epoch_loss_proj += loss_proj.item()
        
        # 打印进度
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
    
    print(f"\n{'='*80}")
    print("✅ 训练完成！")
    print(f"{'='*80}\n")
    
    # ==========================================
    # 验证：测试集投射
    # ==========================================
    print(f"{'='*80}")
    print("🔮 验证测试集投射质量（Zero-shot Projection）")
    print(f"{'='*80}\n")
    
    encoder.eval()
    with torch.no_grad():
        # 预测训练集
        Z_train_pred_norm = encoder(X_train.to(DEVICE)).cpu().numpy()
        Z_train_pred = Z_train_pred_norm * Y_std + Y_mean
        
        # 预测测试集（关键：模型从未见过这些细胞）
        Z_test_pred_norm = encoder(X_test.to(DEVICE)).cpu().numpy()
        Z_test_pred = Z_test_pred_norm * Y_std + Y_mean
    
    # 计算测试集指标
    Y_test_original = Y_test.numpy() * Y_std + Y_mean
    
    mse = np.mean((Z_test_pred - Y_test_original)**2)
    corr_x = pearsonr(Z_test_pred[:, 0], Y_test_original[:, 0])[0]
    corr_y = pearsonr(Z_test_pred[:, 1], Y_test_original[:, 1])[0]
    
    print(f"📊 测试集投射质量:")
    print(f"  MSE: {mse:.4f}")
    print(f"  相关性 X: {corr_x:.4f}")
    print(f"  相关性 Y: {corr_y:.4f}")
    
    if mse < 1.0 and corr_x > 0.95 and corr_y > 0.95:
        print(f"  ✅✅✅ 完美！Zero-shot Projection 成功！")
    elif mse < 5.0 and corr_x > 0.85 and corr_y > 0.85:
        print(f"  ✅✅ 优秀！投射质量很高")
    elif mse < 20.0 and corr_x > 0.7 and corr_y > 0.7:
        print(f"  ✅ 良好！投射质量可接受")
    else:
        print(f"  ⚠️  投射质量一般，可能需要调整超参数")
    
    # ==========================================
    # 可视化
    # ==========================================
    print(f"\n{'='*80}")
    print("🎨 生成对比图...")
    print(f"{'='*80}\n")
    
    # 保存到 adata
    adata_train.obsm['X_aae'] = Z_train_pred
    adata_test.obsm['X_aae'] = Z_test_pred
    adata_test.obsm['X_umap'] = Y_test_original  # 保存参考 UMAP
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 第一行：训练集
    # 1. 训练集真实 UMAP
    sc.pl.embedding(adata_train, basis='X_umap', color='celltype', 
                    ax=axes[0, 0], show=False, title='Train: Ground Truth UMAP')
    
    # 2. 训练集 AAE 预测
    sc.pl.embedding(adata_train, basis='X_aae', color='celltype',
                    ax=axes[0, 1], show=False, title='Train: AAE Prediction')
    
    # 3. 训练集散点图对比
    axes[0, 2].scatter(adata_train.obsm['X_umap'][:, 0], 
                      adata_train.obsm['X_umap'][:, 1],
                      c='lightgray', s=1, alpha=0.5, label='Ground Truth')
    axes[0, 2].scatter(Z_train_pred[:, 0], Z_train_pred[:, 1],
                      c='blue', s=1, alpha=0.5, label='AAE Prediction')
    axes[0, 2].set_title('Train: Overlay')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 第二行：测试集（关键验证）
    # 4. 测试集参考 UMAP
    sc.pl.embedding(adata_test, basis='X_umap', color='celltype',
                    ax=axes[1, 0], show=False, title='Test: Reference UMAP')
    
    # 5. 测试集 AAE 投射
    sc.pl.embedding(adata_test, basis='X_aae', color='celltype',
                    ax=axes[1, 1], show=False, title='Test: AAE Projection (Zero-shot)')
    
    # 6. 测试集散点图对比
    axes[1, 2].scatter(Y_test_original[:, 0], Y_test_original[:, 1],
                      c='lightgray', s=1, alpha=0.5, label='Reference')
    axes[1, 2].scatter(Z_test_pred[:, 0], Z_test_pred[:, 1],
                      c='red', s=1, alpha=0.5, label='AAE Projection')
    axes[1, 2].set_title(f'Test: Overlay (MSE={mse:.2f}, Corr=({corr_x:.2f}, {corr_y:.2f}))')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("pancreas_aae_result.png", dpi=150, bbox_inches='tight')
    print("✅ 结果已保存为 pancreas_aae_result.png")
    
    # 保存模型
    os.makedirs('checkpoints/pancreas_aae', exist_ok=True)
    torch.save(encoder.state_dict(), 'checkpoints/pancreas_aae/encoder.pth')
    torch.save(decoder.state_dict(), 'checkpoints/pancreas_aae/decoder.pth')
    torch.save(discriminator.state_dict(), 'checkpoints/pancreas_aae/discriminator.pth')
    
    # 保存归一化参数
    np.save('checkpoints/pancreas_aae/Y_mean.npy', Y_mean)
    np.save('checkpoints/pancreas_aae/Y_std.npy', Y_std)
    
    print("✅ 模型已保存到 checkpoints/pancreas_aae/")
    
    print(f"\n{'='*80}")
    print("🎉 实验完成！")
    print(f"{'='*80}")
    print("\n关键结论：")
    print(f"  1. 训练集学习效果：查看第一行图（Train）")
    print(f"  2. 测试集投射效果：查看第二行图（Test）")
    print(f"  3. 如果测试集的红点准确落在灰色参考点的对应位置，")
    print(f"     则证明模型具备 Zero-shot Projection 能力！")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    if not os.path.exists(DATA_PATH):
        print(f"❌ 找不到文件: {DATA_PATH}")
        print(f"请确保文件路径正确")
    else:
        train()
