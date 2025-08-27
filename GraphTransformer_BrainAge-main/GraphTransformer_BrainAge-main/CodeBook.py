import torch
import torch.nn as nn
import torch.nn.functional as F


class CodeBook(nn.Module):
    def __init__(self, code_size=8192, code_dim=8, beta=0.25):
        """
        Args:
            code_size: 码本中编码的数量（论文中为8192）
            code_dim: 每个编码的维度（论文中为8）
            beta: 量化损失的权重（平衡重构损失与量化损失）
        """
        super().__init__()
        self.code_size = code_size
        self.code_dim = code_dim
        self.beta = beta

        # 初始化码本（随机正态分布）
        self.codebook = nn.Embedding(code_size, code_dim)
        self.codebook.weight.data.uniform_(-1.0 / code_size, 1.0 / code_size)

    def forward(self, z):
        """
        将连续特征z映射到离散编码
        Args:
            z: 输入特征，形状为(batch_size, num_regions, feature_dim)
               （例如：(32, 90, 128)，32个样本，90个脑区，每个128维特征）
        Returns:
            quantized_z: 量化后的特征
            loss: 包含重构损失和量化损失的总损失
            indices: 每个特征对应的码本索引（用于可视化或分析）
        """
        # 调整维度：(batch_size, num_regions, feature_dim) → (batch_size * num_regions, feature_dim)
        z_flat = z.reshape(-1, self.code_dim)  # 假设feature_dim已通过投影层降至code_dim

        # 计算特征与码本中每个编码的L2距离：(N, code_size)
        distances = torch.sum(z_flat ** 2, dim=1, keepdim=True) + \
                    torch.sum(self.codebook.weight ** 2, dim=1) - \
                    2 * torch.matmul(z_flat, self.codebook.weight.t())

        # 找到距离最近的编码索引
        indices = torch.argmin(distances, dim=1)  # (N,)
        quantized_flat = self.codebook(indices)  # (N, code_dim)

        # 计算量化损失（VQ损失）
        loss = self.beta * F.mse_loss(z_flat.detach(), quantized_flat) + \
               F.mse_loss(z_flat, quantized_flat.detach())

        # 直通估计器（stop-gradient）：避免码本更新影响特征提取
        quantized_flat = z_flat + (quantized_flat - z_flat).detach()

        # 恢复原始形状：(batch_size, num_regions, code_dim)
        quantized_z = quantized_flat.reshape(z.shape)
        indices = indices.reshape(z.shape[0], z.shape[1])  # (batch_size, num_regions)

        return quantized_z, loss, indices