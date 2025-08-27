import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import Data
from ConvNet import Feature_Extraction
from CodeBook import CodeBook


def train_codebook():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 50
    batch_size = 32

    # 1. 数据和模型
    dataset = Data.MRIDataset('./data/MRI')
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    cae = Feature_Extraction(nChannels=16).to(device)
    projection = nn.Linear(128, 8).to(device)  # 128→8维
    codebook = CodeBook(code_size=8192, code_dim=8).to(device)

    # 2. 优化器和损失
    optimizer = optim.Adam(
        list(cae.parameters()) + list(projection.parameters()) + list(codebook.parameters()),
        lr=3e-4  # 论文中CAE学习率3e-4
    )
    recon_criterion = nn.MSELoss()  # 特征重构损失

    # 3. 训练
    cae.train()
    codebook.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for mri, _ in dataloader:
            mri = mri.to(device)
            optimizer.zero_grad()

            # 提取特征并聚合脑区特征
            feature_map = cae.extract_features(mri)  # (B, 128, 6, 7, 6)
            region_features = utils.align_feature_to_region(feature_map, spatial_weights)  # (B, 90, 128)

            # 投影+量化
            projected = projection(region_features)  # (B, 90, 8)
            quantized, vq_loss, _ = codebook(projected)

            # 总损失 = 特征重构损失 + 量化损失
            recon_loss = recon_criterion(quantized, projected)  # 量化特征与投影特征的差异
            loss = recon_loss + vq_loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(dataloader):.4f}")

    # 保存模型
    os.makedirs('./trained/CodeBook', exist_ok=True)
    torch.save(codebook.state_dict(), './trained/CodeBook/codebook.pth')
    torch.save(projection.state_dict(), './trained/CodeBook/projection.pth')


if __name__ == '__main__':
    train_codebook()