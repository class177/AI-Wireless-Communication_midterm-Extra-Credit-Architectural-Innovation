import torch
import torch.nn as nn
import torch.optim as optim
from model import DADT_CsiNet # 假設你將前面的模型定義存為 model.py

def nmse_loss(x_hat, x):
    """Normalized Mean Squared Error Loss"""
    num = torch.sum((x - x_hat)**2, dim=(1, 2, 3))
    den = torch.sum(x**2, dim=(1, 2, 3))
    return torch.mean(num / den)

def train():
    # 1. 超參數設置
    latent_dim = 512
    epochs = 50
    batch_size = 16
    learning_rate = 1e-4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. 初始化模型與優化器
    model = DADT_CsiNet(latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 3. 模擬數據加載器 (實際使用時請替換為你的 Dataset)
    # 假設數據形狀為 (Batch, Seq_len, 2, 32, 32)
    dummy_loader = [(torch.randn(batch_size, 10, 2, 32, 32),) for _ in range(20)]

    print("Starting Training...")
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in dummy_loader:
            optimizer.zero_grad()
            
            csi_seq = batch[0].to(device) # (B, S, 2, 32, 32)
            seq_len = csi_seq.size(1)
            
            # 初始化隱藏狀態
            history_z = []
            batch_loss = 0
            
            # 遍歷時間序列 (模擬實時反饋)
            for t in range(seq_len):
                h_t_target = csi_seq[:, t, :, :, :]
                
                # 準備歷史特徵 (Seq, B, Dim)
                hist_tensor = torch.stack(history_z) if history_z else torch.zeros(1, batch_size, latent_dim).to(device)
                
                # 前向傳播
                h_t_hat, z_t_hat, d_t = model(h_t_target, hist_tensor)
                
                # 計算損失: NMSE + 輔助多普勒預測損失 (這裡簡化為 NMSE)
                loss = nmse_loss(h_t_hat, h_t_target)
                
                batch_loss += loss
                history_z.append(z_t_hat)
                if len(history_z) > 5: history_z.pop(0) # 保持滑動窗口
            
            batch_loss = batch_loss / seq_len
            batch_loss.backward()
            optimizer.step()
            total_loss += batch_loss.item()
            
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(dummy_loader):.6f}")

    # 保存權重
    torch.save(model.state_dict(), "dadt_csinet_v1.pth")
    print("Model saved as dadt_csinet_v1.pth")

if __name__ == "__main__":
    train()
