import torch
from model import DADT_CsiNet
import time

def evaluate():
    # 1. 設置
    latent_dim = 512
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. 載入模型
    model = DADT_CsiNet(latent_dim).to(device)
    model.load_state_dict(torch.load("dadt_csinet_v1.pth"))
    model.eval()

    # 3. 準備測試數據 (模擬單一序列)
    test_seq = torch.randn(1, 20, 2, 32, 32).to(device) 
    
    history_z = []
    all_nmse = []
    
    print("Testing on High Mobility Scenario...")
    
    start_time = time.time()
    with torch.no_grad():
        for t in range(test_seq.size(1)):
            h_t_target = test_seq[:, t, :, :, :]
            hist_tensor = torch.stack(history_z) if history_z else torch.zeros(1, 1, latent_dim).to(device)
            
            # 推論
            h_t_hat, z_t_hat, d_t = model(h_t_target, hist_tensor)
            
            # 計算 NMSE (dB)
            mse = torch.mean((h_t_target - h_t_hat)**2)
            pwr = torch.mean(h_t_target**2)
            nmse_db = 10 * torch.log10(mse / pwr)
            
            all_nmse.append(nmse_db.item())
            history_z.append(z_t_hat)
            if len(history_z) > 5: history_z.pop(0)

            print(f"Time {t:02d} | NMSE: {nmse_db.item():.2f} dB | Doppler Indicator: {d_t.item():.4f}")

    end_time = time.time()
    avg_nmse = sum(all_nmse) / len(all_nmse)
    print("-" * 30)
    print(f"Average NMSE: {avg_nmse:.2f} dB")
    print(f"Average Inference Time per frame: {(end_time - start_time)/20*1000:.2f} ms")

if __name__ == "__main__":
    evaluate()
