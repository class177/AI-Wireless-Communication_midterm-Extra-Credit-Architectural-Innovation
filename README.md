# DA-DT CsiNet: Doppler-Aware Delta Transformer CsiNet

DA-DT CsiNet is an innovative architecture designed to replace CsiNet-LSTM for CSI feedback in massive MIMO systems. It features an **asymmetric UE-BS design** that minimizes the computational burden on the User Equipment (UE) while effectively exploiting temporal correlations in high-mobility environments.

## 🌟 Key Features

*   **Asymmetric Design**: UE performs lightweight spatial compression, while the Base Station (BS) handles complex temporal modeling and reconstruction.
*   **Delta Feedback**: Reduces redundancy by feeding back only the difference ($\Delta z_t$) between current and previous latent features.
*   **Doppler-Aware Gating**: Adaptively adjusts temporal fusion weights based on a Doppler indicator ($d_t$), enhancing robustness across varying channel speeds.
*   **Transformer-Inspired Fusion**: Replaces recurrent units with Causal Temporal Convolutions and Lightweight Self-Attention for better scalability and performance.

---

## 🏗️ Architecture

### UE Side (Lightweight)
1.  **Encoder**: Uses Depthwise Separable Convolutions (DWConv) to extract latent features $z_t$ from CSI matrix $H_t$.
2.  **Delta Module**: Computes $\Delta z_t = z_t - \hat{z}_{t-1}$ to transmit temporal differences.
3.  **Doppler Head**: Estimates the channel variation level $d_t$.
4.  **Quantization**: Compresses $\{\Delta z_t, d_t\}$ for efficient feedback.

### BS Side (Heavyweight)
1.  **Recovery**: Dequantizes $\Delta \hat{z}_t$ and restores $\hat{z}_t = \hat{z}_{t-1} + \Delta \hat{z}_t$.
2.  **Temporal Fusion**: 
    *   **Causal Conv**: Local temporal modeling.
    *   **Gated Attention**: Uses $d_t$ to focus on recent frames (High Doppler) or long-term history (Low Doppler).
3.  **Decoder**: A residual CNN structure that reconstructs the final CSI matrix $\hat{H}_t$.

---

## 🚀 Training Strategy

The model follows a **Curriculum Training** strategy:
1.  **Phase 1**: Train a single-frame encoder-decoder.
2.  **Phase 2**: Integrate the delta feedback mechanism.
3.  **Phase 3**: Train the full Doppler-aware temporal fusion model.

**Loss Function**:
Includes Reconstruction Loss (NMSE), Temporal Consistency Loss, and an optional Auxiliary Doppler Prediction Loss.

---

## 🔬 Ablation Studies

*   **Delta vs. Full Feedback**: Verifies redundancy reduction and UE FLOPs savings.
*   **Doppler-Aware Gating**: Validates robustness in rapidly time-varying channels (Low/Medium/High Doppler).
*   **Module Trade-offs**: Comparison between LSTM, Temporal Conv only, and the proposed Attention-based fusion.

---

## 📊 Evaluation Metrics
*   **NMSE**: Normalized Mean Squared Error.
*   **Feedback Overhead**: Total bits transmitted per feedback.
*   **Complexity**: FLOPs count, specifically focusing on UE-side efficiency.
