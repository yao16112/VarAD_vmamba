import torch
import torch.nn as nn
from .nepa_mamba_cuda import ViTNepaEmbeddings, ViTNepaConfig

# === 关键：导入官方 Mamba ===
try:
    from mamba_ssm import Mamba

    print(">> [Info] Using official CUDA-accelerated Mamba.")
except ImportError:
    raise ImportError("请确保已安装 mamba_ssm: `pip install mamba-ssm causal-conv1d`")


class MambaLayer(nn.Module):
    """
    包装官方 Mamba Block，增加 Norm 和 Residual
    Structure: Input -> Norm -> Mamba -> Residual -> Output
    """

    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mixer = Mamba(
            d_model=dim,  # Model dimension d_model
            d_state=d_state,  # SSM state expansion factor
            d_conv=d_conv,  # Local convolution width
            expand=expand,  # Block expansion factor
        )

    def forward(self, x):
        # x: [Batch, Seq_Len, Dim]
        # 官方 Mamba 也是接收 [B, L, D]
        return x + self.mixer(self.norm(x))


class ContinuousMamba(nn.Module):
    def __init__(
            self,
            image_size=1024,
            patch_size=16,
            dim=384,
            depth=6,
            noise_std=0.02
    ):
        super().__init__()
        self.noise_std = noise_std

        # 1. NEPA Embedding (特征提取)
        nepa_config = ViTNepaConfig(image_size=image_size, patch_size=patch_size, hidden_size=dim)
        self.embedding_layer = ViTNepaEmbeddings(nepa_config, use_mask_token=False)

        # 2. Mamba Backbone (官方 CUDA 加速版)
        # 堆叠多个带残差的 Mamba Layer
        self.backbone = nn.Sequential(
            *[MambaLayer(dim=dim, d_state=16, d_conv=4, expand=2) for _ in range(depth)],
            nn.LayerNorm(dim)  # 最后的 Norm
        )

        # 3. Regression Head (回归预测)
        self.head = nn.Linear(dim, dim)

    def forward(self, images):
        # step 1: 提取连续特征 (Ground Truth)
        # [FIX] embedding_layer 只返回一个 tensor，不需要 _, 解包
        target_features = self.embedding_layer(images, bool_masked_pos=None)

        # 如果万一它返回的是一个元组 (tensor,)，做一个安全检查
        if isinstance(target_features, tuple):
            target_features = target_features[0]

        # ========================================================
        # [关键修复]：自动检测并修复丢失的 Batch 维度 (Batch Size = 1 时)
        # ========================================================
        if target_features.dim() == 2:
            target_features = target_features.unsqueeze(0)
        # ========================================================

        # step 2: 噪声注入 (Noise Injection)
        if self.training:
            noise = torch.randn_like(target_features) * self.noise_std
            noisy_input = target_features + noise
        else:
            noisy_input = target_features

        # step 3: 序列建模 (CUDA Mamba)
        hidden_states = self.backbone(noisy_input)

        # step 4: 预测
        predicted_features = self.head(hidden_states)

        return predicted_features, target_features