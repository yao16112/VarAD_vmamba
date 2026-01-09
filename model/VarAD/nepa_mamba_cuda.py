import torch
import torch.nn as nn
import collections.abc
from typing import Optional
import math

# 尝试导入 Mamba，如果环境未安装则使用 Linear 替代以防报错
try:
    from mamba_ssm import Mamba
except ImportError:
    print("[Warning] 'mamba_ssm' not found. Using nn.Linear fallback. Performance will be degraded.")
    Mamba = None


# ==========================================
# 1. 配置类 (Config)
# ==========================================
class ViTNepaConfig:
    def __init__(
            self,
            image_size=224,  # 输入图片分辨率
            patch_size=16,  # Patch 大小
            num_channels=3,  # 输入通道数
            hidden_size=768,  # 特征维度
            num_hidden_layers=12,  # 层数
            hidden_dropout_prob=0.0,  # Dropout
    ):
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.hidden_dropout_prob = hidden_dropout_prob


# ==========================================
# 2. Patch Embeddings
# ==========================================
class ViTNepaPatchEmbeddings(nn.Module):
    """
    将图片 (B, C, H, W) 切分为 Patch 并映射为 Embedding (B, L, E)
    """

    def __init__(self, config: ViTNepaConfig):
        super().__init__()
        image_size, patch_size = config.image_size, config.patch_size
        num_channels, hidden_size = config.num_channels, config.hidden_size

        image_size = image_size if isinstance(image_size, collections.abc.Iterable) else (image_size, image_size)
        patch_size = patch_size if isinstance(patch_size, collections.abc.Iterable) else (patch_size, patch_size)

        num_patches = (image_size[1] // patch_size[1]) * (image_size[0] // patch_size[0])
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.num_patches = num_patches

        self.projection = nn.Conv2d(num_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch_size, num_channels, height, width = pixel_values.shape
        if num_channels != self.num_channels:
            raise ValueError(f"Channel mismatch: Expected {self.num_channels}, got {num_channels}.")

        # [B, C, H, W] -> [B, E, H', W'] -> [B, E, L] -> [B, L, E]
        embeddings = self.projection(pixel_values).flatten(2).transpose(1, 2)
        return embeddings


# ==========================================
# 3. Embeddings 容器 (修正版)
# ==========================================
class ViTNepaEmbeddings(nn.Module):
    def __init__(self, config: ViTNepaConfig, use_mask_token: bool = False):
        # 修正点：__init__ 现在接收 use_mask_token 参数
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, config.hidden_size))

        # 如果需要 mask_token 就初始化它，不需要就设为 None
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size)) if use_mask_token else None

        self.patch_embeddings = ViTNepaPatchEmbeddings(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.config = config

    def forward(self, pixel_values: torch.Tensor, bool_masked_pos: Optional[torch.Tensor] = None,
                interpolate_pos_encoding: bool = False) -> torch.Tensor:
        # 修正点：forward 增加了 bool_masked_pos 等参数以防调用报错
        batch_size = pixel_values.shape[0]

        # Patch Embeddings
        embeddings = self.patch_embeddings(pixel_values)  # [B, L, E]

        # 如果传入了 mask 位置并且开启了 mask_token
        if bool_masked_pos is not None and self.mask_token is not None:
            seq_length = embeddings.shape[1]
            mask_tokens = self.mask_token.expand(batch_size, seq_length, -1)
            # 确保 mask 维度匹配
            mask = bool_masked_pos.unsqueeze(-1).type_as(mask_tokens)
            embeddings = embeddings * (1.0 - mask) + mask_tokens * mask

        # 加上 CLS Token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)

        embeddings = self.dropout(embeddings)
        return embeddings

# ==========================================
# 4. Mamba 编码器层 (Encoder Layer)
# ==========================================
class MambaLayer(nn.Module):
    def __init__(self, config: ViTNepaConfig):
        super().__init__()
        self.hidden_size = config.hidden_size

        # Norm Layers
        self.ln1 = nn.LayerNorm(config.hidden_size)
        self.ln2 = nn.LayerNorm(config.hidden_size)

        # Mamba Mixer
        if Mamba is not None:
            self.mixer = Mamba(
                d_model=config.hidden_size,
                d_state=16,
                d_conv=4,
                expand=2
            )
        else:
            # Fallback if Mamba not installed
            self.mixer = nn.Linear(config.hidden_size, config.hidden_size)

        # MLP Block
        self.mlp = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size * 4),
            nn.GELU(),
            nn.Linear(config.hidden_size * 4, config.hidden_size)
        )

    def forward(self, x):
        # x shape: [B, L, E]
        # Mamba Block
        residual = x
        x = self.ln1(x)
        x = self.mixer(x)
        x = residual + x

        # MLP Block
        residual = x
        x = self.ln2(x)
        x = self.mlp(x)
        x = residual + x
        return x


class ViTNepaEncoder(nn.Module):
    def __init__(self, config: ViTNepaConfig):
        super().__init__()
        self.layers = nn.ModuleList([MambaLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(self, hidden_states):
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


# ==========================================
# 5. 主模型 (AnomalyMamba)
# ==========================================
class AnomalyMamba(nn.Module):
    def __init__(self, config: ViTNepaConfig):
        super().__init__()
        self.config = config

        self.embeddings = ViTNepaEmbeddings(config)
        self.encoder = ViTNepaEncoder(config)
        self.norm = nn.LayerNorm(config.hidden_size)

        # Reconstruction Head: [E] -> [Patch_Size * Patch_Size * 3]
        self.head = nn.Linear(config.hidden_size, config.patch_size * config.patch_size * config.num_channels)

    def forward(self, pixel_values):
        # 1. Embedding [B, L+1, E]
        embedding_output = self.embeddings(pixel_values)

        # 2. Encoder [B, L+1, E]
        # 注意：这里我们传入所有 token，包括 CLS
        encoder_outputs = self.encoder(embedding_output)
        encoder_outputs = self.norm(encoder_outputs)

        # 3. Head (只重建 Image Patches, 去掉 CLS token)
        # encoder_outputs[:, 1:, :] -> [B, L, E]
        prediction = self.head(encoder_outputs[:, 1:, :])

        return prediction


# ==========================================
# 6. Trainer / Wrapper 类 (核心修复部分)
# ==========================================
class AnomalyMambaTrainer(nn.Module):
    """
    Trainer 类：封装了模型、Loss计算和 evaluation 方法
    """

    def __init__(self, args):
        super().__init__()
        # 根据 args 初始化配置
        self.config = ViTNepaConfig(
            image_size=args.image_size,
            num_hidden_layers=8  # 可以根据显存调整层数
        )
        self.model = AnomalyMamba(self.config)
        self.mse_loss = nn.MSELoss()

    def patchify(self, imgs):
        """
        将图片 [B, 3, H, W] 转换为 Patch 序列 [B, L, P*P*3] 用于计算 Loss
        """
        p = self.config.patch_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p ** 2 * 3))
        return x

    def unpatchify(self, x):
        """
        将 Patch 序列 [B, L, P*P*3] 还原为图片 [B, 3, H, W] 用于可视化
        """
        p = self.config.patch_size
        h = w = int(x.shape[1] ** 0.5)

        x = x.reshape(shape=(x.shape[0], h, w, p, p, 3))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], 3, h * p, h * p))
        return imgs

    def forward(self, img, **kwargs):
        """
        训练时的前向传播
        """
        # 模型重建
        recon_patches = self.model(img)

        # 目标 Patch
        target_patches = self.patchify(img)

        # 计算 MSE Loss
        loss = self.mse_loss(recon_patches, target_patches)
        return loss, recon_patches

    def evaluation(self, args, config, test_loader):
        """
        测试/验证函数：计算 AUROC
        """
        from sklearn.metrics import roc_auc_score
        import numpy as np

        self.eval()  # 切换模式

        gt_list_px = []
        pr_list_px = []
        gt_list_sp = []
        pr_list_sp = []

        print("Starting evaluation on test set...")

        with torch.no_grad():
            for sample in test_loader:
                img = sample['img'].cuda()

                # 获取 Ground Truth (如果存在)
                if 'img_mask' in sample:
                    gt = sample['img_mask'].cpu().numpy()  # [B, 1, H, W]

                    # 像素级 GT
                    gt_list_px.extend(gt.ravel())

                    # 样本级 GT (只要有一个像素异常，该图即为异常)
                    # reshape -> [B, H*W] -> max -> [B]
                    sample_gt = np.max(gt.reshape(gt.shape[0], -1), axis=1)
                    gt_list_sp.extend(sample_gt)

                # 模型推理
                recon_patches = self.model(img)  # [B, L, P*P*3]

                # 还原为图片
                recon_img = self.unpatchify(recon_patches)  # [B, 3, H, W]

                # 计算异常得分图 (输入 - 重建)^2，并在通道维度取均值
                anomaly_map = torch.mean((img - recon_img) ** 2, dim=1, keepdim=True)  # [B, 1, H, W]

                # 收集预测结果
                # 像素级
                pr_list_px.extend(anomaly_map.cpu().numpy().ravel())

                # 样本级 (取该图中最大的异常分数)
                sample_score = torch.max(anomaly_map.view(anomaly_map.shape[0], -1), dim=1)[0]
                pr_list_sp.extend(sample_score.cpu().numpy())

        # 计算指标
        try:
            # 如果全是正常样本或全是异常样本，roc_auc_score 会报错，加个保护
            if len(set(gt_list_sp)) > 1:
                auroc_sp = roc_auc_score(gt_list_sp, pr_list_sp)
            else:
                auroc_sp = 0.5

            # Pixel AUROC 计算量很大，有时候为了速度可以只算 Sample AUROC
            # 这里简单做个下采样计算，防止内存爆炸
            if len(gt_list_px) > 0:
                # 简单采样每100个点算一次，或者直接全算
                auroc_px = roc_auc_score(gt_list_px[::100], pr_list_px[::100])
            else:
                auroc_px = 0.5

        except Exception as e:
            print(f"[Warning] Metrics calculation failed: {e}")
            auroc_px = 0.5
            auroc_sp = 0.5

        print(f"Evaluation Result -> Pixel-AUROC: {auroc_px:.4f}, Sample-AUROC: {auroc_sp:.4f}")

        self.train()  # 切回训练模式

        # 返回 main.py 需要的字典格式
        return {'pixel_auroc': auroc_px, 'sample_auroc': auroc_sp}


# 实例化接口
def get_model(args):
    return AnomalyMambaTrainer(args)