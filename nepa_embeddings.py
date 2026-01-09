import torch
import torch.nn as nn
import collections.abc
from typing import Optional


# === 1. 简单的配置类 (替代原文件中的 ViTNepaConfig) ===
class ViTNepaConfig:
    def __init__(
            self,
            image_size=224,  # 输入图片大小
            patch_size=16,  # Patch 大小
            num_channels=3,  # 输入通道数 (RGB)
            hidden_size=768,  # 特征维度 (Embedding Dim)
            hidden_dropout_prob=0.0,  # Dropout 概率
    ):
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.hidden_size = hidden_size
        self.hidden_dropout_prob = hidden_dropout_prob


# === 2. Patch Embeddings (负责把图片切块变成向量) ===
class ViTNepaPatchEmbeddings(nn.Module):
    """
    This class turns `pixel_values` of shape `(batch_size, num_channels, height, width)` into the initial
    `hidden_states` (patch embeddings) of shape `(batch_size, seq_length, hidden_size)` to be consumed by a
    Transformer.
    """

    def __init__(self, config: ViTNepaConfig):
        super().__init__()
        image_size, patch_size = config.image_size, config.patch_size
        num_channels, hidden_size = config.num_channels, config.hidden_size

        image_size = image_size if isinstance(image_size, collections.abc.Iterable) else (image_size, image_size)
        patch_size = patch_size if isinstance(patch_size, collections.abc.Iterable) else (patch_size, patch_size)
        # 计算 Patch 数量
        num_patches = (image_size[1] // patch_size[1]) * (image_size[0] // patch_size[0])
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.num_patches = num_patches

        # 核心卷积层：用 Conv2d 实现 Patch 切分和线性映射
        self.projection = nn.Conv2d(num_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, pixel_values: torch.Tensor, interpolate_pos_encoding: bool = False) -> torch.Tensor:
        batch_size, num_channels, height, width = pixel_values.shape
        if num_channels != self.num_channels:
            raise ValueError(
                "Make sure that the channel dimension of the pixel values match with the one set in the configuration."
                f" Expected {self.num_channels} but got {num_channels}."
            )
        # Flatten: [B, C, H, W] -> [B, E, L] -> [B, L, E]
        embeddings = self.projection(pixel_values).flatten(2).transpose(1, 2)
        return embeddings


# === 3. Embeddings 容器 (包含 CLS Token 和 Dropout) ===
class ViTNepaEmbeddings(nn.Module):
    """
    Construct the CLS token, patch embeddings, and (optional) mask token.
    Positional information is expected to be handled with RoPE inside attention.
    """

    def __init__(self, config: ViTNepaConfig, use_mask_token: bool = False):
        super().__init__()

        self.cls_token = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        # 如果需要做 Masked Image Modeling，可以使用 mask_token，但在你的回归任务中通常设为 False
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size)) if use_mask_token else None

        self.patch_embeddings = ViTNepaPatchEmbeddings(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.patch_size = config.patch_size
        self.config = config

    def forward(
            self,
            pixel_values: torch.Tensor,
            position_ids: Optional[torch.LongTensor] = None,
            bool_masked_pos: Optional[torch.BoolTensor] = None,
            interpolate_pos_encoding: bool = False,
    ) -> torch.Tensor:
        batch_size, _, height, width = pixel_values.shape
        # 1. 获取 Patch 特征
        embeddings = self.patch_embeddings(pixel_values, interpolate_pos_encoding=False)

        # 2. 保留一份干净的作为 Target (embeddings_clean)
        embeddings_clean = embeddings

        # 3. (可选) 处理 Mask 逻辑
        if bool_masked_pos is not None:
            seq_length = embeddings.shape[1]
            mask_tokens = self.mask_token.expand(batch_size, seq_length, -1)
            mask = bool_masked_pos.unsqueeze(-1).type_as(mask_tokens)
            embeddings = embeddings * (1.0 - mask) + mask_tokens * mask

        # 4. 加上 [CLS] Token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)
        embeddings_clean = torch.cat((cls_tokens, embeddings_clean), dim=1)

        embeddings = self.dropout(embeddings)

        # 返回：(用于输入的特征, 用于计算Loss的干净特征)
        return embeddings, embeddings_clean