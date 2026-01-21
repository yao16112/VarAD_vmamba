import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter

# 导入模块
from .vssm import VSSM
from .vision_tokenizer import VisionTokenizer
from .dino_vision_tokenizer import VisionTokenizer as DINOVisionTokenizer


# ==========================================
# 1. 分割损失函数 (Focal + Tversky + L1)
# ==========================================
class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, smooth=1e-6):
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1)
        TP = (pred * target).sum()
        FP = ((1 - target) * pred).sum()
        FN = (target * (1 - pred)).sum()
        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        return 1 - tversky


class SegLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.tversky = TverskyLoss(alpha=0.7, beta=0.3)

    def forward(self, pred, target):
        # 1. Focal Loss
        pos_weight = torch.tensor([50.0], device=pred.device)
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none', pos_weight=pos_weight)
        pt = torch.exp(-bce)
        focal_loss = (0.5 * (1 - pt) ** 2 * bce).mean()

        # 2. Tversky Loss
        tversky_loss = self.tversky(pred, target)

        # 3. L1 Loss
        pred_sigmoid = torch.sigmoid(pred)
        background_mask = (target == 0).float()
        bg_loss = (pred_sigmoid * background_mask).sum() / (background_mask.sum() + 1e-6)

        return focal_loss + tversky_loss + 0.05 * bg_loss


class AnomalyMamba(nn.Module):
    def __init__(self,
                 backbone,
                 norm=False,
                 hierarchies=[1, 2, 3],
                 depths=[2, 2],
                 bos_length=4,
                 valid_path=0,
                 pred_next_n=8,
                 image_size=256,
                 lambda_spatial=1.,
                 learnable_bos=True,
                 use_pe=True,
                 is_proj=True,
                 use_path_weights=True,
                 cache_data=None,
                 adapter=['linear'],
                 use_noise_prediction=True,  # ========== 新增：是否使用噪声预测 ==========
                 ):
        super(AnomalyMamba, self).__init__()

        self.image_size = image_size
        self.norm = norm
        self.use_noise_prediction = use_noise_prediction  # ========== 保存模式 ==========

        # 损失函数
        self.criterion = SegLoss()

        # 初始化 Tokenizer (特征提取器)
        if backbone.count('DINO') > 0 or backbone.count('dinov2') > 0:
            self.tokenizer = DINOVisionTokenizer(backbone=backbone, hierarchies=hierarchies, norm=norm, adapter=adapter)
        else:
            self.tokenizer = VisionTokenizer(backbone=backbone, hierarchies=hierarchies,
                                             norm=norm, is_proj=is_proj, image_size=image_size)
            
        if torch.cuda.is_available():
            self.tokenizer = self.tokenizer.cuda()
            if cache_data is not None:
                cache_data = cache_data.cuda()
            else:
                # 生成虚拟数据
                cache_data = torch.randn(1, 3, image_size, image_size).cuda()
        
        # 获取各层特征维度
        dims = self.tokenizer.target_dimension

        # ============================================================
        # ====== 修复步骤 2: 开启 Autocast (混合精度) 以满足 xFormers ======
        # ============================================================
        # xFormers 必须在 fp16/bf16 下运行，否则报错
        with torch.no_grad():
            # 检测是否支持 bfloat16 (RTX 6000 Ada 支持)，否则用 float16
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                x = self.tokenizer(cache_data)
        # ========== 修改：初始化 VSSM ==========
        self.vssm = nn.ModuleList()
        n_blocks = 1

        for indx, d in enumerate(dims):
            vssm_temp = nn.Sequential(*[
                VSSM(
                    depths=depths,
                    dims=d,
                    pred_next_n=pred_next_n // (2 ** indx),
                    valid_path=valid_path,
                    learnable_bos=learnable_bos,
                    use_pe=use_pe,
                    cache_data=x[indx],
                    use_path_weights=use_path_weights,
                    mode='noise_prediction' if use_noise_prediction else 'normal',  # ========== 关键修改 ==========
                ) for _ in range(n_blocks)
            ])
            self.vssm.append(vssm_temp)

        # ========== 如果不使用噪声预测，保留原有的 mask_heads（向后兼容）==========
        if not use_noise_prediction:
            self.mask_heads = nn.ModuleList()
            for d in dims:
                self.mask_heads.append(nn.Linear(d, 1))

        self.lambda_spatial = lambda_spatial

    # ==========================================
    # 2. 噪声注入与 Mask 生成 (保持不变)
    # ==========================================
    def inject_token_noise(self, x):
        if not self.training:
            # 验证/推理模式：返回原图和全黑Mask
            B, C, H, W = x.shape
            return x, torch.zeros(B, 1, H, W, device=x.device)

        B, C, H, W = x.shape
        device = x.device

        # 复制副本
        x_noisy = x.clone()
        # 初始化全黑 Mask [B, 1, H, W]
        gt_mask = torch.zeros(B, 1, H, W, device=device)

        # --- Batch Mixing: 决定每个样本的命运 ---
        # 25% 的样本保持完全干净 (负样本)，Mask 为全黑
        clean_mask = torch.rand(B, device=device) < 0.25

        # 生成噪声比例 [0.02, 0.22]
        noise_ratios = torch.rand(B, device=device) * 0.2 + 0.02
        noise_ratios[clean_mask] = 0.0

        # --- 逐样本处理 ---
        for b in range(B):
            if noise_ratios[b] == 0:
                continue  # 干净样本，跳过

            ratio = noise_ratios[b].item()
            strategy = torch.randint(0, 4, (1,)).item()

            # 提取单样本及其Mask切片
            x_curr = x_noisy[b:b + 1]
            x_clean = x[b:b + 1]
            m_curr = gt_mask[b:b + 1]

            if strategy == 0:  # Perlin
                x_noisy[b:b + 1], m_new = self._add_perlin_noise(x_curr, x_clean, ratio)
                m_curr.copy_(torch.max(m_curr, m_new))

            elif strategy == 1:  # Gaussian
                x_noisy[b:b + 1], m_new = self._add_gaussian_noise(x_curr, x_clean, ratio)
                m_curr.copy_(torch.max(m_curr, m_new))

            elif strategy == 2:  # Stripe (划痕)
                x_noisy[b:b + 1], m_new = self._add_stripe_noise(x_curr, x_clean, ratio)
                m_curr.copy_(torch.max(m_curr, m_new))

            else:  # Mixed (混合)
                splits = torch.rand(3, device=device)
                splits = splits / splits.sum()

                # 依次叠加，并累积 Mask
                x_curr, m1 = self._add_perlin_noise(x_curr, x_clean, ratio * splits[0] * 0.8)
                x_curr, m2 = self._add_stripe_noise(x_curr, x_clean, ratio * splits[1] * 0.8)
                x_curr, m3 = self._add_gaussian_noise(x_curr, x_clean, ratio * splits[2] * 0.8)

                x_noisy[b:b + 1] = x_curr
                # 取并集
                total_mask = torch.max(m_curr, m1)
                total_mask = torch.max(total_mask, m2)
                total_mask = torch.max(total_mask, m3)
                m_curr.copy_(total_mask)

        return x_noisy, gt_mask

    # --- 噪声辅助函数 (保持不变) ---
    def _add_perlin_noise(self, x_noisy, x_orig, ratio):
        B, C, H, W = x_noisy.shape
        L = H * W
        device = x_noisy.device
        if ratio <= 0: return x_noisy, torch.zeros(B, 1, H, W, device=device)
        num_pixels = int(L * ratio)
        if num_pixels <= 0: return x_noisy, torch.zeros(B, 1, H, W, device=device)
        freq_h = torch.randint(2, 8, (1,)).item()
        freq_w = torch.randint(2, 8, (1,)).item()
        noise_source = torch.rand(B, 1, freq_h, freq_w, device=device)
        perlin_map = F.interpolate(noise_source, size=(H, W), mode='bicubic', align_corners=False)
        perlin_flat = perlin_map.view(B, -1)
        k = max(1, L - num_pixels)
        val, _ = torch.kthvalue(perlin_flat, k, dim=1, keepdim=True)
        mask = (perlin_flat > val).view(B, 1, H, W).float()
        feat_std = x_orig.std(dim=[2, 3], keepdim=True).clamp(min=1e-6)
        scale = feat_std * (torch.rand(B, 1, 1, 1, device=device) * 1.2 + 0.3)
        noise = torch.randn_like(x_noisy) * scale
        return x_noisy + noise * mask, mask

    def _add_stripe_noise(self, x_noisy, x_orig, ratio):
        B, C, H, W = x_noisy.shape
        device = x_noisy.device
        if ratio <= 0: return x_noisy, torch.zeros(B, 1, H, W, device=device)
        is_h = torch.rand(1).item() > 0.5
        mask = torch.zeros(B, 1, H, W, device=device)
        if is_h:
            num_lines = max(1, int(H * ratio * 2))
            idx = torch.randperm(H, device=device)[:num_lines]
            mask[:, :, idx, :] = 1.0
        else:
            num_lines = max(1, int(W * ratio * 2))
            idx = torch.randperm(W, device=device)[:num_lines]
            mask[:, :, :, idx] = 1.0
        feat_std = x_orig.std(dim=[2, 3], keepdim=True).clamp(min=1e-6)
        scale = feat_std * (torch.rand(B, 1, 1, 1, device=device) * 1.5 + 0.5)
        noise = torch.randn_like(x_noisy) * scale
        return x_noisy + noise * mask, mask

    def _add_gaussian_noise(self, x_noisy, x_orig, ratio):
        B, C, H, W = x_noisy.shape
        L = H * W
        device = x_noisy.device
        if ratio <= 0: return x_noisy, torch.zeros(B, 1, H, W, device=device)
        num_tokens = int(L * ratio)
        if num_tokens <= 0: return x_noisy, torch.zeros(B, 1, H, W, device=device)
        x_flat = x_noisy.view(B, C, L).permute(0, 2, 1).contiguous()
        rand_scores = torch.rand(B, L, device=device)
        _, indices = torch.topk(rand_scores, num_tokens, dim=1)
        mask_flat = torch.zeros(B, 1, L, device=device)
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(-1, num_tokens)
        mask_flat[batch_idx, 0, indices] = 1.0
        feat_std = x_orig.std()
        scale = feat_std * (torch.rand(B, 1, 1, device=device) * 1.2 + 0.3)
        noise = torch.randn(B, num_tokens, C, device=device) * scale
        x_flat[batch_idx, indices] = x_flat[batch_idx, indices] + noise
        x_new = x_flat.permute(0, 2, 1).view(B, C, H, W)
        mask = mask_flat.view(B, 1, H, W)
        return x_new, mask

    # ==========================================
    # 3. 前向传播 (Forward) - 修改
    # ==========================================
    def forward(self, x):
        # 1. 提取干净特征
        clean_patches = self.tokenizer(x)

        if self.use_noise_prediction:
            # ========== 噪声预测模式 ==========
            all_pred_noise = []
            all_pred_masks = []
            all_gt_noise = []
            all_gt_masks = []

            for indx, clean_patch in enumerate(clean_patches):
                if self.training:
                    # 加噪
                    noisy_patch, gt_mask = self.inject_token_noise(clean_patch)

                    # 计算真实噪声（监督信号）
                    gt_noise = noisy_patch - clean_patch  # [B, C, H, W]

                    # Mamba 处理加噪特征 + 预测噪声
                    for vssm_block in self.vssm[indx]:
                        pred_noise, pred_mask = vssm_block(noisy_patch, return_noise=True)

                    all_gt_noise.append(gt_noise)
                    all_gt_masks.append(gt_mask)
                else:
                    # 推理时：没有加噪
                    for vssm_block in self.vssm[indx]:
                        pred_noise, pred_mask = vssm_block(clean_patch, return_noise=True)

                    gt_noise = torch.zeros_like(pred_noise)
                    gt_mask = torch.zeros_like(pred_mask)
                    all_gt_noise.append(gt_noise)
                    all_gt_masks.append(gt_mask)

                all_pred_noise.append(pred_noise)
                all_pred_masks.append(pred_mask)

            return all_pred_noise, all_pred_masks, all_gt_noise, all_gt_masks

        else:
            # ========== 原有模式（向后兼容）==========
            gt_masks_list = []
            pred_masks_list = []

            for indx, patch in enumerate(clean_patches):
                if self.training:
                    input_patch, gt_mask = self.inject_token_noise(patch)
                else:
                    input_patch = patch
                    gt_mask = torch.zeros(patch.shape[0], 1, patch.shape[2], patch.shape[3], device=patch.device)

                feat_out = self.vssm[indx](input_patch)

                B, C, H, W = feat_out.shape
                feat_permuted = feat_out.permute(0, 2, 3, 1)  # [B, H, W, C]

                logits = self.mask_heads[indx](feat_permuted)
                pred_mask = logits.permute(0, 3, 1, 2)

                pred_masks_list.append(pred_mask)
                gt_masks_list.append(gt_mask)

            return gt_masks_list, pred_masks_list

    # ==========================================
    # 4. 损失计算 - 修改
    # ==========================================
    def cal_loss(self, outputs):
        """
        自动识别输出格式并计算损失

        Args:
            outputs: forward() 的返回值
                噪声预测模式: (pred_noise_list, pred_mask_list, gt_noise_list, gt_mask_list)
                原有模式: (gt_mask_list, pred_mask_list)
        """
        if self.use_noise_prediction:
            # ========== 噪声预测模式 ==========
            pred_noise_list, pred_mask_list, gt_noise_list, gt_mask_list = outputs

            total_loss = 0
            for pred_noise, pred_mask, gt_noise, gt_mask in zip(
                    pred_noise_list, pred_mask_list, gt_noise_list, gt_mask_list
            ):
                # 1. 噪声预测损失（主任务）
                noise_loss = F.mse_loss(pred_noise, gt_noise)

                # 2. Mask 损失（辅助任务）
                mask_loss = self.criterion(pred_mask, gt_mask)

                # 3. 稀疏性正则（可选）
                sparsity_loss = pred_noise.abs().mean()

                # 4. 组合
                total_loss += (
                        2.0 * noise_loss +  # 噪声预测是主任务
                        1.0 * mask_loss +  # Mask 预测是辅助
                        0.1 * sparsity_loss  # 鼓励稀疏性
                )

            return total_loss

        else:
            # ========== 原有模式 ==========
            gt_list, pred_list = outputs
            total_loss = 0
            for gt, pred in zip(gt_list, pred_list):
                total_loss += self.criterion(pred, gt)
            return total_loss

    # ==========================================
    # 5. 生成异常图 (Inference) - 修改
    # ==========================================
    @torch.no_grad()
    def cal_am(self, outputs):
        """
        从输出生成异常图

        Args:
            outputs: forward() 的返回值

        Returns:
            am_np_list: 异常图列表
        """
        if self.use_noise_prediction:
            # ========== 噪声预测模式 ==========
            pred_noise_list, pred_mask_list, _, _ = outputs

            anomaly_map_list = []

            # 使用噪声强度作为异常分数
            for pred_noise in pred_noise_list:
                # 计算噪声的 L2 范数
                noise_magnitude = pred_noise.norm(dim=1, keepdim=True)  # [B, 1, H, W]

                # 上采样到原始图像尺寸
                noise_magnitude = F.interpolate(
                    noise_magnitude,
                    size=(self.image_size, self.image_size),
                    mode='bilinear',
                    align_corners=False
                )
                anomaly_map_list.append(noise_magnitude)

        else:
            # ========== 原有模式 ==========
            _, pred_list = outputs

            anomaly_map_list = []
            for p in pred_list:
                prob = torch.sigmoid(p)
                prob = F.interpolate(prob, size=(self.image_size, self.image_size),
                                     mode='bilinear', align_corners=False)
                anomaly_map_list.append(prob)

        # 多尺度平均
        anomaly_map = torch.mean(torch.stack(anomaly_map_list), dim=0)
        am_np = anomaly_map.squeeze(1).cpu().numpy()

        # 高斯平滑
        am_np_list = []
        for i in range(am_np.shape[0]):
            am_np[i] = gaussian_filter(am_np[i], sigma=1.5)

            if np.sum(np.isnan(am_np[i])) > 0:
                print(f'error: {np.sum(np.isnan(am_np[i]))} values are NaN')
            am_np_list.append(am_np[i])

        return am_np_list

    # ========== 占位函数（向后兼容）==========
    def _cal_loss(self, a, b):
        return 0

    def _cal_am(self, a, b):
        return a