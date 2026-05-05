import torch
import torch.nn as nn
import kornia.losses

class FeatureFusionLoss(nn.Module):
    """
    计算特征空间中的融合损失，结合了像素级L1损失和结构相似性SSIM损失。
    这个损失函数旨在监督一个融合特征图(fused_feature)在内容和结构上
    都能保持源特征图(rgb_feature, depth_feature)的特性。
    """
    def __init__(self, weight_l1=1.0, weight_ssim=1.5, window_size=5):
        """
        初始化特征融合损失。

        Args:
            weight_l1 (float): L1损失的权重。
            weight_ssim (float): SSIM损失的权重。
            window_size (int): 计算SSIM时使用的窗口大小。必须是奇数。
                               这个值应该小于等于你模型中最浅层（最大）特征图的尺寸。
            data_range (float): 特征值的范围。如果特征经过归一化，通常为1.0。
        """
        super(FeatureFusionLoss, self).__init__()
        self.weight_l1 = weight_l1
        self.weight_ssim = weight_ssim
        
        # 使用'mean' reduction来确保损失值不会因图像大小而剧烈变化
        self.l1_loss = nn.L1Loss(reduction='mean')
        
        # 确保窗口大小是奇数
        if window_size % 2 == 0:
            window_size += 1
        
        # 保存原始窗口大小，以备后续动态调整
        self.base_window_size = window_size
        self.ssim_loss = kornia.losses.SSIMLoss(window_size=self.base_window_size, reduction='mean')

    def forward(self, fused_feature, rgb_feature, depth_feature):
        """
        计算融合损失。

        Args:
            fused_feature (torch.Tensor): 融合后的特征图 (B, C, H, W)。
            rgb_feature (torch.Tensor): 对齐后的RGB特征图 (B, C, H, W)。
            depth_feature (torch.Tensor): 对齐后的深度特征图 (B, C, H, W)。

        Returns:
            torch.Tensor: 计算出的总融合损失标量值。
        """
        # --- 归一化特征到 [0, 1] 范围 ---
        # Sigmoid是一种简单有效的方法，可以处理正负值，并将其压缩到适合SSIM的范围。
        fused_norm = torch.sigmoid(fused_feature)
        rgb_norm = torch.sigmoid(rgb_feature)
        depth_norm = torch.sigmoid(depth_feature)
        
        # --- 计算 L1 损失 ---
        # 惩罚融合特征在像素（特征）值上与源特征的偏差
        loss_l1_rgb = self.l1_loss(fused_norm, rgb_norm)
        loss_l1_depth = self.l1_loss(fused_norm, depth_norm)
        loss_l1 = loss_l1_rgb + loss_l1_depth
                  
        # --- 动态调整 SSIM 窗口大小 ---
        # 确保窗口大小不超过当前特征图的最小边长
        _, _, H, W = fused_feature.shape
        current_win_size = min(self.base_window_size, H, W)
        if current_win_size % 2 == 0:
            current_win_size -= 1
        
        # 只有在窗口有效时才计算SSIM损失
        loss_ssim = torch.tensor(0.0, device=fused_feature.device)
        if current_win_size > 1:
            self.ssim_loss.window_size = current_win_size
            loss_ssim_rgb = self.ssim_loss(fused_norm, rgb_norm)
            loss_ssim_depth = self.ssim_loss(fused_norm, depth_norm)
            loss_ssim = loss_ssim_rgb + loss_ssim_depth
                    
        # --- 加权求和得到最终的融合损失 ---
        total_fusion_loss = self.weight_l1 * loss_l1 + self.weight_ssim * loss_ssim
        
        return total_fusion_loss