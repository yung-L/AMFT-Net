import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from torch import Tensor

def clip_gradient(optimizer, grad_clip):
    for group in optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def adjust_lr(optimizer, init_lr, epoch, decay_rate=0.1, decay_epoch=30):
    decay = decay_rate ** (epoch // decay_epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = decay*init_lr
        lr=param_group['lr']
    return lr


# utils.py

import torch
import torch.nn as nn
import math

class Channel_Attention_Module_Conv(nn.Module):
    """ 
    Standard Channel Attention Module (like in CBAM, but with 1D Conv inspired by ECA-Net).
    This is a robust and verified implementation.
    """
    def __init__(self, channels, gamma=2, b=1):
        super(Channel_Attention_Module_Conv, self).__init__()
        # Dynamically calculate kernel size for 1D convolution
        kernel_size = int(abs((math.log(channels, 2) + b) / gamma))
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_x = self.avg_pool(x)
        max_x = self.max_pool(x)
                
        avg_out = self.conv(avg_x.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        max_out = self.conv(max_x.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        
        channel_map_weights = self.sigmoid(avg_out + max_out)
        
        # 应用注意力
        x_enhanced = x * channel_map_weights
        
        # 返回增强后的特征 和 原始的权重图
        return x_enhanced, channel_map_weights

class Spatial_Attention_Module(nn.Module):
    """ 
    Standard Spatial Attention Module (SAM).
    This is a robust and verified implementation.
    """
    def __init__(self, kernel_size=7): # <--- 看这里！正确地定义了 kernel_size 参数
        super(Spatial_Attention_Module, self).__init__()

        assert isinstance(kernel_size, int), "kernel_size must be an integer"
        assert kernel_size % 2 == 1, "kernel size must be an odd number"
        
        padding = (kernel_size - 1) // 2
        
        self.conv = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=kernel_size, stride=1, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        concatenated = torch.cat([avg_out, max_out], dim=1)
        attention_map = self.conv(concatenated)
        spatial_map_weights = self.sigmoid(attention_map)
        
        # 只返回权重图，应用在MCM_Enhanced中进行
        return spatial_map_weights

# In utils.py

import numpy as np

def cal_fmeasure(pred_binary, gt_binary, beta2=0.3):
    """
    计算F-measure, Precision, 和 Recall。

    Args:
        pred_binary (np.ndarray): 二值预测图。
        gt_binary (np.ndarray): 二值真值图。
        beta2 (float): F-measure的beta平方值，默认为0.3。

    Returns:
        tuple: (max_f, precision, recall)
    """
    # 确保输入是二值的 (0或1)
    pred_binary = (pred_binary > 0).astype(np.float32)
    gt_binary = (gt_binary > 0).astype(np.float32)

    # 避免除以零
    if gt_binary.sum() == 0:
        if pred_binary.sum() == 0:
            return 1.0, 1.0, 1.0 # 如果gt和pred都为空，则认为完美匹配
        else:
            return 0.0, 0.0, 1.0 # 如果gt为空但pred不空，则precision为0
    
    tp = (pred_binary * gt_binary).sum()
    
    precision = tp / (pred_binary.sum() + 1e-6)
    recall = tp / (gt_binary.sum() + 1e-6)
    
    f_score = (1 + beta2) * precision * recall / (beta2 * precision + recall + 1e-6)
    
    # 处理NaN值
    if np.isnan(f_score): f_score = 0.0
    if np.isnan(precision): precision = 0.0
    if np.isnan(recall): recall = 0.0
        
    return f_score, precision, recall

def detailed_cal_miou(pred_map, gt_map, num_classes, ignore_index=255):
    """
    一个更详细的mIoU计算函数。
    返回:
        - mean_iou (float): 平均IoU
        - iou_per_class (numpy array): 每个类别的IoU, 形状为 (num_classes,)
    """
    pred_map = pred_map.flatten()
    gt_map = gt_map.flatten()
    
    # 过滤掉ignore_label
    mask = (gt_map >= 0) & (gt_map < num_classes) & (gt_map != ignore_index)
    
    # 计算混淆矩阵
    confusion_matrix = np.bincount(
        num_classes * gt_map[mask].astype(int) + pred_map[mask], 
        minlength=num_classes**2
    ).reshape(num_classes, num_classes)
    
    # 从混淆矩阵计算IoU
    intersection = np.diag(confusion_matrix)
    ground_truth_set = confusion_matrix.sum(axis=1)
    predicted_set = confusion_matrix.sum(axis=0)
    union = ground_truth_set + predicted_set - intersection
    
    # 计算每个类别的IoU，避免除以0
    # 将分母为0的情况下的iou设为nan，这样在计算平均值时会被忽略
    iou_per_class = np.full(num_classes, np.nan, dtype=np.float32)
    non_zero_union_mask = union > 0
    iou_per_class[non_zero_union_mask] = intersection[non_zero_union_mask] / union[non_zero_union_mask]

    # 计算mIoU (忽略gt中从未出现过的类别)
    # np.nanmean 会自动忽略nan值
    mean_iou = np.nanmean(iou_per_class)
    
    return mean_iou, iou_per_class



class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # logits: (B, C, H, W), targets: (B, H, W)
        # 1. 将logits转换为概率
        probs = F.softmax(logits, dim=1)
        
        # 2. 获取前景类别的概率图
        #    假设番茄是类别1
        foreground_probs = probs[:, 1, :, :]
        
        # 3. 将整数标签转换为one-hot编码，并获取前景的mask
        #    或者更简单地，直接判断
        foreground_targets = (targets == 1).float()

        # 4. 计算交集和并集
        intersection = (foreground_probs * foreground_targets).sum()
        union_sum = foreground_probs.sum() + foreground_targets.sum()
        
        dice_score = (2. * intersection + self.smooth) / (union_sum + self.smooth)
        
        return 1 - dice_score

