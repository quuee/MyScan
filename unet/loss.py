# loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# 文字/线条（边缘）	2.0	强制模型精确还原边缘
# 彩色标记/高饱和区域	1.8	保留荧光笔、红笔批注等
# 中等亮度区域	1.0	正常权重
# 纯白背景	0.8	降低其对 loss 的影响

class WeightedL1Loss(nn.Module):
    def __init__(self, base_weight=1.0, text_weight=2.0, color_weight=1.8):
        super(WeightedL1Loss, self).__init__()
        self.base_weight = base_weight
        self.text_weight = text_weight
        self.color_weight = color_weight

    def create_weight_map(self, target):
        """
        动态生成权重图：基于 target (clean image) 的边缘和颜色丰富度
        """
        with torch.no_grad():
            # 转灰度
            gray = 0.299 * target[:, 0] + 0.587 * target[:, 1] + 0.114 * target[:, 2]  # (B, H, W)

            # Sobel 边缘检测
            sobel_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32, device=target.device).view(1,1,3,3)
            sobel_y = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32, device=target.device).view(1,1,3,3)

            grad_x = F.conv2d(gray.unsqueeze(1), sobel_x, padding=1).squeeze(1)
            grad_y = F.conv2d(gray.unsqueeze(1), sobel_y, padding=1).squeeze(1)
            edge_map = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
            edge_weight = torch.sigmoid((edge_map - edge_map.mean(dim=[1,2], keepdim=True)) * 5) \
                        * (self.text_weight - self.base_weight) + self.base_weight

            # 颜色丰富性
            color_var = torch.var(target, dim=1)
            color_weight = torch.sigmoid((color_var - 0.01) * 50) \
                        * (self.color_weight - self.base_weight) + self.base_weight

            # 白色背景降权
            bg_mask = (gray > 0.95).float()
            final_weight = torch.maximum(edge_weight, color_weight)
            final_weight = torch.where(bg_mask == 1, self.base_weight * 0.8, final_weight)

            return final_weight.unsqueeze(1)  # (B, 1, H, W)

    def forward(self, pred, target):
        weight_map = self.create_weight_map(target)
        l1_loss = torch.abs(pred - target)
        return (weight_map * l1_loss).mean()
