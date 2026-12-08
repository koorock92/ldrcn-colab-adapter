"""LDRCN ×4 自訂模型，用一個 GLSKN AttentionBlock 取代 IMDB。

先看 Model.forward，一次處理一幀。再看 forward_sequence，上一幀
回傳的 state 正是下一幀的 state。新影片從全零開始。
"""

import torch
from torch import nn
from torch.nn import functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = 4
        self.input_channels = 1  # Y 通道
        self.hidden_channels = 1
        features = 16
        self.residual_channels = self.scale ** 2

        self.state_extraction = nn.Conv2d(self.hidden_channels, features, 3, padding=1, bias=False)
        self.lr_extraction = nn.Conv2d(self.input_channels, features, 3, padding=1, bias=False)
        self.attention = AttentionBlock(2 * features, group=4)
        self.fusion1 = DepthwiseSeparableConv(2 * features, 16)
        self.fusion2 = DepthwiseSeparableConv(16, 8)
        self.fusion3 = DepthwiseSeparableConv(8, self.residual_channels + self.hidden_channels)
        self.pixel_shuffle = nn.PixelShuffle(self.scale)

    def forward(self, lr_frame, state):
        """單幀 LR [B,1,H,W] 和上一幀 state → SR 與下一幀 state。"""
        state_features = self.state_extraction(state)
        lr_features = self.lr_extraction(lr_frame)
        features = torch.cat((state_features, lr_features), dim=1)

        features = self.attention(features)  # 32 通道，維持 LR 尺寸。
        features = self.fusion1(features)
        features = self.fusion2(features)
        output = self.fusion3(features)

        residual = output[:, :self.residual_channels]
        next_state = output[:, self.residual_channels:].to(dtype=lr_frame.dtype)
        base = F.interpolate(lr_frame, scale_factor=self.scale, mode="nearest")
        sr_frame = base + self.pixel_shuffle(residual)
        return sr_frame, next_state

    def forward_sequence(self, lr_video):
        """整段 LR [B,T,1,H,W] → SR [B,T,1,H×scale,W×scale] 與最後的 state。"""
        batch, _, _, height, width = lr_video.shape
        state = lr_video.new_zeros(batch, self.hidden_channels, height, width)
        sr_frames = []

        for lr_frame in lr_video.unbind(dim=1):
            sr_frame, state = self(lr_frame, state)
            sr_frames.append(sr_frame)

        return torch.stack(sr_frames, dim=1), state


class AttentionBlock(nn.Module):
    """GLSKN 的 1×1 → ReLU → LSKA → 1×1 加上局部殘差。"""

    def __init__(self, channels, group):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 1)
        self.lska = LSKA(channels, group)
        self.conv2 = nn.Conv2d(channels, channels, 1)

    def forward(self, features):
        attention = self.conv1(features)
        attention = F.relu(attention)
        attention = self.lska(attention)
        attention = self.conv2(attention)
        return features + attention


class LSKA(nn.Module):
    """GLSKN 的水平與垂直分組卷積，產生逐元素注意力。"""

    def __init__(self, channels, group):
        super().__init__()
        self.group = group
        self.conv1 = nn.Conv2d(channels, channels, 1)
        self.conv0h = nn.Conv2d(channels, channels, (1, 3), padding=(0, 1), groups=group)
        self.conv0v = nn.Conv2d(channels, channels, (3, 1), padding=(1, 0), groups=group)
        self.conv_spatial_h = nn.Conv2d(channels, channels, (1, 3), padding=(0, 2),
                                        dilation=2, groups=group)
        self.conv_spatial_v = nn.Conv2d(channels, channels, (3, 1), padding=(2, 0),
                                        dilation=2, groups=group)

    def forward(self, features):
        batch, channels, height, width = features.shape
        channels_per_group = channels // self.group

        attention = self.conv1(features)
        attention = self.conv0h(attention)
        attention = self.conv0v(attention)

        # 交換分組軸，讓下一對分組卷積接到不同的通道組合。
        attention = attention.reshape(batch, channels_per_group, self.group, height, width)
        attention = attention.transpose(1, 2).reshape(batch, channels, height, width)
        attention = self.conv_spatial_h(attention)
        attention = self.conv_spatial_v(attention)

        # 交換回來後，讓注意力和原始特徵逐元素相乘。
        attention = attention.reshape(batch, self.group, channels_per_group, height, width)
        attention = attention.transpose(1, 2).reshape(batch, channels, height, width)
        return features * attention


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, padding=1,
                                   groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, features):
        features = F.relu(features)
        features = self.depthwise(features)
        return self.pointwise(features)
