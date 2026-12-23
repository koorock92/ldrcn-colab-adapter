"""Causal ×2 LDRCN with two half-resolution hidden states and two LR frames."""

import torch
from torch import nn
from torch.nn import functional as F

from ldrcn_readable import DepthwiseSeparableConv, LIMDBReadable


class Model(nn.Module):
    scale = 2
    input_channels = 1
    lr_crop_multiple = 2

    def __init__(self):
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)
        self.hs_current = nn.Conv2d(1, 8, 3, padding=1, bias=False)
        self.hs_previous = nn.Conv2d(1, 8, 3, padding=1, bias=False)
        self.lr_previous = nn.Conv2d(4, 8, 3, padding=1, bias=False)
        self.lr_current = nn.Conv2d(4, 8, 3, padding=1, bias=False)
        self.distillation = LIMDBReadable(16)
        self.fusion1 = DepthwiseSeparableConv(32, 16, activation='none')
        self.fusion2 = DepthwiseSeparableConv(16, 16, activation='none')
        self.state_update = nn.Conv2d(16, 1, 3, padding=1, bias=False)
        self.reconstruction = nn.Conv2d(4, 4, 3, padding=1, bias=False)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, current_frame, state=None):
        """Process one Y frame. State holds (HS_t, HS_{t-1}, LR_{t-1})."""
        if (current_frame.ndim != 4 or current_frame.shape[1] != self.input_channels
                or min(current_frame.shape[-2:]) < self.lr_crop_multiple):
            raise ValueError('Expected an LR tensor [B, 1, H, W] with H and W at least 2.')
        batch, _, height, width = current_frame.shape
        half_height, half_width = height // 2, width // 2
        lr = current_frame[..., :2 * half_height, :2 * half_width]
        if state is None:
            zero = lr.new_zeros(batch, 1, half_height, half_width)
            state = zero, zero, lr
        hs, previous_hs, previous_lr = state

        features = torch.cat((
            self.hs_current(hs),
            self.hs_previous(previous_hs),
            self.lr_previous(self.unshuffle(previous_lr)),
            self.lr_current(self.unshuffle(lr)),
        ), dim=1)
        features = self.distillation(features)
        features = F.relu(self.fusion1(features))
        features = F.relu(self.fusion2(features))

        next_hs = F.relu(self.state_update(features)).to(dtype=lr.dtype)
        residual = self.shuffle(self.reconstruction(self.shuffle(features)))
        sr = residual + F.interpolate(lr, scale_factor=self.scale, mode='nearest')
        return sr, (next_hs, hs, lr)

    def forward_sequence(self, frames, state=None, *, detach_state=False):
        """Process [B, T, 1, H, W] with full clip gradients by default."""
        if frames.ndim != 5 or frames.shape[1] < 1:
            raise ValueError('Expected a video tensor [B, T, 1, H, W] with T at least 1.')
        outputs = []
        for frame in frames.unbind(dim=1):
            if detach_state and state is not None:
                state = tuple(tensor.detach() for tensor in state)
            sr, state = self(frame, state)
            outputs.append(sr)
        if detach_state:
            state = tuple(tensor.detach() for tensor in state)
        return torch.stack(outputs, dim=1), state
