"""Causal ×2 LDRCN with two LR-resolution hidden states and two LR frames."""

import torch
from torch import nn
from torch.nn import functional as F

from ldrcn_readable import DepthwiseSeparableConv, LIMDBReadable


class Model(nn.Module):
    scale = 2
    input_channels = 1
    hidden_channels = 1

    def __init__(self):
        super().__init__()
        self.hs_current = nn.Conv2d(1, 8, 3, padding=1, bias=False)
        self.hs_previous = nn.Conv2d(1, 8, 3, padding=1, bias=False)
        self.lr_previous = nn.Conv2d(1, 8, 3, padding=1, bias=False)
        self.lr_current = nn.Conv2d(1, 8, 3, padding=1, bias=False)
        self.distillation = LIMDBReadable(16)
        self.fusion1 = DepthwiseSeparableConv(32, 16, activation='none')
        self.fusion2 = DepthwiseSeparableConv(16, 16, activation='none')
        self.state_update = nn.Conv2d(16, 1, 3, padding=1, bias=False)
        self.reconstruction = nn.Conv2d(1, 4, 3, padding=1, bias=False)
        self.shuffle = nn.PixelShuffle(self.scale)

    def init_state(self, frame):
        """Initialize (HS_t, HS_{t-1}, LR_{t-1}) at the start of a clip."""
        zero = frame.new_zeros(frame.shape)
        return zero, zero, frame

    def forward(self, current_frame, state=None):
        """Return a ×2 Y frame and the history for the next frame."""
        if current_frame.ndim != 4 or current_frame.shape[1] != self.input_channels:
            raise ValueError('Expected an LR tensor [B, 1, H, W].')
        if state is None:
            state = self.init_state(current_frame)
        hs, previous_hs, previous_lr = state

        features = torch.cat((
            self.hs_current(hs),
            self.hs_previous(previous_hs),
            self.lr_previous(previous_lr),
            self.lr_current(current_frame),
        ), dim=1)
        features = self.distillation(features)
        features = F.relu(self.fusion1(features))
        features = F.relu(self.fusion2(features))

        shared = F.relu(self.state_update(features))
        residual = self.shuffle(self.reconstruction(shared))
        sr = residual + F.interpolate(current_frame, scale_factor=self.scale, mode='nearest')
        return sr, (shared.to(dtype=current_frame.dtype), hs, current_frame)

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
