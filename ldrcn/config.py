"""Explicit architecture settings; defaults follow LDRCN Fig. 1."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class LDRCNConfig:
    scale: int = 2
    input_channels: int = 1
    hidden_channels: int = 1
    feature_channels: int = 16
    fusion_channels: tuple[int, int] = (16, 8)
    bias: bool = False
    activation: Literal["relu", "none"] = "relu"

    def __post_init__(self) -> None:
        for name in ("scale", "input_channels", "hidden_channels", "feature_channels"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.feature_channels % 4:
            raise ValueError("feature_channels must be divisible by 4 for distillation")
        if len(self.fusion_channels) != 2 or any(
            type(c) is not int or c < 1 for c in self.fusion_channels
        ):
            raise ValueError("fusion_channels must contain two positive integers")
        if self.activation not in ("relu", "none"):
            raise ValueError("activation must be 'relu' or 'none'")
        if type(self.bias) is not bool:
            raise ValueError("bias must be a bool")

    @property
    def residual_channels(self) -> int:
        return self.input_channels * self.scale**2
