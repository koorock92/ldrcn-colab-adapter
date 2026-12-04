"""沿用單檔閱讀版的元件，避免維護兩份計算邏輯。"""

from ldrcn_readable import DepthwiseSeparableConv
from ldrcn_readable import LIMDBReadable as LightweightInformationMultiDistillationBlock

__all__ = ["DepthwiseSeparableConv", "LightweightInformationMultiDistillationBlock"]
