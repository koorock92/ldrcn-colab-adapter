"""實驗設定轉接層；完整模型資料流請讀 ../ldrcn_readable.py。"""

from dataclasses import asdict
from ldrcn_readable import LDRCNReadable
from .config import LDRCNConfig


class LDRCN(LDRCNReadable):
    """network_g / dataclass 入口與單檔閱讀版共用同一套模型。"""

    def __init__(self, config: LDRCNConfig | None = None) -> None:
        config = config if config is not None else LDRCNConfig()
        super().__init__(**asdict(config))
        self.config = config

    def forward(self, frame, state=None):
        """保留設定版原有的 frame/state 關鍵字介面。"""
        return super().forward(frame, state)
