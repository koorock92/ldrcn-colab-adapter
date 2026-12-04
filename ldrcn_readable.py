"""LDRCN 架構閱讀版：配合論文 Fig.1，逐行追蹤四個部分。

仿照 basicvsr_readable.py：各層直接宣告，forward 展開資料流。
本檔只依賴 PyTorch；可單獨複製到 Colab，不需要 BasicSR 或其他專案檔案。

閱讀順序：
    1. LDRCNReadable.__init__          看圖中有哪些模組。
    2. LDRCNReadable.forward           看單幀 LR、HS -> SR、新 HS。
    3. LIMDBReadable.forward           看四路蒸餾、拼接與 local skip。
    4. DepthwiseSeparableConv.forward  看 ReLU -> DW -> PW。
    5. LDRCNReadable.forward_sequence  看 HS 如何沿時間傳遞。

圖與程式對照（以下通道數為論文預設）：
    LR_t          = current_frame，當前 Y 影格 [B,1,H,W]。
    HS_t          = hidden_state，前一步傳來的狀態 [B,1,H,W]。
    Extraction    = state_extraction / lr_extraction，各自 1 -> 16，拼接成 32。
    Distillation  = distillation，一個 LIMDB，32 -> 32，內含 local skip。
    Fusion        = fusion1 / fusion2 / fusion3，32 -> 16 -> 8 -> 5。
    Split         = 前 4 channels 作 residual，後 1 channel 作 HS_(t+1)。
    Upsampling    = PixelShuffle(2) + nearest-neighbor(LR_t)。

基本資料流：
    concat(Conv(HS_t), Conv(LR_t)) -> LIMDB -> DSC -> DSC -> DSC
    -> split(residual, next_state)
    SR_t = PixelShuffle(residual) + nearest(LR_t)

用法：
    model = LDRCNReadable()
    sr_frame, next_state = model(lr_frame)  # [B,1,H,W]
    sr_video, final_state = model.forward_sequence(lr_video)  # [B,T,1,H,W]

這是單向 recurrent 模型，不使用未來影格、光流或 warp。
同一組權重用於所有時間點；HS 由呼叫者持有，不存於 model 內。
預設參數 3,684（bias=False）；bias=True 時 3,969。

論文依據與實作選擇：
    Fig.1 / §3.2：通道、蒸餾比例、local/global skip、residual/HS 分流。
    Fig.5：ReLU 放在 DW 前，DW 與 PW 中間沒有激活，也沒有 BN。
    原文未明確指定 bias、初始化、BPTT；預設無 bias、PyTorch 預設初始化、
    clip 內完整梯度。首幀全零 HS 參考 ERVSR，屬明示假設。
    不做 RGB/Y 轉換、normalize、clip/round 或自動下載權重。
    改倍率、通道或 activation 屬延伸實驗；隨機模型不能用來判斷畫質。
"""

import torch
from torch import nn
from torch.nn import functional as F


class LDRCNReadable(nn.Module):
    def __init__(self, scale=2, input_channels=1, hidden_channels=1,
                 feature_channels=16, fusion_channels=(16, 8),
                 bias=False, activation='relu'):
        super().__init__()
        for name, value in [('scale', scale), ('input_channels', input_channels),
                            ('hidden_channels', hidden_channels), ('feature_channels', feature_channels)]:
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} 必須是正整數。')
        if feature_channels % 4:
            raise ValueError('feature_channels 必須可被 4 整除。')
        if len(fusion_channels) != 2 or any(type(c) is not int or c < 1 for c in fusion_channels):
            raise ValueError('fusion_channels 必須包含兩個正整數。')
        if type(bias) is not bool:
            raise ValueError('bias 必須是 bool。')
        self.scale = scale
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.residual_channels = input_channels * scale * scale

        # 1. Extraction：獨立普通卷積，此時 LR 與 HS 不混合。
        self.state_extraction = nn.Conv2d(hidden_channels, feature_channels, 3, padding=1, bias=bias)
        self.lr_extraction = nn.Conv2d(input_channels, feature_channels, 3, padding=1, bias=bias)

        # 2. Distillation：一個 LIMDB，2c=32 -> 32 channels。
        self.distillation = LIMDBReadable(feature_channels, bias=bias, activation=activation)

        # 3. Fusion：直接列出三層，對照圖中的 32 -> 16 -> 8 -> 5。
        fusion_width1, fusion_width2 = fusion_channels
        self.fusion1 = DepthwiseSeparableConv(2 * feature_channels, fusion_width1, bias=bias, activation=activation)
        self.fusion2 = DepthwiseSeparableConv(fusion_width1, fusion_width2, bias=bias, activation=activation)
        self.fusion3 = DepthwiseSeparableConv(fusion_width2, self.residual_channels + hidden_channels,
                                             bias=bias, activation=activation)

        # 4. Upsampling：把 r² 個 residual channels 重排到 HR 空間。
        self.pixel_shuffle = nn.PixelShuffle(scale)

    def forward(self, current_frame, hidden_state=None):
        """單幀 [B,C,H,W] -> (SR [B,C,rH,rW], next HS [B,Ch,H,W])。"""
        self._validate_frame(current_frame)
        if hidden_state is None:
            hidden_state = self.init_state(current_frame)
        self._validate_state(current_frame, hidden_state)

        # 1. 分別提取特徵，按 Fig.1 上/下分支順序拼接。
        state_features = self.state_extraction(hidden_state)  # 1 -> 16
        frame_features = self.lr_extraction(current_frame)   # 1 -> 16
        features = torch.cat([state_features, frame_features], dim=1)  # 16+16=32

        # 2. local skip 在 LIMDB 內，與最後的影像 skip 不同。
        features = self.distillation(features)  # 32 -> 32

        # 3. 每層都是 ReLU -> 3x3 DW -> 1x1 PW。
        features = self.fusion1(features)       # 32 -> 16
        features = self.fusion2(features)       # 16 -> 8
        residual_and_state = self.fusion3(features)  # 8 -> 5；輸出不另加 ReLU

        # residual 與 HS 是同一次卷積的不同輸出 channels，不是同一份資料。
        residual = residual_and_state[:, :self.residual_channels]    # 4 channels
        next_state = residual_and_state[:, self.residual_channels:]  # 1 channel

        # 4. global skip：網路只學習 LR 缺少的高頻修正量。
        residual_hr = self.pixel_shuffle(residual)  # [B,4,H,W] -> [B,1,2H,2W]
        base_hr = F.interpolate(current_frame, scale_factor=self.scale, mode='nearest')
        sr_frame = residual_hr + base_hr

        # autocast 下卷積可能輸出 FP16；對外 HS 與 frame 保持相同 dtype。
        next_state = next_state.to(dtype=current_frame.dtype)
        return sr_frame, next_state

    def forward_sequence(self, frames, state=None, *, detach_state=False):
        """整段 [B,T,C,H,W] -> (SR video, final HS)，每幀共用相同模型。

        預設保留所有幀間梯度。detach_state=True 會在每幀切斷 HS 梯度，
        並回傳 detached final HS。分段 BPTT 可保持 False，只在段落之間
        手動 state.detach()；新影片傳 None，避免跨影片污染。
        """
        if frames.ndim != 5 or frames.shape[1] < 1:
            raise ValueError('影片應為 [B,T,C,H,W]，T 至少為 1。')
        if type(detach_state) is not bool:
            raise ValueError('detach_state 必須是 bool。')
        self._validate_frame(frames[:, 0])
        if state is not None:
            self._validate_state(frames[:, 0], state)

        hidden_state = state
        sr_frames = []
        for index in range(frames.shape[1]):
            current_frame = frames[:, index]
            if detach_state and hidden_state is not None:
                hidden_state = hidden_state.detach()
            sr_frame, hidden_state = self(current_frame, hidden_state)
            sr_frames.append(sr_frame)

        if detach_state:
            hidden_state = hidden_state.detach()
        return torch.stack(sr_frames, dim=1), hidden_state

    def init_state(self, frame):
        """新影片的全零 HS，保持 LR 空間尺寸。"""
        self._validate_frame(frame)
        batch, _, height, width = frame.shape
        return frame.new_zeros(batch, self.hidden_channels, height, width)

    def _validate_frame(self, frame):
        if frame.ndim != 4 or frame.shape[1] != self.input_channels:
            raise ValueError(f'影格應為 [B,{self.input_channels},H,W]，收到 {tuple(frame.shape)}。')
        if any(size < 1 for size in frame.shape):
            raise ValueError('影格各維度不能為空。')
        if not frame.is_floating_point():
            raise ValueError('影格必須是浮點數，請先在模型外轉換及正規化。')

    def _validate_state(self, frame, state):
        expected = (frame.shape[0], self.hidden_channels, *frame.shape[-2:])
        if tuple(state.shape) != expected:
            raise ValueError(f'HS 應為 {expected}，收到 {tuple(state.shape)}。')
        if state.device != frame.device or state.dtype != frame.dtype:
            raise ValueError('HS 與影格必須使用相同 device 及 dtype。')


class LIMDBReadable(nn.Module):
    """Fig.1 下半部：逐層保留 1/4 特徵，另 3/4 繼續向深層提取。"""

    def __init__(self, feature_channels=16, *, bias=False, activation='relu'):
        super().__init__()
        if feature_channels < 4 or feature_channels % 4:
            raise ValueError('feature_channels 必須為正數且可被 4 整除。')
        self.distilled_channels = feature_channels // 4       # 4：蒸餾保留
        self.remaining_channels = feature_channels * 3 // 4  # 12：繼續處理

        # 四次提取，最後一次只輸出 c/4；第五個 DSC 負責融合。
        self.stage1 = DepthwiseSeparableConv(2 * feature_channels, feature_channels, bias=bias, activation=activation)
        self.stage2 = DepthwiseSeparableConv(self.remaining_channels, feature_channels, bias=bias, activation=activation)
        self.stage3 = DepthwiseSeparableConv(self.remaining_channels, feature_channels, bias=bias, activation=activation)
        self.stage4 = DepthwiseSeparableConv(self.remaining_channels, self.distilled_channels, bias=bias, activation=activation)
        self.fuse = DepthwiseSeparableConv(feature_channels, 2 * feature_channels, bias=bias, activation=activation)

    def forward(self, features):
        identity = features  # local skip 保留未經 ReLU 的原始輸入。
        split_sizes = [self.distilled_channels, self.remaining_channels]

        stage1_features = self.stage1(features)       # 32 -> 16
        distilled1, remaining1 = torch.split(stage1_features, split_sizes, dim=1)  # 4 / 12

        stage2_features = self.stage2(remaining1)     # 12 -> 16
        distilled2, remaining2 = torch.split(stage2_features, split_sizes, dim=1)  # 4 / 12

        stage3_features = self.stage3(remaining2)     # 12 -> 16
        distilled3, remaining3 = torch.split(stage3_features, split_sizes, dim=1)  # 4 / 12

        distilled4 = self.stage4(remaining3)         # 12 -> 4，全部保留

        # 四路包含不同深度資訊；這裡是 concat，不是相加，也不是四個 LIMDB。
        distilled_features = torch.cat([distilled1, distilled2, distilled3, distilled4], dim=1)  # 4x4=16
        fused_features = self.fuse(distilled_features)  # 16 -> 32
        return identity + fused_features


class DepthwiseSeparableConv(nn.Module):
    """Fig.5：ReLU -> 3x3 DW -> 1x1 PW；沒有 BN 或中間激活。"""

    def __init__(self, in_channels, out_channels, *, bias=False, activation='relu'):
        super().__init__()
        if activation not in ('relu', 'none'):
            raise ValueError("activation 必須是 'relu' 或 'none'。")
        self.activation = nn.ReLU(inplace=False) if activation == 'relu' else nn.Identity()
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, padding=1,
                                   groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=bias)

    def forward(self, features):
        features = self.activation(features)  # DW 前做 ReLU，不修改原始 skip 輸入。
        features = self.depthwise(features)   # 每個 channel 各自做 3x3。
        features = self.pointwise(features)   # 1x1 混合 channels，輸出可正可負。
        return features
