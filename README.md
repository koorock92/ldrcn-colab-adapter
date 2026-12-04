# LDRCN Colab adapter

獨立的 PyTorch 訓練專案。模型快照來自本機 LDRCN_lab，資料介面相容於 RRN 的 Vimeo-90K LMDB 分片。實驗由 [YAML 設定](options/train_ldrcn_x2.yml) 管理，沿用 BasicSR 的 network_g、datasets、train、val 與 logger 區段。

1. 開啟 [Colab 訓練筆記本](https://colab.research.google.com/github/koorock92/ldrcn-colab-adapter/blob/main/notebooks/LDRCN_Colab_Training.ipynb)，選 GPU 執行階段。筆記本從公開 repo 取得程式碼，預設使用 RRN 的 Drive 分片路徑。
2. 設定 PROJECT、DATA、OUTPUT。解壓後的 Vimeo 目錄用 folder 模式，有 Vimeo LMDB manifest.json 的目錄用 shards 模式。第一個分片到位就開始訓練，背景預抓下一個分片。
3. 執行正式訓練格。進度條顯示 epoch、分片、batch、速度和剩餘時間，驗證另有 clip 進度條。分片日誌會顯示 STAGING、STAGED 或 CACHE HIT。
4. 中斷後重跑正式訓練格，即可從 Drive 的 last.pt 恢復 epoch、shard、batch、模型、Adam、scheduler 與 AMP scaler。同一台 Colab VM 會重用已搬好的分片。

使用 Colab 既有的 PyTorch、NumPy 與 Pillow。設定格只在缺少 PyYAML、tqdm 或分片模式的 lmdb 時補裝相應套件。資料已解壓時可讓 DATA 直接指向 Colab 本機磁碟。

正式分片快取需要足以容納全部訓練和驗證分片的本機磁碟。Colab 換 VM 後，分片會逐步重新搬入新 VM，Drive 上的 checkpoint 可繼續使用。

    python train_colab.py --data /content/vimeo_septuplet --output /path/to/run
    python train_colab.py --shards-root /path/to/rrn-shards --cache-dir /content/ldrcn-cache --output /path/to/run

同一個輸出目錄一次使用一個程序。複製設定檔並改 name 或 --output 可開新實驗，也可用 -opt 指定 YAML。訓練會保存 options.yml、last.pt、依驗證 PSNR 選出的 best.pt 與 metrics.jsonl。可用 --amp 開新實驗，固定尺寸預設開啟 cuDNN benchmark，channels_last 透過設定切換。

預設 ×2、7 幀、Y-only、MSE/Adam、batch 16、120 epochs、初始 LR 0.0016。採 HR crop 128、全零首幀 HS 與完整 clip 梯度。資料用 BT.601 limited-range 浮點 Y、同一 clip 共用裁切和翻轉／旋轉、PyTorch antialiased bicubic。學習率於第 100、110、120 個 epoch 開始時減半。這些細節是對論文未明設定的實作選擇。

每個 epoch 用 Vimeo 驗證分割的前 32 段追蹤 PSNR，逐幀計算、首幀計分、裁邊 2 像素、輸出 clamp 到 [0,1]。這是訓練監控指標，論文表格需另外使用 Vid4、SPMCS30、UDM10 及對齊的評估流程。
