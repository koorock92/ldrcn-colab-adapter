# LDRCN Colab adapter

獨立的 PyTorch 訓練專案。模型快照來自本機 LDRCN_lab，資料介面相容於 RRN 的 Vimeo-90K LMDB 分片。實驗由 [YAML 設定](options/train_ldrcn_x2.yml) 管理，沿用 BasicSR 的 network_g、datasets、train、val 與 logger 區段。

1. 開啟 [Colab 訓練筆記本](https://colab.research.google.com/github/koorock92/ldrcn-colab-adapter/blob/main/notebooks/LDRCN_Colab_Training.ipynb)，選 GPU 執行階段並掛載 Drive。
2. 準備環境。這格會同步公開 repo，缺少套件時才安裝。
3. 直接編輯 YAML 格。設定 data_mode、data、cache_dir、runs_root、name、resume 和訓練參數。輸出位於 runs_root/name。resume 可填 auto、none 或 checkpoint 路徑。修改訓練設定時用新 name，既有 checkpoint 會比對設定。
4. 啟動正式訓練。面板顯示總進度、目前分片和 batch、loss、LR、剩餘時間、Y-PSNR 與存檔步數。另一條進度顯示正在搬的分片、GB、速度、剩餘時間及快取命中。第一個分片到位就開始訓練，背景預抓下一個；同一台 VM 續跑時會重用已搬好的分片。

使用 Colab 既有的 PyTorch、NumPy 與 Pillow。環境格只在缺少 PyYAML、tqdm 或 lmdb 時安裝。資料已解壓時可用 folder 模式，讓 data 指向 Colab 本機磁碟。

正式分片快取需要足以容納全部訓練和驗證分片的本機磁碟。Colab 換 VM 後，分片會逐步重新搬入新 VM，Drive 上的 checkpoint 可繼續使用。

續跑時可在 YAML 調整 `datasets.train.num_worker_per_gpu` 和 `prefetch_factor`。這兩項控制資料讀取並行度，樣本與增強仍使用相同的索引和 seed。面板會顯示實際 DataLoader 等待時間、各分片快取與本輪完成狀態，以及下次驗證的 epoch。

    python train_colab.py --data /content/vimeo_septuplet --output /path/to/run
    python train_colab.py --shards-root /path/to/rrn-shards --cache-dir /content/ldrcn-cache --output /path/to/run

同一個輸出目錄一次使用一個程序。複製設定檔並改 name 或 --output 可開新實驗，也可用 -opt 指定 YAML。訓練會保存 options.yml、last.pt、依驗證 PSNR 選出的 best.pt 與 metrics.jsonl。可用 --amp 開新實驗，固定尺寸預設開啟 cuDNN benchmark，channels_last 透過設定切換。

預設 ×2、7 幀、Y-only、MSE/Adam、batch 16、120 epochs、初始 LR 0.0016。採 HR crop 128、全零首幀 HS 與完整 clip 梯度。資料用 BT.601 limited-range 浮點 Y、同一 clip 共用裁切和翻轉／旋轉、PyTorch antialiased bicubic。學習率於第 100、110、120 個 epoch 開始時減半。這些細節是對論文未明設定的實作選擇。

每個 epoch 用 Vimeo 驗證分割的前 32 段追蹤 PSNR，逐幀計算、首幀計分、裁邊 2 像素、輸出 clamp 到 [0,1]。這是訓練監控指標，論文表格需另外使用 Vid4、SPMCS30、UDM10 及對齊的評估流程。
