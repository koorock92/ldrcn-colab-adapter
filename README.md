# LDRCN Colab adapter

獨立的 PyTorch 訓練專案。模型快照來自本機 LDRCN_lab，資料介面相容於 RRN 的 Vimeo-90K LMDB 分片。實驗由 [×2 YAML](options/train_ldrcn_x2.yml) 和 [×4 YAML](options/train_ldrcn_x4.yml) 管理，沿用 BasicSR 的 network_g、datasets、train、val 與 logger 區段。

1. 開啟 [×4 Colab 訓練筆記本](https://colab.research.google.com/github/koorock92/ldrcn-colab-adapter/blob/main/notebooks/LDRCN_x4_Colab_Training.ipynb)，選 GPU 執行階段並掛載 Drive。原 [×2 筆記本](https://colab.research.google.com/github/koorock92/ldrcn-colab-adapter/blob/main/notebooks/LDRCN_Colab_Training.ipynb) 仍可用於原實驗。
2. 準備環境。這格會同步公開 repo，缺少套件時才安裝。
3. 第三格預設用 Y-only 分片開新的 ×4 BI 實驗，採 CPU BI、AMP 與 HR 128（LR 32）。如要比較 LR 64，將 `gt_size` 設為 256 並另取實驗名。輸出位於 `runs_root/name`。第一次用 `resume: none`，同設定的後續續跑可用 `auto` 或指定 checkpoint。
4. 啟動正式訓練。面板顯示進度、loss、LR、每輪耗時及估算、參數量、Y-PSNR、Y-SSIM 與存檔步數。分片面板顯示搬運進度及快取命中。同一台 VM 續跑會重用已搬好的分片。

使用 Colab 既有的 PyTorch、NumPy 與 Pillow。環境格只在缺少 PyYAML、tqdm 或 lmdb 時安裝。資料已解壓時可用 folder 模式，讓 data 指向 Colab 本機磁碟。

正式分片快取需要足以容納全部訓練和驗證分片的本機磁碟。Colab 換 VM 後，分片會逐步重新搬入新 VM，Drive 上的 checkpoint 可繼續使用。

## 修改自己的模型

用 [models/custom.py](models/custom.py) 作為起點。`forward()` 處理一幀，輸入是 LR 影像與上一幀的 state，回傳 SR 影像與下一幀的 state。`forward_sequence()` 在每段影片開始時建立零 state，再把每幀回傳的 state 直接交給下一幀。範例用一個 GLSKN `AttentionBlock` 取代 LDRCN 的 IMDB。

開啟 [自訂模型 Colab 筆記本](https://colab.research.google.com/github/koorock92/ldrcn-colab-adapter/blob/main/notebooks/LDRCN_Custom_Colab_Training.ipynb)。第 3 格已指向下列模型，預設將實驗輸出寫入 Drive 的 `LDRCN/custom_runs`。在本機可使用 [自訂 YAML](options/train_custom.yml)。

```yaml
network_g:
  file: models/custom.py
```

相對路徑以 adapter 資料夾為準。若模型放在 Drive，也可填掛載後的絕對路徑。每個實驗可以指向不同的 `.py`，訓練器會執行該檔並建立 `Model()`，所以只選擇自己信任的檔案。`Model.scale` 決定 BI 下採樣倍率，`Model.input_channels` 為 `1`，`forward_sequence(lr_video)` 回傳 `(sr_video, state)`。自訂設定省略 `val.crop_border` 時，評分裁邊跟模型倍率一致。

改架構後使用新的實驗名稱。輸出資料夾會保存 `model_source.py`，續跑時會核對同一份 Python 原始碼。

## 正式 Y-only 分片

用 `convert_vimeo_y32.py` 從原本的 LMDB 分片建立獨立的 Y32 資料集。轉檔需要 PyTorch、Pillow、NumPy、lmdb 與 lz4。參數 `--source` 指定原始分片目錄，`--output` 指定完整的 Y-only 輸出，`--scratch` 指定足以暫放單片資料的本機磁碟。`--original-training-root` 指定原 checkpoint 使用的原始 Colab 分片路徑，以保留續訓所需的資料身份。

完成後整個上傳 `--output` 目錄，包含所有 LMDB 子目錄、`manifest.json` 和 `processing.txt`。在 Colab 第 3 格維持 `data_mode: shards`，將 `colab.data` 指到新資料夾，`cache_dir` 指到 Y32 的本機快取；同一個實驗可用 `resume: auto` 從原 checkpoint 續跑。程式會比對來源清單和 checkpoint 設定。轉換程式重跑時會跳過已完成的分片。

續跑時可在 YAML 調整 `datasets.train.num_worker_per_gpu` 和 `prefetch_factor`。這兩項控制資料讀取並行度，樣本與增強仍使用相同的索引和 seed。面板會顯示實際 DataLoader 等待時間、各分片快取與本輪完成狀態，以及下次驗證的 epoch。

    python train_colab.py --data /content/vimeo_septuplet --output /path/to/run
    python train_colab.py --shards-root /path/to/rrn-shards --cache-dir /content/ldrcn-cache --output /path/to/run

同一個輸出目錄一次使用一個程序。複製設定檔並改 name 或 --output 可開新實驗，也可用 -opt 指定 YAML。訓練會保存 options.yml、last.pt、依驗證 PSNR 選出的 best.pt 與 metrics.jsonl。可用 --amp 開新實驗，固定尺寸預設開啟 cuDNN benchmark，channels_last 透過設定切換。

×2 和 ×4 設定都使用 7 幀、Y-only、MSE/Adam、batch 16、120 epochs、初始 LR 0.0016。預設採 HR crop 128、全零首幀 HS 與完整 clip 梯度。資料用 BT.601 limited-range 浮點 Y、同一 clip 共用裁切和翻轉／旋轉、PyTorch antialiased bicubic。學習率於第 100、110、120 個 epoch 開始時減半。×4 為延伸實驗。

每個 epoch 預設用 Vimeo 驗證分割的前 32 段追蹤 Y-PSNR 與 Y-SSIM，逐幀計算、首幀計分、裁邊 2 像素、輸出 clamp 到 [0,1]。每輪實測耗時寫入 `metrics.jsonl`，含訓練、分片等待及該輪驗證，續跑時排除停機時間。模型參數量也寫入 `options.yml`。論文表格需另外使用 Vid4、SPMCS30、UDM10 及對齊的評估流程。訓練用 BI 可透過 `datasets.train.bi_device` 選擇 `cpu` 或 `cuda`。
