"""Compare PNG and lossless raw Y32 feeding the same LDRCN crops, without training."""

import argparse
import io
import json
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import lmdb
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ldrcn.data import VideoDataset, rgb_to_y


TRAIN_LIST = b"__lists__/sep_trainlist.txt"
Y_SHAPE = (7, 256, 448)


def open_read(directory):
    return lmdb.open(str(directory), readonly=True, lock=False, readahead=False)


def make_comparison(source, png_dir, y_dir, count, seed):
    """Copy only sampled PNGs and make paired raw Y32 records on the local VM."""
    map_size = 4 * 1024**3
    start = perf_counter()
    png_bytes = y_bytes = 0
    with open_read(source) as original, lmdb.open(str(png_dir), map_size=map_size) as png, \
            lmdb.open(str(y_dir), map_size=map_size) as y:
        with original.begin() as txn:
            listing = txn.get(TRAIN_LIST)
            if listing is None:
                raise ValueError(f"No train list found in {source}")
            names = listing.decode("utf-8-sig").splitlines()
        # Walk the shard in its stored order to stage the sample efficiently.
        indices = sorted(random.Random(seed).sample(range(len(names)), count))
        selected = [names[i] for i in indices]
        print(f"Preparing {len(selected)} clips in local scratch storage", flush=True)
        with original.begin() as src, png.begin(write=True) as dst_png, y.begin(write=True) as dst_y:
            for i, name in enumerate(selected, 1):
                planes = []
                for frame in range(1, 8):
                    key = f"sequences/{name}/im{frame}.png".encode()
                    payload = src.get(key)
                    if payload is None:
                        raise KeyError(key.decode())
                    dst_png.put(key, payload)
                    png_bytes += len(payload)
                    with Image.open(io.BytesIO(payload)) as image:
                        planes.append(rgb_to_y(image))
                clip = np.stack(planes).astype("<f4", copy=False)
                if clip.shape != Y_SHAPE:
                    raise ValueError(f"Expected Vimeo Septuplet shape {Y_SHAPE}, got {clip.shape}")
                payload = clip.tobytes()
                dst_y.put(name.encode(), payload)
                y_bytes += len(payload)
                if i == len(selected) or i % 32 == 0:
                    print(f"Prepared {i}/{len(selected)}", flush=True)
            listing = "\n".join(selected).encode()
            dst_png.put(TRAIN_LIST, listing)
            dst_y.put(TRAIN_LIST, listing)
    print(json.dumps(dict(event="preparation", seconds=round(perf_counter() - start, 2),
                          png_bytes=png_bytes, y32_bytes=y_bytes)), flush=True)
    return selected


def export_y_cache(y_dir, destination, source, names, seed):
    """Publish the generated LMDB and its processing notes together."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    with TemporaryDirectory(prefix=".ldrcn-y32-export-", dir=destination.parent) as folder:
        staged = Path(folder) / destination.name
        staged.mkdir()
        print(f"Saving {len(names)} Y32 clips to {destination}", flush=True)
        original = y_dir / "data.mdb"
        exported = staged / "data.mdb"
        shutil.copyfile(original, exported)
        if exported.stat().st_size != original.stat().st_size:
            raise OSError("Exported LMDB byte count differs from the local copy")
        with open_read(staged) as env, env.begin() as txn:
            if txn.get(TRAIN_LIST).decode().splitlines() != names:
                raise ValueError("Exported LMDB clip list differs from the local copy")
            if len(txn.get(names[-1].encode())) != int(np.prod(Y_SHAPE)) * 4:
                raise ValueError("Exported LMDB has an invalid final Y32 record")
        (staged / "processing.txt").write_text(
            f"""LDRCN Y-only LMDB 測試樣本

來源分片  {source}
樣本數  {len(names)} 段訓練序列，每段 7 幀
抽樣方式  Python random.Random({seed}) 選取序列，再按原始清單順序寫入
包含檔案  data.mdb、samples.txt、processing.txt

將原始 RGB PNG 解碼後逐像素轉成 BT.601 limited-range Y。
採用與目前 LDRCN 資料讀取器相同的浮點公式。
Y = (16 + (65.481 R + 128.553 G + 24.966 B) / 255) / 255
R、G、B 使用原始 0–255 值，Y 保留為 little-endian float32。

每段包含完整的 [7, 256, 448] 浮點 Y，依 C-order 存成原始 bytes。
LMDB 中以序列名稱查詢資料，__lists__/sep_trainlist.txt 保存序列清單。
製作 LMDB 時保留原尺寸，沒有先裁切、旋轉、鏡射、下採樣或轉為 8-bit。
這些資料增強仍在讀取時執行。測試採 HR 128×128、×2 antialiased bicubic。
寫出前抽查首、中、尾三段，裁切後的 LR 與 HR 張量均與原讀取流程逐值一致。

此資料夾只包含 I/O 測試子集。正式訓練原分片留在原位置。
""", encoding="utf-8",
        )
        (staged / "samples.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        staged.rename(destination)
    print(f"Saved verified Y32 LMDB and processing.txt: {destination}", flush=True)


class FloatYDataset(Dataset):
    """Benchmark reader for full-size, unquantized Y records."""

    def __init__(self, directory, *, seed=0, crop=128, scale=2):
        self.directory = directory
        self.seed = seed
        self.crop = crop
        self.scale = scale
        self.env = None
        with open_read(directory) as env, env.begin() as txn:
            self.names = txn.get(TRAIN_LIST).decode().splitlines()

    def __len__(self):
        return len(self.names)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def __getitem__(self, index):
        if self.env is None:
            self.env = open_read(self.directory)
        rng = random.Random(self.seed + index)
        top = rng.randrange(Y_SHAPE[1] - self.crop + 1)
        left = rng.randrange(Y_SHAPE[2] - self.crop + 1)
        with self.env.begin(buffers=True) as txn:
            record = txn.get(self.names[index].encode())
            frames = np.frombuffer(record, dtype="<f4").reshape(Y_SHAPE)
            # Copy only the crop while the LMDB page is still valid.
            clip = frames[:, top:top+self.crop, left:left+self.crop].copy()
        clip = np.rot90(clip, rng.randrange(4), axes=(-2, -1))
        if rng.randrange(2):
            clip = clip[..., ::-1]
        hr = torch.from_numpy(np.ascontiguousarray(clip)).unsqueeze(1)
        lr = F.interpolate(hr, scale_factor=1 / self.scale, mode="bicubic",
                           align_corners=False, antialias=True).clamp_(0, 1)
        return lr, hr


def measure(dataset, args):
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed)).tolist()
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=order,
                        num_workers=args.workers)
    iterator = iter(loader)
    try:
        for _ in range(args.warmup):
            next(iterator)
        started = perf_counter()
        for _ in range(args.batches):
            next(iterator)
        return (perf_counter() - started) / args.batches
    finally:
        del iterator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("/content"))
    parser.add_argument("--export-dir", type=Path, help="Save the sampled Y32 LMDB plus processing notes")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.batch_size, args.batches) < 1 or min(args.workers, args.warmup) < 0:
        parser.error("Invalid worker or batch settings")
    torch.set_num_threads(1)
    count = args.batch_size * (args.warmup + args.batches)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    print(f"CPU-only I/O benchmark, {cpus} logical CPUs available, {args.workers} workers", flush=True)
    with TemporaryDirectory(prefix="ldrcn-io-", dir=args.work_dir) as work:
        png_dir, y_dir = Path(work) / "png.lmdb", Path(work) / "y32.lmdb"
        names = make_comparison(args.shard, png_dir, y_dir, count, args.seed)
        png = VideoDataset(png_dir, kind="lmdb", split="train", scale=2, crop=128, seed=args.seed)
        raw = FloatYDataset(y_dir, seed=args.seed)
        try:
            for index in sorted({0, count // 2, count - 1}):
                for before, after in zip(png[index], raw[index]):
                    torch.testing.assert_close(before, after, rtol=0, atol=0)
        finally:
            png.close()
            raw.close()
        print("Original PNG and cached Y32 produce exactly equal LR and HR samples", flush=True)
        if args.export_dir is not None:
            export_y_cache(y_dir, args.export_dir, args.shard, names, args.seed)
        try:
            png_time = measure(png, args)
            raw_time = measure(raw, args)
        finally:
            png.close()
            raw.close()
        print(json.dumps(dict(event="loader_comparison",
                              png_ms_per_batch=round(png_time * 1000, 1),
                              raw_y32_ms_per_batch=round(raw_time * 1000, 1),
                              speedup=round(png_time / raw_time, 2))), flush=True)


if __name__ == "__main__":
    main()
