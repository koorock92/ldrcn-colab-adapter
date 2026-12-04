"""Compare PNG and lossless raw Y32 feeding the same LDRCN crops, without training."""

import argparse
import io
import json
import os
from pathlib import Path
import random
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
        make_comparison(args.shard, png_dir, y_dir, count, args.seed)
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
