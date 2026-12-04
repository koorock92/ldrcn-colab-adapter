"""Convert all Vimeo train and validation LMDB shards to lossless float32 Y."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import json
import shutil
from tempfile import TemporaryDirectory
from time import monotonic

import lmdb
import numpy as np
from PIL import Image
import torch

from ldrcn.data import VideoDataset, rgb_to_y
from ldrcn.y32 import FORMAT, encode_clip


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def convert_clip(png_frames):
    planes = []
    for payload in png_frames:
        with Image.open(BytesIO(payload)) as image:
            planes.append(rgb_to_y(image))
    return encode_clip(np.stack(planes))


def source_clip(txn, name):
    frames = []
    for index in range(1, 8):
        key = f"sequences/{name}/im{index}.png".encode()
        payload = txn.get(key)
        if payload is None:
            raise KeyError(key.decode())
        frames.append(payload)
    return frames


def verify(source, converted, split):
    original = VideoDataset(source, kind="lmdb", split=split, scale=2, crop=0)
    y_only = VideoDataset(converted, kind="y32", split=split, scale=2, crop=0)
    try:
        if original.samples != y_only.samples:
            raise ValueError("Converted shard has different clip order")
        for index in {0, len(original) // 2, len(original) - 1}:
            for expected, actual in zip(original[index], y_only[index]):
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    finally:
        original.close()
        y_only.close()


def build_shard(source, destination, split, expected, workers):
    index_key = f"__lists__/sep_{split}list.txt".encode()
    started = monotonic()
    # A generous mmap limit does not set the committed file size on Colab Linux.
    map_size = max(64 * 1024**2, expected * 7 * 256 * 448 * 5)
    with lmdb.open(str(source), readonly=True, lock=False) as original, \
            lmdb.open(str(destination), map_size=map_size) as converted, \
            ThreadPoolExecutor(max_workers=workers) as pool, original.begin() as txn:
        listing = txn.get(index_key)
        if listing is None:
            raise KeyError(index_key)
        names = listing.decode("utf-8-sig").splitlines()
        if len(names) != expected:
            raise ValueError(f"Expected {expected} clips, found {len(names)}")
        for offset in range(0, len(names), 32):
            group = names[offset:offset + 32]
            inputs = [source_clip(txn, name) for name in group]
            with converted.begin(write=True) as output:
                for name, record in zip(group, pool.map(convert_clip, inputs)):
                    output.put(name.encode(), record)
            done = offset + len(group)
            if done == expected or done % 256 == 0:
                print(f"CONVERT {source.name}: {done}/{expected} clips "
                      f"({100 * done / expected:.1f}%) · {monotonic() - started:.0f}s", flush=True)
        with converted.begin(write=True) as output:
            output.put(index_key, listing)
        converted.sync()
    verify(source, destination, split)


def ensure_shard(source, output, scratch, item, split, workers, stage_source):
    name = item["name"]
    if Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Invalid shard name: {name}")
    progress = output / name
    if progress.exists():
        record = json.loads((progress / "shard.json").read_text(encoding="utf-8"))
        if record["source"] != item or (progress / "data.mdb").stat().st_size != record["data_bytes"]:
            raise ValueError(f"Existing output does not match source shard: {progress}")
        print(f"READY {name}: reusing verified Drive shard", flush=True)
        return record
    with TemporaryDirectory(prefix="ldrcn-y32-", dir=scratch) as folder:
        local_source = source / name
        if stage_source:
            local_source = Path(folder) / "source" / name
            local_source.mkdir(parents=True)
            original = source / name / "data.mdb"
            print(f"STAGE {name}: {original.stat().st_size / 1e9:.2f} GB", flush=True)
            shutil.copyfile(original, local_source / "data.mdb")
        local_y = Path(folder) / "y32"
        build_shard(local_source, local_y, split, item["samples"], workers)
        compact = Path(folder) / "compact"
        compact.mkdir()
        with lmdb.open(str(local_y), readonly=True, lock=False) as env:
            env.copy(str(compact), compact=True)
        data = compact / "data.mdb"
        record = dict(name=name, samples=item["samples"], data_bytes=data.stat().st_size, source=item)
        if shutil.disk_usage(output).free < record["data_bytes"] + 6 * 1024**3:
            raise OSError(f"Insufficient disk space to save {name} with a 6 GiB reserve")
        print(f"SAVE {name}: {record['data_bytes'] / 1e9:.2f} GB", flush=True)
        with TemporaryDirectory(prefix=".partial-", dir=output) as staging:
            target = Path(staging) / name
            target.mkdir()
            shutil.copyfile(data, target / "data.mdb")
            if (target / "data.mdb").stat().st_size != record["data_bytes"]:
                raise OSError(f"Incomplete Drive copy for {name}")
            write_json(target / "shard.json", record)
            target.rename(progress)
        print(f"READY {name} · verified Y32 shard saved", flush=True)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--stage-source", action="store_true")
    parser.add_argument("--original-training-root", help="Original shard root used by existing checkpoints")
    parser.add_argument("--workers", default=2, type=int)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        parser.error("The source and output must be separate directories")
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "vimeo90k-lmdb-shards-v1":
        raise ValueError("Expected the original Vimeo PNG shard manifest")
    output.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    lineage = dict(source_root=str(source), source_manifest=manifest,
                   original_training_root=args.original_training_root or str(source))
    origin = output / "source.json"
    if origin.exists() and json.loads(origin.read_text(encoding="utf-8")) != lineage:
        raise ValueError("Destination was initialized for a different source")
    write_json(origin, lineage)
    (output / "processing.txt").write_text(f"""LDRCN 正式 Y-only Vimeo-90K LMDB

原始資料位置  {source}
保留所有訓練及驗證分片與序列順序。原始 RGB PNG 資料留在原資料夾。
每幀從 RGB PNG 解碼後，依 LDRCN 現行 BT.601 limited-range 公式逐像素轉 Y。
Y = (16 + (65.481 R + 128.553 G + 24.966 B) / 255) / 255
R、G、B 為 0–255。保存原尺寸、完整的七幀浮點 Y，不做 8-bit 量化。
每個序列用一個 LMDB record，前四 bytes 為小端序 uint16 高度與寬度，
後接 LZ4 無損壓縮的 little-endian float32 Y，先將四個 byte 位置分組。
還原為原位元組順序後，形狀為 [7,H,W]。
製作資料時不裁切、不翻轉、不旋轉、不降採樣。訓練時仍動態處理。
每片另有 shard.json 記錄來源、樣本數與檔案大小。抽查首、中、末段的
LR 與 HR 張量須與原始讀取器逐值一致。全部完成才寫出正式 manifest.json。
""", encoding="utf-8")
    records = []
    items = manifest["train_shards"]
    for i, item in enumerate(items, 1):
        print(f"TRAIN SHARD {i}/{len(items)}: {item['name']}", flush=True)
        records.append(ensure_shard(source, output, args.scratch, item, "train",
                                    args.workers, args.stage_source))
        write_json(output / "conversion.json", dict(train_ready=len(records), train_total=len(items),
                                                   validation_ready=False))
    validation = ensure_shard(source, output, args.scratch, manifest["validation_shard"], "test",
                              args.workers, args.stage_source)
    write_json(output / "manifest.json", dict(format=FORMAT, train_shards=records,
                                             validation_shard=validation, **lineage))
    write_json(output / "conversion.json", dict(train_ready=len(records), train_total=len(items),
                                               validation_ready=True))
    print(f"FORMAL Y32 DATA READY {output / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
