"""Vimeo septuplets and frame folders for LDRCN's Y-channel BI experiments."""

from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from .y32 import clip_size, decode_clip


def rgb_to_y(image):
    """BT.601 limited-range Y, represented as float in units of 1/255."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    return (16 + rgb @ np.array([65.481, 128.553, 24.966], np.float32) / 255) / 255


def bicubic_downsample(frames, scale):
    return F.interpolate(frames, scale_factor=1 / scale, mode="bicubic",
                         align_corners=False, antialias=True).clamp_(0, 1)


class VideoDataset(Dataset):
    def __init__(self, root, *, kind, split, scale, crop=0, seed=0, limit=None,
                 hr_only=False):
        self.root = Path(root)
        self.kind = kind
        self.scale = scale
        self.crop = crop
        self.seed = seed
        self.hr_only = hr_only
        self.env = None
        if not isinstance(crop, int) or crop < 0 or crop % scale:
            raise ValueError("gt_size must be a nonnegative multiple of scale")
        list_name = f"sep_{split}list.txt"
        if kind in ("lmdb", "y32"):
            try:
                import lmdb
            except ImportError as exc:
                raise RuntimeError("The LMDB mode needs the optional lmdb package.") from exc
            with self._open_lmdb(lmdb) as env, env.begin() as txn:
                listing = txn.get(f"__lists__/{list_name}".encode())
            if listing is None:
                raise ValueError(f"Missing {list_name} in {root}")
            samples = listing.decode("utf-8-sig").splitlines()
        elif kind == "vimeo":
            if (self.root / "vimeo_septuplet").is_dir():
                self.root /= "vimeo_septuplet"
            samples = (self.root / list_name).read_text(encoding="utf-8-sig").splitlines()
        elif kind == "folders":
            image_exts = {".png", ".jpg", ".jpeg", ".bmp"}
            samples = []
            for directory in sorted(self.root.iterdir()):
                if directory.is_dir():
                    frames = sorted(p for p in directory.iterdir() if p.suffix.lower() in image_exts)
                    if frames:
                        samples.append(frames)
        else:
            raise ValueError(f"Unsupported dataset type: {kind}")
        self.samples = [sample for sample in samples if sample][:limit]
        if not self.samples:
            raise ValueError(f"No clips found in {root}")

    def _open_lmdb(self, lmdb):
        return lmdb.open(str(self.root), readonly=True, lock=False, readahead=False)

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def __len__(self):
        return len(self.samples)

    def _frame_sources(self, sample):
        if self.kind == "folders":
            return sample
        keys = [f"sequences/{sample}/im{i}.png" for i in range(1, 8)]
        if self.kind == "vimeo":
            return [self.root / key for key in keys]
        if self.env is None:
            import lmdb
            self.env = self._open_lmdb(lmdb)
        with self.env.begin() as txn:
            frames = []
            for key in keys:
                data = txn.get(key.encode())
                if data is None:
                    raise KeyError(f"{self.root}: {key}")
                frames.append(BytesIO(data))
        return frames

    def __getitem__(self, index):
        rng = random.Random(self.seed + index)
        if self.kind == "y32":
            if self.env is None:
                import lmdb
                self.env = self._open_lmdb(lmdb)
            sample = self.samples[index]
            with self.env.begin(buffers=True) as txn:
                record = txn.get(sample.encode())
                if record is None:
                    raise KeyError(sample)
                width, height = clip_size(record)
                clip = decode_clip(record, box=self._crop_box(width, height, rng))
        else:
            with ExitStack() as files:
                frames = [files.enter_context(Image.open(source))
                          for source in self._frame_sources(self.samples[index])]
                width, height = frames[0].size
                if any(frame.size != (width, height) for frame in frames):
                    raise ValueError("All frames in a clip must have the same resolution")
                box = self._crop_box(width, height, rng)
                clip = np.stack([rgb_to_y(frame.crop(box)) for frame in frames])
        if self.crop:
            # Apply one of the eight rotation/flip transforms to the whole clip.
            clip = np.rot90(clip, rng.randrange(4), axes=(-2, -1))
            if rng.randrange(2):
                clip = clip[..., ::-1]
        clip = np.ascontiguousarray(clip)
        if not clip.flags.writeable:
            clip = clip.copy()
        hr = torch.from_numpy(clip).unsqueeze(1)
        if self.hr_only:
            return hr
        return bicubic_downsample(hr, self.scale), hr

    def _crop_box(self, width, height, rng):
        if not self.crop:
            return 0, 0, width - width % self.scale, height - height % self.scale
        if min(height, width) < self.crop:
            raise ValueError(f"HR crop {self.crop} exceeds frame size {(height, width)}")
        top = rng.randrange(height - self.crop + 1)
        left = rng.randrange(width - self.crop + 1)
        return left, top, left + self.crop, top + self.crop
