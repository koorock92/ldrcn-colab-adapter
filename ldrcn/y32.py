"""Lossless Y-only Vimeo LMDB record format."""

import struct

import numpy as np


FORMAT = "vimeo90k-ldrcn-y32-lz4-shards-v1"
SHAPE = struct.Struct("<HH")


def encode_clip(clip):
    from lz4.block import compress

    frames, height, width = clip.shape
    if frames != 7:
        raise ValueError("Expected seven frames per Vimeo clip")
    values = np.ascontiguousarray(clip, dtype="<f4")
    # Group each of the four byte positions so LZ4 can exploit similar exponents.
    byte_planes = values.view(np.uint8).reshape(-1, 4).T
    return SHAPE.pack(height, width) + compress(byte_planes.tobytes())


def clip_size(record):
    """Read the frame dimensions as (width, height) without decompressing."""
    height, width = SHAPE.unpack_from(record)
    return width, height


def decode_clip(record, box=None):
    """Decode the whole clip or a (left, top, right, bottom) crop."""
    from lz4.block import decompress

    width, height = clip_size(record)
    raw = decompress(memoryview(record)[SHAPE.size:])
    byte_planes = np.frombuffer(raw, dtype=np.uint8).reshape(4, 7, height, width)
    if box is not None:
        left, top, right, bottom = box
        byte_planes = byte_planes[:, :, top:bottom, left:right]

    # Restore interleaved float32 bytes only for the pixels that will be used.
    frames = np.ascontiguousarray(byte_planes.transpose(1, 2, 3, 0))
    return frames.view("<f4").squeeze(-1)
