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


def decode_clip(record):
    from lz4.block import decompress

    height, width = SHAPE.unpack_from(record)
    raw = decompress(record[SHAPE.size:])
    byte_planes = np.frombuffer(raw, dtype=np.uint8).reshape(4, -1)
    return np.ascontiguousarray(byte_planes.T).view("<f4").reshape(7, height, width)
