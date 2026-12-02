"""Read float32 Z from single-part NONE/ZIPS/ZIP scanline EXRs in memory.

This is the exported depth contract, not a general EXR reader. Unsupported
compression, tiled/deep images and subsampled channels fail explicitly.
Layout: https://openexr.com/en/latest/OpenEXRFileLayout.html
"""

import io
import struct
import zlib

import numpy as np


def depth_z(data: bytes) -> np.ndarray:
    stream = io.BytesIO(data)

    def unpack(fmt):
        return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))

    def string():
        value = bytearray()
        while True:
            byte = stream.read(1)
            if not byte:
                raise ValueError("Truncated EXR header")
            if byte == b"\0":
                return value.decode("ascii")
            value.extend(byte)

    magic, version = unpack("<II")
    if magic != 20000630 or version & ~0x400 != 2:
        raise ValueError("Expected a single-part scanline EXR version 2")
    attributes = {}
    while name := string():
        kind = string()
        (size,) = unpack("<I")
        value = stream.read(size)
        if len(value) != size or name in attributes:
            raise ValueError("Invalid EXR attribute")
        attributes[name] = (kind, value)
    compression = attributes["compression"][1][0]
    if compression not in (0, 2, 3):
        raise ValueError("Depth EXR requires NONE, ZIPS or ZIP compression")
    xmin, ymin, xmax, ymax = struct.unpack("<4i", attributes["dataWindow"][1])
    width, height = xmax - xmin + 1, ymax - ymin + 1
    if min(width, height) <= 0 or attributes["lineOrder"][1] != b"\0":
        raise ValueError("Expected positive EXR dimensions and increasing scanlines")
    channels, offset = [], 0
    channel_data = attributes["channels"][1]
    while channel_data[offset] != 0:
        end = channel_data.index(0, offset)
        name = channel_data[offset:end].decode("ascii")
        pixel_type, _, xs, ys = struct.unpack_from("<iB3xii", channel_data, end + 1)
        if pixel_type not in (0, 1, 2) or (xs, ys) != (1, 1):
            raise ValueError("Unsupported EXR channel type or subsampling")
        channels.append((name, 2 if pixel_type == 1 else 4, pixel_type))
        offset = end + 17
    if sum(name == "Z" and kind == 2 for name, _, kind in channels) != 1:
        raise ValueError("Expected exactly one float32 Z channel")
    block_lines = 16 if compression == 3 else 1
    offsets = unpack("<" + "Q" * ((height + block_lines - 1) // block_lines))
    row_bytes = width * sum(size for _, size, _ in channels)
    result = np.empty((height, width), np.float32)
    for block, chunk_offset in enumerate(offsets):
        stream.seek(chunk_offset)
        y, size = unpack("<iI")
        if y != ymin + block * block_lines:
            raise ValueError("EXR scanline offset table differs from data window")
        count = min(block_lines, ymax - y + 1)
        packed = stream.read(size)
        expected = row_bytes * count
        if len(packed) != size or size > expected:
            raise ValueError("Invalid EXR scanline size")
        if compression and size < expected:
            raw = np.frombuffer(zlib.decompress(packed), dtype=np.uint8).astype(np.int64)
            if len(raw) != expected:
                raise ValueError("Invalid decompressed EXR size")
            # Undo the byte predictor, then interleave the separated even/odd bytes.
            raw[1:] = (raw[0] + np.cumsum(raw[1:] - 128)) & 255
            decoded = np.empty(expected, np.uint8)
            split = (expected + 1) // 2
            decoded[::2], decoded[1::2] = raw[:split], raw[split:]
            packed = decoded.tobytes()
        elif size != expected:
            raise ValueError("Invalid uncompressed EXR size")
        cursor = 0
        for line in range(count):
            for name, size, _ in channels:
                if name == "Z":
                    result[y - ymin + line] = np.frombuffer(packed, "<f4", width, cursor)
                cursor += width * size
    if not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError("Expected finite nonnegative metric Z depth")
    return result
