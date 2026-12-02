import struct
import zlib

import numpy as np
import pytest

from worldrender_bench.depth_exr import depth_z


def scanline_exr(values, compression, *, channel=b"Z", magic=20000630):
    def attribute(name, kind, data):
        return name + b"\0" + kind + b"\0" + struct.pack("<I", len(data)) + data

    height, width = values.shape
    window = struct.pack("<4i", 0, 0, width - 1, height - 1)
    header = (
        struct.pack("<II", magic, 2)
        + attribute(
            b"channels", b"chlist", channel + b"\0" + struct.pack("<iB3xii", 2, 0, 1, 1) + b"\0"
        )
        + attribute(b"compression", b"compression", bytes([compression]))
        + attribute(b"dataWindow", b"box2i", window)
        + attribute(b"displayWindow", b"box2i", window)
        + attribute(b"lineOrder", b"lineOrder", b"\0")
        + attribute(b"pixelAspectRatio", b"float", struct.pack("<f", 1))
        + attribute(b"screenWindowCenter", b"v2f", struct.pack("<ff", 0, 0))
        + attribute(b"screenWindowWidth", b"float", struct.pack("<f", 1))
        + b"\0"
    )
    block_lines = 16 if compression == 3 else 1
    starts = range(0, height, block_lines)
    offset = len(header) + 8 * len(starts)
    offsets, chunks = [], []
    for start in starts:
        raw = values[start : start + block_lines].astype("<f4").tobytes()
        packed = raw
        if compression:
            ordered = raw[::2] + raw[1::2]
            predicted = bytes([ordered[0]]) + bytes(
                (right - left + 128) % 256
                for left, right in zip(ordered, ordered[1:], strict=False)
            )
            packed = zlib.compress(predicted)
            assert len(packed) < len(raw)
        offsets.append(offset)
        chunks.append(struct.pack("<iI", start, len(packed)) + packed)
        offset += len(chunks[-1])
    return header + struct.pack(f"<{len(offsets)}Q", *offsets) + b"".join(chunks)


@pytest.mark.parametrize("compression", [0, 2, 3], ids=["NONE", "ZIPS", "ZIP"])
def test_reads_metric_depth(compression):
    values = np.broadcast_to(np.arange(18, dtype=np.float32)[:, None], (18, 64))
    result = depth_z(scanline_exr(values, compression))
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, values)


@pytest.mark.parametrize(
    ("kwargs", "value", "message"),
    [
        ({"magic": 0}, 1.0, "scanline EXR version 2"),
        ({"channel": b"R"}, 1.0, "float32 Z channel"),
        ({}, -1.0, "nonnegative metric Z"),
    ],
)
def test_rejects_invalid_depth(kwargs, value, message):
    with pytest.raises(ValueError, match=message):
        depth_z(scanline_exr(np.full((1, 1), value), 0, **kwargs))
