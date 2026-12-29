#!/usr/bin/env python3
"""Convert a BitNet I2_S GGUF to a TL1 GGUF without the original HF weights.

Both I2_S and TL1 store the same ternary weights {-1, 0, +1} at 2 bits/weight
plus one float32 scale per tensor; they only differ in the packing order.
This script decodes the canonical I2_S layout, re-packs the ternary weights
into the TL1 layout described by include/kernel_config.ini, preserves the
per-tensor scale from the I2_S tensor tail, and copies everything else
(embedding, norms, tokenizer, metadata) verbatim.

Because I2_S and TL1 tensors have the same stored byte size (K*M/4 + 32),
the conversion is done by copying the input GGUF and patching in place:
every I2_S tensor's dtype field (I2_S -> TL1) and its data payload.

The TL1 layout depends on kernel_config.ini: the generated header
(include/bitnet-lut-kernels.h), kernel_config.ini and the resulting GGUF
must always match. Re-run this converter if BM/BK/bm change.

Usage (from the cpp-bitnet root):
  PYTHONPATH=3rdparty/llama.cpp/gguf-py python3 utils/convert-i2s-to-tl1.py \
      models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf \
      models/BitNet-b1.58-2B-4T/ggml-model-tl1.gguf
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys
from configparser import ConfigParser

import numpy as np

# Prefer the gguf-py shipped in the llama.cpp submodule over any system package.
_GGUF_PY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "3rdparty", "llama.cpp", "gguf-py",
)
if os.path.isdir(_GGUF_PY):
    sys.path.insert(0, _GGUF_PY)

GGUF_TYPE_I2_S = 36
GGUF_TYPE_TL1 = 38
LLAMA_FTYPE_MOSTLY_TL1 = 42

# GGUF metadata value types
GGUF_VALUE_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


# ---------------------------------------------------------------------------
# TL1 packing (identical to utils/convert-hf-to-gguf-bitnet.py)
# ---------------------------------------------------------------------------

def process_tl1(weight, BM, BY, bm, by, M, K):
    weight = weight.reshape((M, K // 2)).astype(np.uint8)
    weight = weight.reshape((M // BM, BM, K // 2)).transpose(0, 2, 1)
    weight = weight.reshape((M // BM, K // BY, BY // 2, BM)).transpose(0, 1, 3, 2)
    weight = weight.reshape((M // BM, K // BY, BM // bm, bm, BY // 2)).transpose(0, 1, 2, 4, 3)
    weight = weight.reshape((M // BM, K // BY, BM // bm, BY // by, by // 2, bm)).transpose(0, 1, 2, 3, 5, 4)
    weight = weight.reshape((M // BM, K // BY, BM // bm, BY // by, bm // 16, 16, by // 2)).transpose(0, 1, 2, 3, 4, 6, 5)
    weight = weight.reshape((M // BM, K // BY, BM // bm, BY // by, bm // 16, by // 4, 4 // 2, 16)).transpose(0, 1, 2, 3, 4, 5, 7, 6)
    weight = weight.reshape((M * K // 16 // 4, 16, 4 // 2))
    weight_0 = weight[:, :, 0] << 4
    weight_1 = weight[:, :, 1]
    weight = weight_0 + weight_1
    return weight


def pad_tl1_shape(weight, BM, BY, bm, by, M, K):
    """Pack signed float/ternary weights (M, K) into TL1 bytes."""
    w = np.where(np.abs(weight) < 1e-6, 0.0, weight).astype(np.float32)
    w = np.sign(w)
    weight_num = w.size
    if (M % BM) or (K % BY) or (BM % bm) or (BY % by) or (bm % 16) or (by % 4):
        raise ValueError(f"invalid TL1 tiling M={M} K={K} BM={BM} BK={BY} bm={bm} by={by}")
    pairs = w.reshape((weight_num // 2, 2))
    hi = pairs[:, 0] * 3
    lo = pairs[:, 1]
    codes = (hi + lo).reshape(weight_num // 2) + 4
    codes = codes.reshape((M, K // 2)).astype(np.uint8)
    return process_tl1(codes, BM, BY, bm, by, M, K)


def unpack_tl1(packed: np.ndarray, BM, BY, bm, by, M, K) -> np.ndarray:
    """Inverse of process_tl1 + preprocess_weights_tl1: returns ternary (M, K)."""
    t = packed.reshape((M * K // 64, 16))
    t = np.stack([t >> 4, t & 0x0F], axis=-1)                # (M*K/64, 16, 2)
    t = t.reshape(M // BM, K // BY, BM // bm, BY // by, bm // 16, by // 4, 16, 2)
    t = t.transpose(0, 1, 2, 3, 4, 5, 7, 6)                  # (..., by/4, 2, 16)
    t = t.reshape(M // BM, K // BY, BM // bm, BY // by, bm // 16, by // 2, 16)
    t = t.transpose(0, 1, 2, 3, 4, 6, 5)                     # (..., bm/16, 16, by/2)
    t = t.reshape(M // BM, K // BY, BM // bm, BY // by, bm, by // 2)
    t = t.transpose(0, 1, 2, 3, 5, 4)                        # (..., BY/by, by/2, bm)
    t = t.reshape(M // BM, K // BY, BM // bm, BY // 2, bm)   # (..., BY/2, bm)
    t = t.transpose(0, 1, 2, 4, 3)                           # (..., BM/bm, bm, BY/2)
    t = t.reshape(M // BM, K // BY, BM, BY // 2)
    t = t.transpose(0, 1, 3, 2)                              # (..., K/BY, BY/2, BM)
    t = t.reshape(M // BM, K // 2, BM)
    t = t.transpose(0, 2, 1)                                 # (M/BM, BM, K/2)
    t = t.reshape(M, K // 2).astype(np.int32)
    if int(t.max()) > 8:
        raise ValueError("invalid TL1 code (>8)")
    hi = (t // 3) - 1
    lo = (t % 3) - 1
    out = np.stack([hi, lo], axis=-1).reshape(M, K)
    return out.astype(np.int8)


# ---------------------------------------------------------------------------
# I2_S canonical layout (matches dequantize_row_i2_s / quantize_i2_s)
# ---------------------------------------------------------------------------

def decode_i2s(packed: np.ndarray, M: int, K: int) -> np.ndarray:
    """Decode canonical I2_S packed weights to ternary int8 (M, K).

    Within every 128-element group (32 bytes), byte gp holds elements
    gp, 32+gp, 64+gp, 96+gp at bits 6, 4, 2, 0. Codes: 0=-1, 1=0, 2=+1.
    """
    if K % 128 != 0:
        raise ValueError(f"I2_S requires K divisible by 128, got {K}")
    b = packed[: M * K // 4].reshape(M, K // 128, 32)
    codes = np.empty((M, K // 128, 4, 32), dtype=np.uint8)
    codes[:, :, 0, :] = (b >> 6) & 3
    codes[:, :, 1, :] = (b >> 4) & 3
    codes[:, :, 2, :] = (b >> 2) & 3
    codes[:, :, 3, :] = b & 3
    codes = codes.reshape(M, K)
    if int(codes.max()) > 2:
        raise ValueError("I2_S contains unused code 3")
    return (codes.astype(np.int8) - 1).reshape(M, K)


# ---------------------------------------------------------------------------
# TL1 tiling from kernel_config.ini
# ---------------------------------------------------------------------------

def load_kernel_config(path: str):
    config = ConfigParser()
    if not os.path.exists(path):
        raise FileNotFoundError(f"kernel config not found: {path}")
    config.read(path)
    shapes = {}
    for section in config.sections():
        m = int(config.get(section, "m"))
        k = int(config.get(section, "k"))
        bm = int(config.get(section, "bm"))
        bk = int(config.get(section, "bk"))
        bmm = int(config.get(section, "bmm"))
        by = 256 // bmm
        shapes[(m, k)] = (bm, bk, bmm, by)
    if not shapes:
        raise ValueError(f"no [Kernels_*] entries in {path}")
    return shapes


# ---------------------------------------------------------------------------
# Minimal GGUF header parser (only to locate dtype and file_type fields)
# ---------------------------------------------------------------------------

def _skip_value(buf: bytes, pos: int, vtype: int) -> int:
    if vtype in GGUF_VALUE_SIZES:
        return pos + GGUF_VALUE_SIZES[vtype]
    if vtype == 8:  # STRING
        n = struct.unpack_from("<Q", buf, pos)[0]
        return pos + 8 + n
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        for _ in range(count):
            pos = _skip_value(buf, pos, elem_type)
        return pos
    raise ValueError(f"unknown GGUF value type {vtype}")


def scan_gguf(header: bytes):
    """Return (tensor_dtype_positions: dict[name,pos], file_type_pos, n_tensors, n_kv)."""
    assert header[:4] == b"GGUF", "not a GGUF file"
    version = struct.unpack_from("<I", header, 4)[0]
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version}")
    n_tensors, n_kv = struct.unpack_from("<QQ", header, 8)
    pos = 24
    file_type_pos = None
    for _ in range(n_kv):
        klen = struct.unpack_from("<Q", header, pos)[0]
        pos += 8
        key = header[pos : pos + klen].decode("utf-8", errors="replace")
        pos += klen
        vtype = struct.unpack_from("<I", header, pos)[0]
        pos += 4
        if key == "general.file_type" and vtype == 4:
            file_type_pos = pos
        pos = _skip_value(header, pos, vtype)
    dtype_positions = {}
    for _ in range(n_tensors):
        nlen = struct.unpack_from("<Q", header, pos)[0]
        pos += 8
        name = header[pos : pos + nlen].decode("utf-8", errors="replace")
        pos += nlen
        n_dims = struct.unpack_from("<I", header, pos)[0]
        pos += 4 + 8 * n_dims
        dtype_positions[name] = pos
        pos += 4 + 8  # ggml_type (u32) + offset (u64)
    return dtype_positions, file_type_pos, n_tensors, n_kv


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def convert(src: str, dst: str, config_path: str, verify: bool = True) -> None:
    # Import here so --help works without the submodule on PYTHONPATH;
    # the caller passes PYTHONPATH=3rdparty/llama.cpp/gguf-py.
    import gguf

    shapes = load_kernel_config(config_path)
    print(f"kernel config: {len(shapes)} shapes from {config_path}")
    for (m, k), (bm, bk, bmm, by) in sorted(shapes.items()):
        print(f"  M={m:5d} K={k:5d}: BM={bm} BK={bk} bm={bmm} by={by}")

    reader = gguf.GGUFReader(src, "r")
    n_i2s = sum(1 for t in reader.tensors if t.tensor_type == gguf.GGMLQuantizationType.I2_S)
    print(f"input: {src} ({len(reader.tensors)} tensors, {n_i2s} I2_S)")

    # Locate dtype metadata fields in the header (read a generous prefix).
    with open(src, "rb") as f:
        header = f.read(64 * 1024 * 1024)
    dtype_positions, file_type_pos, _, _ = scan_gguf(header)
    del header

    # Sanity: every I2_S tensor shape must be covered by kernel_config.ini.
    jobs = []
    for t in reader.tensors:
        if t.tensor_type != gguf.GGMLQuantizationType.I2_S:
            continue
        K, M = int(t.shape[0]), int(t.shape[1])
        if (M, K) not in shapes:
            raise NotImplementedError(
                f"I2_S tensor {t.name} has shape [K={K}, M={M}], not in {config_path}"
            )
        bm, bk, bmm, by = shapes[(M, K)]
        off = int(t.data_offset)
        packed_len = M * K // 4
        tail_len = 32
        if t.data.shape[0] < packed_len + tail_len:
            raise ValueError(f"{t.name}: stored size {t.data.shape[0]} < {packed_len + tail_len}")
        jobs.append((t.name, M, K, off, packed_len, tail_len, bm, bk, bmm, by))

    print(f"copying {src} -> {dst}")
    shutil.copyfile(src, dst)

    src_mm = np.memmap(src, dtype=np.uint8, mode="r")
    dst_mm = np.memmap(dst, dtype=np.uint8, mode="r+")

    try:
        for idx, (name, M, K, off, packed_len, tail_len, bm, bk, bmm, by) in enumerate(jobs):
            data = np.asarray(src_mm[off : off + packed_len + tail_len])
            scale = np.frombuffer(data[packed_len : packed_len + 4].tobytes(), dtype=np.float32)[0]
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError(f"{name}: invalid scale {scale}")

            ternary = decode_i2s(data, M, K)
            packed_tl1 = pad_tl1_shape(ternary.astype(np.float32), bm, bk, bmm, by, M, K)
            payload = np.zeros(packed_len + tail_len, dtype=np.uint8)
            payload[:packed_len] = packed_tl1.reshape(-1)
            payload[packed_len : packed_len + 4] = np.frombuffer(
                np.float32(scale).tobytes(), dtype=np.uint8
            )

            if verify:
                roundtrip = unpack_tl1(payload[:packed_len].reshape(-1), bm, bk, bmm, by, M, K)
                if not np.array_equal(roundtrip, ternary):
                    raise AssertionError(f"{name}: TL1 round-trip mismatch")

            dst_mm[off : off + packed_len + tail_len] = payload
            # Patch dtype I2_S -> TL1
            dtype_pos = dtype_positions[name]
            dst_mm[dtype_pos : dtype_pos + 4] = np.frombuffer(
                struct.pack("<I", GGUF_TYPE_TL1), dtype=np.uint8
            )

            if (idx + 1) % 30 == 0 or idx + 1 == len(jobs):
                print(f"  converted {idx + 1}/{len(jobs)} tensors (TL1)")

        if file_type_pos is not None:
            dst_mm[file_type_pos : file_type_pos + 4] = np.frombuffer(
                struct.pack("<I", LLAMA_FTYPE_MOSTLY_TL1), dtype=np.uint8
            )
        dst_mm.flush()
    finally:
        del dst_mm
        del src_mm

    # Re-read with gguf to confirm the patched file is structurally valid.
    out = gguf.GGUFReader(dst, "r")
    n_tl1 = sum(1 for t in out.tensors if t.tensor_type == gguf.GGMLQuantizationType.TL1)
    n_i2s_out = sum(1 for t in out.tensors if t.tensor_type == gguf.GGMLQuantizationType.I2_S)
    print(f"output: {dst} ({len(out.tensors)} tensors, {n_tl1} TL1, {n_i2s_out} I2_S)")
    if n_tl1 != len(jobs) or n_i2s_out != 0:
        raise RuntimeError("output tensor type check failed")
    print("OK: lossless I2_S -> TL1 conversion" + (" (round-trip verified)" if verify else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert BitNet I2_S GGUF to TL1 GGUF")
    parser.add_argument("input", help="input ggml-model-i2_s.gguf")
    parser.add_argument("output", help="output ggml-model-tl1.gguf")
    parser.add_argument(
        "--config",
        default=os.path.join("include", "kernel_config.ini"),
        help="TL1 kernel config generated by utils/codegen_tl1.py (default: include/kernel_config.ini)",
    )
    parser.add_argument("--no-verify", action="store_true", help="skip per-tensor round-trip check")
    args = parser.parse_args()
    convert(args.input, args.output, args.config, verify=not args.no_verify)


if __name__ == "__main__":
    main()
