#!/usr/bin/env python3
"""Losslessly pack Q8 attention projections and LM head into Apple9 Metal 4 lane order (q8-bank)."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
import numpy as np


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_vocab_order(assets: Path) -> np.ndarray:
    b = (assets / "bytes.bpe").read_bytes()
    pos = 8
    select = []
    for i in range(200_000):
        (n,) = struct.unpack_from("<I", b, pos)
        x = b[pos + 4 : pos + 4 + n]
        if i < 4096 or n == 1 or x.isascii() or b"\xe2\x80" in x:
            select.append(i)
        pos += n + 4
    keep = set(select) | set(range(200_000, 202_048))
    keep.update(sorted(set(range(200_000)) - keep)[: (-len(keep)) % 1024])
    ids = np.array(sorted(keep) + sorted(set(range(202_048)) - keep), dtype="<u4")
    assert len(keep) == 128_000 and np.array_equal(np.sort(ids), np.arange(202_048))
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description="Build lossless Q8 attention + LM head bank from JANGH2 safetensors.")
    ap.add_argument("--src", required=True, type=Path, help="Path to OsaurusAI/Muse-Glimmer-1.5-30B-JANGH2")
    ap.add_argument("--assets", required=True, type=Path, help="Path to assets directory with layout.json & bytes.bpe")
    ap.add_argument("--out", required=True, type=Path, help="Destination directory for q8-bank")
    args = ap.parse_args()

    layout = json.loads((args.assets / "layout.json").read_text())
    assert layout["revision"] == "e937ba1ff7043485ab9b244a96e372ce455aa6f3"
    args.out.mkdir(parents=True, exist_ok=False)

    order = build_vocab_order(args.assets)
    (args.out / "order.bin").open("xb").write(order.tobytes())
    assert (args.out / "order.bin").read_bytes() == order.tobytes()

    def bind(key: str, n: int, d: int, type_name: str, item: int):
        b = layout["tensors"][key]
        assert b["shape"] == [n, d] and b["dtype"] == type_name and b["bytes"] == n * d * item
        f = args.src / layout["files"][b["shard"]]
        assert f.stat().st_size == layout["sizes"][b["shard"]] and b["offset"] + b["bytes"] <= f.stat().st_size
        return np.memmap(f, mode="r", offset=b["offset"], dtype="u1", shape=(n, d * item))

    def page(x, s, b):
        rows, cols = x.shape
        f = cols // 64
        q = x.reshape(-1, 2, 4, f, 8, 2, 2, 2).transpose(0, 3, 1, 5, 2, 6, 4, 7).reshape(-1, 2048)
        meta = np.stack([s.reshape(-1, 8, f, 2), b.reshape(-1, 8, f, 2)], axis=3)
        return np.concatenate([q, meta.transpose(0, 2, 1, 3, 4).reshape(-1, 128)], axis=1)

    lanes = np.arange(32)
    m = ((lanes // 4) & 4) + (lanes // 2) % 4
    n = ((lanes // 4) & 2) * 2 + 2 * (lanes % 2)
    offset = (m * 64 + n)[:, None] + np.arange(8).repeat(2) * 8 + np.tile([0, 1], 8)
    inverse = np.argsort(offset.ravel())

    def verify(payload, x, s, b) -> None:
        q = payload[:, :2048].reshape(-1, 512)[:, inverse].reshape(len(x) // 8, -1, 8, 64)
        assert np.array_equal(q.transpose(0, 2, 1, 3).reshape(x.shape), x)
        meta = payload[:, 2048:].reshape(len(x) // 8, -1, 8, 4).transpose(0, 2, 1, 3)
        assert np.array_equal(meta[:, :, :, :2].reshape(s.shape), s)
        assert np.array_equal(meta[:, :, :, 2:].reshape(b.shape), b)

    manifest = {"revision": layout["revision"], "order": sha(order.tobytes()), "files": [], "bytes": 0, "matrices": 0}
    for layer in range(53):
        name = f"{layer}.bin"
        if layer == 52:
            group = [("lm_head", 202_048, 6656)]
        else:
            group = [
                (f"model.layers.{layer}.self_attn.{k}_proj", rows, cols)
                for k, rows, cols in [
                    ("q", 4096, 6656),
                    ("k", 256, 6656),
                    ("v", 256, 6656),
                    ("gate", 4096, 6656),
                    ("o", 6656, 4096),
                ]
            ]
        digest = hashlib.sha256()
        with (args.out / name).open("xb") as file:
            for key, rows, cols in group:
                tensors = [bind(key + ".weight", rows, cols // 4, "U32", 4)] + [
                    bind(key + "." + k, rows, cols // 64, "BF16", 2) for k in ("scales", "biases")
                ]
                for lo in range(0, rows, 1024):
                    ids = slice(lo, min(lo + 1024, rows))
                    select = order[ids] if layer == 52 else ids
                    x, s, b = (t[select] for t in tensors)
                    a = page(x, s, b)
                    assert a.size == x.size + s.size + b.size and a.flags.c_contiguous
                    verify(a, x, s, b)
                    assert file.write(a) == a.size
                    digest.update(a)
                manifest["matrices"] += 1
        path = args.out / name
        with path.open("rb") as fh:
            assert hashlib.file_digest(fh, "sha256").digest() == digest.digest()
        info = {"name": name, "bytes": path.stat().st_size, "digest": digest.hexdigest()}
        manifest["files"].append(info)
        manifest["bytes"] += info["bytes"]
        print(f"verified {name}: {info['bytes']} bytes", flush=True)

    assert manifest["bytes"] == 6_136_006_656 and manifest["matrices"] == 261
    raw = json.dumps(manifest, indent=2).encode()
    (args.out / "ready.json").open("xb").write(raw)
    print("payload:", manifest["bytes"], "matrices:", manifest["matrices"], "manifest:", sha(raw))


if __name__ == "__main__":
    main()
