#!/usr/bin/env python3
"""Losslessly pack 2-bit JANGH2 MLP weights into Apple9 8x8 SIMD-group lane order (Muse-MMA-v1)."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Muse-MMA-v1 lossless 2-bit MLP bank from JANGH2 safetensors.")
    ap.add_argument("--src", required=True, type=Path, help="Path to OsaurusAI/Muse-Glimmer-1.5-30B-JANGH2")
    ap.add_argument("--assets", required=True, type=Path, help="Path to assets directory containing layout.json")
    ap.add_argument("--out", required=True, type=Path, help="Destination directory for Muse-MMA-v1")
    args = ap.parse_args()

    layout = json.loads((args.assets / "layout.json").read_text())
    assert layout["revision"] == "e937ba1ff7043485ab9b244a96e372ce455aa6f3"
    args.out.mkdir(parents=True, exist_ok=False)
    sha = hashlib.sha256()

    lane = np.arange(32)
    r = (lane // 4 & 4) + (lane // 2 % 4)
    c = (lane // 4 & 2) * 2 + (lane % 2) * 2
    idx = r * 4 + c // 2
    assert sorted(idx.tolist()) == list(range(32))
    inv = np.argsort(idx)

    def convert(i: int, name: str):
        meta = layout["tensors"][f"model.layers.{i}.mlp.{name}_proj.tq2_packed"]
        _, rows, words = meta["shape"]
        raw = np.memmap(
            args.src / layout["files"][meta["shard"]],
            dtype="u1",
            mode="r",
            offset=meta["offset"],
            shape=(rows, words * 4),
        )
        x = raw.reshape(rows // 8, 8, words // 4, 8, 2).transpose(0, 2, 1, 4, 3)
        return x.reshape(rows // 8, words // 4, 16, 8)[:, :, idx // 2, :], raw

    def pack(i: int, name: str):
        x, raw = convert(i, name)
        q = (x >> ((idx % 2) * 4).astype("u1")[None, None, :, None]) & 15
        z = (q[:, :, :, ::2] | (q[:, :, :, 1::2] << 4)).copy(order="C")
        assert z.nbytes == raw.nbytes == 33_226_752
        return z, raw

    def verify(z, raw) -> None:
        q = np.empty((*z.shape[:-1], 8), dtype="u1")
        q[:, :, :, ::2] = z & 15
        q[:, :, :, 1::2] = z >> 4
        q = q[:, :, inv, :]
        x = q[:, :, ::2, :] | (q[:, :, 1::2, :] << 4)
        check = x.reshape(len(x), -1, 8, 2, 8).transpose(0, 2, 1, 4, 3).reshape(raw.shape)
        if not np.array_equal(check, raw):
            raise ValueError("inverse mismatch")

    for i in range(52):
        path = args.out / f"{i}.bin"
        with path.open("xb") as f:
            for name in ("gate", "up", "down"):
                z, raw = pack(i, name)
                z.tofile(f)
                f.flush()
                out = np.memmap(path, mode="r", dtype="u1", offset=f.tell() - z.nbytes, shape=z.shape)
                verify(out, raw)
                sha.update(out)
                del out, z, raw
        print(f"layer {i:02d}: {path.stat().st_size} bytes {sha.hexdigest()[:14]}", flush=True)

    (args.out / "READY.json").write_text(
        json.dumps({"source": layout["revision"], "digest": sha.hexdigest(), "layers": 52}) + "\n"
    )
    print("digest:", sha.hexdigest())


if __name__ == "__main__":
    main()
