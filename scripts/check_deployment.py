"""Deployment guard: verify an Ollama GGUF carries the rope metadata Llama 3 needs.

Usage: python scripts/check_deployment.py [model]   (default: docmind-ft)
Exits 1 if llama.rope.freq_base or the rope_freqs.weight tensor is missing --
the defect that made the F6 artifact degenerate on long prompts (P0-2).
"""

import json
import struct
import sys
from pathlib import Path

MODELS_DIR = Path.home() / ".ollama" / "models"
GGUF_TYPES = {
    0: "u8",
    1: "i8",
    2: "u16",
    3: "i16",
    4: "u32",
    5: "i32",
    6: "f32",
    7: "bool",
    8: "str",
    9: "arr",
    10: "u64",
    11: "i64",
    12: "f64",
}


def blob_for(model: str) -> Path:
    name, _, tag = model.partition(":")
    manifest = (
        MODELS_DIR / "manifests" / "registry.ollama.ai" / "library" / name / (tag or "latest")
    )
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for layer in data["layers"]:
        if layer["mediaType"].endswith("model"):
            return MODELS_DIR / "blobs" / layer["digest"].replace(":", "-")
    raise SystemExit(f"no model layer in manifest for {model}")


def read_gguf(path: Path):
    with path.open("rb") as f:
        assert f.read(4) == b"GGUF", "not a GGUF file"
        struct.unpack("<I", f.read(4))  # version
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

        def read_str():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def read_val(t):
            if t in (0, 1):
                return struct.unpack("<b", f.read(1))[0]
            if t in (2, 3):
                return struct.unpack("<h", f.read(2))[0]
            if t in (4, 5):
                return struct.unpack("<i", f.read(4))[0]
            if t == 6:
                return struct.unpack("<f", f.read(4))[0]
            if t == 7:
                return bool(struct.unpack("<b", f.read(1))[0])
            if t == 8:
                return read_str()
            if t == 9:
                (et,) = struct.unpack("<I", f.read(4))
                (cnt,) = struct.unpack("<Q", f.read(8))
                return [read_val(et) for _ in range(cnt)]
            if t in (10, 11):
                return struct.unpack("<q", f.read(8))[0]
            if t == 12:
                return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"unknown GGUF type {t}")

        kv = {}
        for _ in range(n_kv):
            key = read_str()
            (t,) = struct.unpack("<I", f.read(4))
            kv[key] = read_val(t)
        names = []
        for _ in range(n_tensors):
            names.append(read_str())
            (ndims,) = struct.unpack("<I", f.read(4))
            f.read(8 * ndims)
            f.read(4 + 8)  # ggml type + offset
    return kv, names


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else "docmind-ft"
    kv, names = read_gguf(blob_for(model))
    freq = kv.get("llama.rope.freq_base")
    has_freqs = "rope_freqs.weight" in names
    print(f"model: {model}")
    print(f"  llama.rope.freq_base: {freq if freq is not None else 'MISSING'}")
    print(f"  rope_freqs.weight tensor: {'present' if has_freqs else 'MISSING'}")
    print(f"  tensors: {len(names)} | kv entries: {len(kv)}")
    if freq is None or not has_freqs:
        print(
            "FAIL: rope metadata incomplete -- long prompts will degenerate "
            "(see DECISIONS P0-2 note)"
        )
        return 1
    print("OK: rope metadata complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
