"""Tests for the deployment rope-metadata guard (scripts/check_deployment.py)."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from check_deployment import read_gguf  # noqa: E402


def _gguf(kv: dict, tensors: list[str]) -> bytes:
    def s(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), len(kv))
    for key, (t, val) in kv.items():
        out += s(key) + struct.pack("<I", t)
        if t == 6:  # f32
            out += struct.pack("<f", val)
        elif t == 8:  # str
            out += s(val)
    for name in tensors:
        out += s(name) + struct.pack("<I", 1) + struct.pack("<Q", 64)
        out += struct.pack("<I", 0) + struct.pack("<Q", 0)
    return out


def test_read_gguf_parses_rope_metadata(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(
        _gguf(
            {"llama.rope.freq_base": (6, 500000.0), "general.name": (8, "docmind-ft")},
            ["rope_freqs.weight", "token_embd.weight"],
        )
    )
    kv, names = read_gguf(path)
    assert kv["llama.rope.freq_base"] == 500000.0
    assert kv["general.name"] == "docmind-ft"
    assert "rope_freqs.weight" in names


def test_read_gguf_detects_missing_rope_metadata(tmp_path):
    path = tmp_path / "broken.gguf"
    path.write_bytes(_gguf({"general.name": (8, "broken")}, ["token_embd.weight"]))
    kv, names = read_gguf(path)
    assert kv.get("llama.rope.freq_base") is None
    assert "rope_freqs.weight" not in names
