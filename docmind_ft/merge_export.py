#!/usr/bin/env python3
"""F6.1: merge the F4 LoRA adapter into the base model and export bf16 weights.

Loads the base model in bf16 ON THE CPU (about 6.5 GB of RAM; check free RAM
first), loads the final adapter (runs/ft-main), merge_and_unload(), and saves
safetensors + tokenizer to B:\\p8\\models\\docmind-ft-merged\\. Records the
SHA-256 of every saved file to B:\\p8\\models\\docmind-ft-merged\\sha256.json.

Usage:
    python -m docmind_ft.merge_export
    python -m docmind_ft.merge_export --adapter runs/ft-main --out B:\\p8\\models\\docmind-ft-merged
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from docmind_ft.train import load_config  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "train_main.yaml")
    parser.add_argument("--adapter", type=Path, default=REPO_ROOT / "runs" / "ft-main")
    parser.add_argument("--out", type=Path, default=Path(r"B:\p8\models\docmind-ft-merged"))
    args = parser.parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = load_config(args.config)
    base_id = cfg["base_model"]
    revision = cfg["revision"]
    print(f"base: {base_id} @ {revision}")
    print(f"adapter: {args.adapter}")
    print(f"out: {args.out}")

    print("loading base model in bf16 on CPU ...")
    model = AutoModelForCausalLM.from_pretrained(
        base_id,
        revision=revision,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    print("loading adapter ...")
    model = PeftModel.from_pretrained(model, str(args.adapter))
    print("merging adapter into base ...")
    model = model.merge_and_unload()
    print("merged. saving ...")
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out), safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(base_id, revision=revision, local_files_only=True)
    tokenizer.save_pretrained(str(args.out))

    print("recording SHA-256 ...")
    hashes = {}
    for path in sorted(args.out.iterdir()):
        if path.is_file():
            hashes[path.name] = sha256_file(path)
    (args.out / "sha256.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for name, digest in sorted(hashes.items()):
        print(f"  {digest}  {name}")
    print(f"done. merged model in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
