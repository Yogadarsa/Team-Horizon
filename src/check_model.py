#!/usr/bin/env python3
"""
Quick check of a model before we download it (no GPU, only small files are downloaded).

Shows: size on disk, whether access must be requested (gated), whether it needs remote code,
and whether its chat template takes a system message. A and B send a system message, so a model
whose template drops or refuses it would not run under the same conditions.

    HF_HUB_CACHE=/tmp/hf_cache python src/check_model.py ByteDance-Seed/Seed-Coder-8B-Instruct
"""
import shutil
import sys

from huggingface_hub import HfApi, hf_hub_download

model_id = sys.argv[1]
api = HfApi()
info = api.model_info(model_id, files_metadata=True)
weights = [s for s in info.siblings if s.rfilename.endswith((".safetensors", ".bin"))]
size_gb = sum(s.size or 0 for s in weights) / 1e9
print(f"model:         {model_id}")
print(f"gated:         {info.gated}")
print(f"license:       {(info.card_data or {}).get('license')}")
print(f"weights:       {len(weights)} files, {size_gb:.1f} GB")

import json  # noqa: E402
try:
    cfg = json.load(open(hf_hub_download(model_id, "config.json")))
except Exception as e:  # gated model without access, or no internet
    sys.exit(f"could not download config.json: {type(e).__name__}: {str(e)[:200]}")
print(f"architecture:  {cfg.get('architectures')} / {cfg.get('model_type')}")
print(f"remote code:   {'needed' if cfg.get('auto_map') else 'not needed'}")

from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(model_id)
marker = "SYSTEM-MARKER-1234"
msgs = [{"role": "system", "content": marker}, {"role": "user", "content": "Write a function f."}]
try:
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    print(f"system message: {'kept' if marker in text else 'DROPPED by the template'}")
    print("prompt the model would see:\n" + "-" * 60 + f"\n{text}\n" + "-" * 60)
except Exception as e:  # some templates raise on a system role
    print(f"system message: REFUSED by the template ({e})")

for path in ("/tmp", str(__import__('pathlib').Path.home())):
    free = shutil.disk_usage(path).free / 1e9
    print(f"free on {path:<20} {free:.0f} GB  ({'enough' if free > size_gb + 5 else 'NOT enough'})")
