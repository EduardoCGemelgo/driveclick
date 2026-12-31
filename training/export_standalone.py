#!/usr/bin/env python3
"""Funde Qwen/Qwen2.5-3B-Instruct + lora_adapter em um modelo DriveClick standalone offline.

Saída em runtime/models/driveclick-hybrid-3b-standalone/:
  - model-*.safetensors + config.json + generation_config.json (backbone já fundido)
  - tokenizer.json + tokenizer_config.json + chat_template.jinja
  - decision_heads.pt (4 cabeças tipadas 0-token)
  - calibration.json (is_risky=0.25, goal_done=1.0, needs_thinking=0.25)
  - hybrid_eval_metrics.json + train.log
  - driveclick_manifest.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from hybrid_decision_model import KEYS, NOUL_NAMES, OPS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B")
    ap.add_argument(
        "--artifacts-dir",
        type=Path,
        default=ROOT / "runtime" / "models" / "driveclick-hybrid-4b",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "runtime" / "models" / "driveclick-hybrid-4b-standalone",
    )
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = args.artifacts_dir / "lora_adapter"
    heads_file = args.artifacts_dir / "decision_heads.pt"
    assert adapter_dir.is_dir(), f"LoRA adapter ausente: {adapter_dir}"
    assert heads_file.is_file(), f"decision_heads.pt ausente: {heads_file}"

    t0 = time.perf_counter()
    print(f"[MERGE] Carregando base {args.base_model} na CPU (bfloat16)...", flush=True)
    kwargs = {"low_cpu_mem_usage": True}
    try:
        base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, **kwargs)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, **kwargs)

    print(f"[MERGE] Aplicando LoRA de {adapter_dir}...", flush=True)
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    print("[MERGE] Executando merge_and_unload()...", flush=True)
    merged = peft_model.merge_and_unload()
    merged.config.use_cache = True

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[MERGE] Salvando modelo standalone em {args.out_dir}...", flush=True)
    merged.save_pretrained(str(args.out_dir), safe_serialization=True)

    # Prefer tokenizer saved with adapter to guarantee exact chat template / special tokens.
    tok_src = str(adapter_dir) if (adapter_dir / "tokenizer.json").is_file() else args.base_model
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False)
    tokenizer.save_pretrained(str(args.out_dir))

    for fname in ("decision_heads.pt", "calibration.json", "hybrid_eval_metrics.json", "train.log"):
        src = args.artifacts_dir / fname
        if src.is_file():
            shutil.copy2(src, args.out_dir / fname)

    cal_path = args.out_dir / "calibration.json"
    if cal_path.is_file():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
    else:
        cal = {
            "temperatures": {name: 1.0 for name in NOUL_NAMES},
            "noul_names": NOUL_NAMES,
        }
        cal_path.write_text(json.dumps(cal, indent=2, ensure_ascii=False), encoding="utf-8")

    notice_text = (
        "Hybrid Model (for DriveClick)\n"
        "=============================\n\n"
        f"Base backbone: {args.base_model}\n"
        "License: Apache License 2.0 (commercial use, API hosting, and redistribution permitted).\n\n"
        "Changes made by DriveClick:\n"
        "- LoRA fine-tuning merged into backbone weights\n"
        "- Added 0-token typed decision heads (op_head, key_head, noul_head, target_head)\n"
        "- Added post-training temperature calibration (calibration.json)\n"
    )
    (args.out_dir / "NOTICE.txt").write_text(notice_text, encoding="utf-8")

    manifest = {
        "format": "driveclick-hybrid-standalone-v1",
        "name": "Hybrid-4B" if "4b" in args.out_dir.name.lower() else "Hybrid",
        "software": "DriveClick",
        "license": "Apache-2.0",
        "standalone": True,
        "merged_from": args.base_model,
        "ops": OPS,
        "keys": KEYS,
        "noul_names": NOUL_NAMES,
        "temperatures": cal.get("temperatures", {}),
        "requires_peft_at_runtime": False,
    }
    (args.out_dir / "driveclick_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    print(f"[OK] Modelo standalone salvo em {args.out_dir} ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
