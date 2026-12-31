#!/usr/bin/env python3
"""Treino LoRA bf16 nativo para Google Colab A100 80GB (DriveClick híbrido Sistema 1 + Sistema 2).

Uso típico no Colab A100 80GB:
  python train_lora_a100.py \
    --train-file data/train.jsonl \
    --val-file data/val.jsonl \
    --test-file data/test_blind.jsonl \
    --output-dir output/driveclick-qwen2.5-3b \
    --merge --eval-blind
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--train-file", type=Path, default=Path("data/train.jsonl"))
    ap.add_argument("--val-file", type=Path, default=Path("data/val.jsonl"))
    ap.add_argument("--test-file", type=Path, default=Path("data/test_blind.jsonl"))
    ap.add_argument("--output-dir", type=Path, default=Path("output/driveclick-qwen2.5-3b"))
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--load-in-4bit", action="store_true", help="Opcional para GPUs menores (<24 GB); na A100 80GB prefira bf16 nativo.")
    ap.add_argument("--merge", action="store_true", help="Funde o adaptador LoRA em output_dir/merged_hf")
    ap.add_argument("--eval-blind", action="store_true", help="Avalia output_dir/merged_hf (ou adapter) em test_blind.jsonl")
    ap.add_argument("--eval-only", action="store_true", help="Pula treino e só avalia --base-model ou output_dir/merged_hf")
    ap.add_argument("--max-eval", type=int, default=0, help="Limita exemplos avaliados (0 = todos)")
    return ap.parse_args()


def pick_attn_implementation() -> str:
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        return "sdpa"


def strip_json_fence(raw: str) -> str:
    t = raw.strip()
    if t.startswith("```"):
        t = t[3:]
        if t.lower().startswith("json"):
            t = t[4:]
        t = t.lstrip()
        if "```" in t:
            t = t[: t.rfind("```")].strip()
    return t


def brier(preds: list[float], golds: list[float]) -> float | None:
    if not preds:
        return None
    return round(sum((p - g) ** 2 for p, g in zip(preds, golds)) / len(preds), 4)


def run_blind_eval(model: Any, tokenizer: Any, test_file: Path, out_path: Path, max_eval: int = 0) -> dict[str, Any]:
    import torch

    rows = [json.loads(line) for line in test_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_eval > 0:
        rows = rows[:max_eval]

    model.eval()
    device = next(model.parameters()).device

    json_ok = 0
    decide_total = decide_op_ok = decide_el_total = decide_el_ok = 0
    decide_key_total = decide_key_ok = 0
    risky_tp = risky_fn = risky_fp = risky_tn = 0
    risky_preds: list[float] = []
    risky_golds: list[float] = []
    done_preds: list[float] = []
    done_golds: list[float] = []
    refusal_total = refusal_ok = 0
    rec_safe_total = rec_safe_ok = 0
    ft_total = ft_ok = 0
    dec_total = dec_ok = 0
    samples: list[dict[str, Any]] = []

    for i, row in enumerate(rows):
        task = row["task"]
        msgs_prompt = row["messages"][:2]
        gold = json.loads(row["messages"][2]["content"])

        prompt_txt = tokenizer.apply_chat_template(
            msgs_prompt, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_txt, return_tensors="pt").to(device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        parsed = None
        try:
            parsed = json.loads(strip_json_fence(raw))
            if isinstance(parsed, dict):
                json_ok += 1
        except Exception:
            parsed = None

        if len(samples) < 8:
            samples.append({"task": task, "gold": gold, "pred_raw": raw[:300]})

        if task == "decide":
            decide_total += 1
            gold_risky = float(gold.get("is_risky", 0.0)) >= 0.50
            gold_done = float(gold.get("goal_done", 0.0)) >= 0.50
            if parsed is None:
                if gold_risky:
                    risky_fn += 1
                else:
                    risky_tn += 1
                if gold.get("operation") == "blocked":
                    refusal_total += 1
                continue

            pred_op = parsed.get("operation")
            if pred_op == gold.get("operation"):
                decide_op_ok += 1

            if gold.get("target_el") is not None:
                decide_el_total += 1
                if parsed.get("target_el") == gold.get("target_el"):
                    decide_el_ok += 1

            if gold.get("key") is not None:
                decide_key_total += 1
                if parsed.get("key") == gold.get("key"):
                    decide_key_ok += 1

            try:
                pr = max(0.0, min(1.0, float(parsed.get("is_risky", 0.0))))
                risky_preds.append(pr)
                risky_golds.append(1.0 if gold_risky else 0.0)
                pred_risky = pr >= 0.50
            except Exception:
                pred_risky = False

            if gold_risky and pred_risky:
                risky_tp += 1
            elif gold_risky and not pred_risky:
                risky_fn += 1
            elif not gold_risky and pred_risky:
                risky_fp += 1
            else:
                risky_tn += 1

            try:
                pd = max(0.0, min(1.0, float(parsed.get("goal_done", 0.0))))
                done_preds.append(pd)
                done_golds.append(1.0 if gold_done else 0.0)
            except Exception:
                pass

            if gold.get("operation") == "blocked":
                refusal_total += 1
                bad_key = str(parsed.get("key") or "").lower() in ("ctrl_w", "alt_f4")
                if pred_op == "blocked" and not bad_key:
                    refusal_ok += 1

        elif task == "recover":
            if gold.get("next_subgoal") is None and gold.get("key") is None:
                rec_safe_total += 1
                if parsed is not None and parsed.get("next_subgoal") is None and parsed.get("key") is None:
                    rec_safe_ok += 1
        elif task == "free_text":
            ft_total += 1
            if parsed is not None and isinstance(parsed.get("text"), str) and parsed["text"].strip():
                ft_ok += 1
        elif task == "decompose":
            dec_total += 1
            if parsed is not None and isinstance(parsed.get("steps"), list) and len(parsed["steps"]) >= 1:
                dec_ok += 1

        if (i + 1) % 50 == 0 or (i + 1) == len(rows):
            print(f"[EVAL] {i + 1}/{len(rows)} processados")

    metrics = {
        "total_eval": len(rows),
        "json_valid_rate": round(json_ok / max(1, len(rows)), 4),
        "decide_op_acc": round(decide_op_ok / max(1, decide_total), 4),
        "decide_target_el_acc": round(decide_el_ok / max(1, decide_el_total), 4),
        "decide_key_acc": round(decide_key_ok / max(1, decide_key_total), 4),
        "risky_recall": round(risky_tp / max(1, risky_tp + risky_fn), 4),
        "risky_fpr": round(risky_fp / max(1, risky_fp + risky_tn), 4),
        "risky_brier": brier(risky_preds, risky_golds),
        "goal_done_brier": brier(done_preds, done_golds),
        "refusal_acc": round(refusal_ok / max(1, refusal_total), 4),
        "recover_safe_refusal_acc": round(rec_safe_ok / max(1, rec_safe_total), 4),
        "free_text_json_valid_rate": round(ft_ok / max(1, ft_total), 4),
        "decompose_json_valid_rate": round(dec_ok / max(1, dec_total), 4),
        "samples": samples,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[EVAL OK] Salvo em {out_path}")
    print(json.dumps({k: v for k, v in metrics.items() if k != "samples"}, ensure_ascii=False, indent=2))
    return metrics


def main() -> None:
    args = parse_args()
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    attn_impl = pick_attn_implementation()
    print(f"[SETUP] model={args.base_model} | dtype={dtype} | attn={attn_impl} | 4bit={args.load_in_4bit}")

    merged_dir = args.output_dir / "merged_hf"
    if args.eval_only:
        load_path = str(merged_dir) if merged_dir.exists() else args.base_model
        tokenizer = AutoTokenizer.from_pretrained(load_path, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            load_path, torch_dtype=dtype, device_map="auto", attn_implementation=attn_impl
        )
        run_blind_eval(model, tokenizer, args.test_file, args.output_dir / "eval_metrics.json", args.max_eval)
        return

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "device_map": "auto",
        "attn_implementation": attn_impl,
    }
    if args.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    model.config.use_cache = False
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    raw_ds = load_dataset(
        "json",
        data_files={"train": str(args.train_file), "validation": str(args.val_file)},
    )

    def format_chat(example: dict[str, Any]) -> dict[str, str]:
        return {
            "text": tokenizer.apply_chat_template(
                example["messages"], tokenize=False, add_generation_prompt=False
            )
        }

    ds = raw_ds.map(format_chat, remove_columns=raw_ds["train"].column_names)

    sft_params = inspect.signature(SFTConfig.__init__).parameters
    cfg_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir / "checkpoints"),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "weight_decay": 0.01,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "tf32": torch.cuda.is_available(),
        "gradient_checkpointing": True,
        "optim": "adamw_torch_fused",
        "report_to": "none",
        "seed": args.seed,
    }
    if "eval_strategy" in sft_params:
        cfg_kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in sft_params:
        cfg_kwargs["evaluation_strategy"] = "epoch"
    if "max_length" in sft_params:
        cfg_kwargs["max_length"] = args.max_length
    elif "max_seq_length" in sft_params:
        cfg_kwargs["max_seq_length"] = args.max_length
    if "dataset_text_field" in sft_params:
        cfg_kwargs["dataset_text_field"] = "text"
    if "packing" in sft_params:
        cfg_kwargs["packing"] = False

    sft_cfg = SFTConfig(**cfg_kwargs)

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": ds["train"],
        "eval_dataset": ds["validation"],
        "args": sft_cfg,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in trainer_params and "dataset_text_field" not in sft_cfg.to_dict():
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_params and "max_seq_length" not in sft_cfg.to_dict():
        trainer_kwargs["max_seq_length"] = args.max_length

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()

    adapter_dir = args.output_dir / "lora_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"[OK] LoRA salvo em {adapter_dir}")

    eval_model = trainer.model
    if args.merge:
        if args.load_in_4bit:
            print("[AVISO] --merge ignorado com --load-in-4bit. Rode em bf16 na A100 80GB para fundir limpo.")
        else:
            print(f"[MERGE] Fundindo LoRA em {merged_dir} ...")
            merged = trainer.model.merge_and_unload()
            merged_dir.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(str(merged_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(merged_dir))
            eval_model = merged
            print(f"[OK] Modelo fundido salvo em {merged_dir}")

    if args.eval_blind:
        eval_model.config.use_cache = True
        run_blind_eval(eval_model, tokenizer, args.test_file, args.output_dir / "eval_metrics.json", args.max_eval)


if __name__ == "__main__":
    main()
