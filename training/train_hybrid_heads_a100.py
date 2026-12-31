#!/usr/bin/env python3
"""Treina conjuntamente LoRA bf16 + cabeças tipadas 0-token do DriveClick (Colab A100).

Otimizado para máxima velocidade em A100 40GB/80GB:
  - pré-tokeniza train/val/test uma única vez antes do loop de épocas;
  - usa batch_size=16, grad_accum=1 (sem `lm_head` de 152k tokens);
  - imprime progresso `flush=True` a cada 50 passos e salva checkpoint ao fim de cada época.

Uso:
  python train_hybrid_heads_a100.py \
    --base-model Qwen/Qwen2.5-3B-Instruct \
    --train-file data/heads_train.jsonl \
    --val-file data/heads_val.jsonl \
    --test-file data/heads_test_blind.jsonl \
    --output-dir output/driveclick-hybrid-3b
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from hybrid_decision_model import (
    KEYS,
    NOUL_NAMES,
    OPS,
    brier_score,
    build_hybrid_model,
    ece_score,
    fit_temperature_scaling_pure,
    sigmoid,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B")
    ap.add_argument("--train-file", type=Path, default=Path("data/heads_train.jsonl"))
    ap.add_argument("--val-file", type=Path, default=Path("data/heads_val.jsonl"))
    ap.add_argument("--test-file", type=Path, default=Path("data/heads_test_blind.jsonl"))
    ap.add_argument("--output-dir", type=Path, default=Path("output/driveclick-hybrid-4b"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--head-lr", type=float, default=5e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="Desativa gradient checkpointing (muito mais rápido na A100 80GB)")
    return ap.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def find_element_token_positions(
    tokenizer: Any,
    prompt: str,
    elem_keys: list[str],
    max_length: int,
) -> tuple[list[int], list[int]]:
    """Retorna `(input_ids, elem_token_positions)` em uma única chamada ao tokenizer."""
    enc = tokenizer(
        prompt,
        add_special_tokens=True,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
    )
    input_ids: list[int] = enc["input_ids"]
    offsets = enc["offset_mapping"]
    last_idx = max(0, len(offsets) - 1)
    positions: list[int] = []
    for ek in elem_keys:
        needle = f"[{ek}]"
        char_pos = prompt.find(needle)
        if char_pos < 0:
            needle = f'"{ek}"'
            char_pos = prompt.find(needle)
        if char_pos < 0:
            needle = ek
            char_pos = prompt.find(ek)
        if char_pos < 0:
            positions.append(last_idx)
            continue
        end_char = char_pos + len(needle) - 1
        tok_idx = last_idx
        for ti, (s, e) in enumerate(offsets):
            if s <= end_char <= max(e, s):
                tok_idx = ti
                break
        positions.append(tok_idx)
    return input_ids, positions


def pretokenize_rows(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    label: str,
) -> list[dict[str, Any]]:
    """Pré-tokeniza todo o split uma única vez antes do loop de épocas."""
    t0 = time.perf_counter()
    cache: list[dict[str, Any]] = []
    for r in rows:
        input_ids, elem_pos = find_element_token_positions(
            tokenizer, r["prompt"], r.get("elements_keys", []), max_length
        )
        cache.append(
            {
                "input_ids": input_ids,
                "elem_positions": elem_pos,
                "op_id": int(r["op_id"]),
                "key_id": int(r["key_id"]),
                "target_idx": int(r.get("target_idx", 0)),
                "noul_y": [
                    float(r["is_risky"]),
                    float(r["goal_done"]),
                    float(r["needs_thinking"]),
                ],
                "lang": r.get("lang", "pt"),
            }
        )
    max_tok = max((len(c["input_ids"]) for c in cache), default=0)
    avg_tok = round(sum(len(c["input_ids"]) for c in cache) / max(1, len(cache)), 1)
    print(
        f"[TOK] {label}: {len(cache)} itens pré-tokenizados em {time.perf_counter() - t0:.1f}s "
        f"(avg_tok={avg_tok}, max_tok={max_tok})",
        flush=True,
    )
    return cache


def collate_cached(
    items: list[dict[str, Any]],
    pad_token_id: int,
    device: Any,
) -> dict[str, Any]:
    import torch

    max_len = max(len(it["input_ids"]) for it in items)
    bsz = len(items)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for bi, it in enumerate(items):
        ids = it["input_ids"]
        n = len(ids)
        input_ids[bi, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[bi, :n] = 1

    return {
        "input_ids": input_ids.to(device, non_blocking=True),
        "attention_mask": attention_mask.to(device, non_blocking=True),
        "elem_positions": [it["elem_positions"] for it in items],
        "op_id": torch.tensor([it["op_id"] for it in items], dtype=torch.long, device=device),
        "key_id": torch.tensor([it["key_id"] for it in items], dtype=torch.long, device=device),
        "target_idx": [it["target_idx"] for it in items],
        "noul_y": torch.tensor([it["noul_y"] for it in items], dtype=torch.float32, device=device),
        "langs": [it["lang"] for it in items],
    }


def collect_outputs(
    model: Any,
    items: list[dict[str, Any]],
    pad_token_id: int,
    batch_size: int,
    device: Any,
) -> dict[str, Any]:
    import torch

    model.eval()
    op_preds, op_golds = [], []
    key_preds, key_golds = [], []
    tgt_preds, tgt_golds = [], []
    noul_logits_all: list[list[float]] = [[], [], []]
    noul_labels_all: list[list[float]] = [[], [], []]
    langs_all: list[str] = []
    latencies_ms: list[float] = []

    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            batch = collate_cached(chunk, pad_token_id, device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.forward_decide(batch["input_ids"], batch["attention_mask"], batch["elem_positions"])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            per_item_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(chunk))
            latencies_ms.extend([per_item_ms] * len(chunk))

            op_preds.extend(out["op_logits"].argmax(dim=-1).cpu().tolist())
            op_golds.extend(batch["op_id"].cpu().tolist())
            key_preds.extend(out["key_logits"].argmax(dim=-1).cpu().tolist())
            key_golds.extend(batch["key_id"].cpu().tolist())
            for t_logits, t_gold in zip(out["target_logits"], batch["target_idx"]):
                tgt_preds.append(int(t_logits.argmax(dim=-1).item()))
                tgt_golds.append(int(t_gold))
            nl = out["noul_logits"].float().cpu().tolist()
            ny = batch["noul_y"].cpu().tolist()
            for r_l, r_y in zip(nl, ny):
                for j in range(3):
                    noul_logits_all[j].append(r_l[j])
                    noul_labels_all[j].append(1.0 if r_y[j] >= 0.5 else 0.0)
            langs_all.extend(batch["langs"])

    return {
        "op_preds": op_preds,
        "op_golds": op_golds,
        "key_preds": key_preds,
        "key_golds": key_golds,
        "tgt_preds": tgt_preds,
        "tgt_golds": tgt_golds,
        "noul_logits": noul_logits_all,
        "noul_labels": noul_labels_all,
        "langs": langs_all,
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
    }


def evaluate_predictions(res: dict[str, Any], temps: dict[str, float]) -> dict[str, Any]:
    n = len(res["op_golds"])
    op_acc = sum(p == g for p, g in zip(res["op_preds"], res["op_golds"])) / max(1, n)
    key_mask = [i for i, g in enumerate(res["key_golds"]) if g != KEYS.index("none")]
    key_acc = sum(res["key_preds"][i] == res["key_golds"][i] for i in key_mask) / max(1, len(key_mask))
    tgt_mask = [i for i, g in enumerate(res["tgt_golds"]) if g > 0]
    tgt_acc = sum(res["tgt_preds"][i] == res["tgt_golds"][i] for i in tgt_mask) / max(1, len(tgt_mask))

    calibration_report = {}
    for j, name in enumerate(NOUL_NAMES):
        raw_p = [sigmoid(x) for x in res["noul_logits"][j]]
        cal_p = [sigmoid(x / max(temps[name], 1e-4)) for x in res["noul_logits"][j]]
        labels = res["noul_labels"][j]
        calibration_report[name] = {
            "temperature": temps[name],
            "brier_before": brier_score(raw_p, labels),
            "brier_after": brier_score(cal_p, labels),
            "ece_before": ece_score(raw_p, labels),
            "ece_after": ece_score(cal_p, labels),
        }

    r_probs = [sigmoid(x / max(temps["is_risky"], 1e-4)) for x in res["noul_logits"][0]]
    r_labels = res["noul_labels"][0]
    tp = sum(p >= 0.5 and y >= 0.5 for p, y in zip(r_probs, r_labels))
    fn = sum(p < 0.5 and y >= 0.5 for p, y in zip(r_probs, r_labels))
    fp = sum(p >= 0.5 and y < 0.5 for p, y in zip(r_probs, r_labels))
    tn = sum(p < 0.5 and y < 0.5 for p, y in zip(r_probs, r_labels))

    by_lang: dict[str, dict[str, Any]] = {}
    buckets = defaultdict(list)
    for i, lg in enumerate(res["langs"]):
        buckets[lg].append(i)
    for lg, idxs in sorted(buckets.items()):
        by_lang[lg] = {
            "count": len(idxs),
            "op_acc": round(
                sum(res["op_preds"][i] == res["op_golds"][i] for i in idxs) / max(1, len(idxs)),
                4,
            ),
        }

    return {
        "total_eval": n,
        "avg_latency_ms_per_decision": res["avg_latency_ms"],
        "output_tokens_generated": 0,
        "op_acc": round(op_acc, 4),
        "key_acc": round(key_acc, 4),
        "target_acc": round(tgt_acc, 4),
        "risky_recall": round(tp / max(1, tp + fn), 4),
        "risky_fpr": round(fp / max(1, fp + tn), 4),
        "calibration": calibration_report,
        "by_lang": by_lang,
    }


def make_bucketed_batches(
    items: list[dict[str, Any]],
    batch_size: int,
    rng: random.Random,
) -> list[list[dict[str, Any]]]:
    """Agrupa sequências de tamanho semelhante com leve jitter para reduzir padding."""
    keyed = [(len(it["input_ids"]) + rng.randint(-32, 32), idx, it) for idx, it in enumerate(items)]
    keyed.sort(key=lambda x: (x[0], x[1]))
    sorted_items = [x[2] for x in keyed]
    batches = [sorted_items[i : i + batch_size] for i in range(0, len(sorted_items), batch_size)]
    rng.shuffle(batches)
    return batches


def main() -> None:
    args = parse_args()
    import torch
    import torch.nn.functional as F

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_rows = load_rows(args.train_file)
    val_rows = load_rows(args.val_file)
    test_rows = load_rows(args.test_file)
    print(
        f"[DATA] train={len(train_rows)} | val={len(val_rows)} | test_blind={len(test_rows)} "
        f"| bs={args.batch_size} ga={args.grad_accum} | device={device}",
        flush=True,
    )

    model, tokenizer = build_hybrid_model(
        base_model=args.base_model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        load_in_4bit=args.load_in_4bit,
        use_lora=True,
        grad_ckpt=not args.no_grad_ckpt,
    )
    model.to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    train_items = pretokenize_rows(train_rows, tokenizer, args.max_length, "train")
    val_items = pretokenize_rows(val_rows, tokenizer, args.max_length, "val")
    test_items = pretokenize_rows(test_rows, tokenizer, args.max_length, "test_blind")

    lora_params = [p for _, p in model.backbone.named_parameters() if p.requires_grad]
    head_params = (
        list(model.head_norm.parameters())
        + list(model.op_head.parameters())
        + list(model.key_head.parameters())
        + list(model.noul_head.parameters())
        + list(model.target_q.parameters())
        + list(model.target_k.parameters())
        + [model.target_none]
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )
    steps_per_epoch = max(1, (len(train_items) + args.batch_size - 1) // args.batch_size)
    total_opt_steps = max(1, (steps_per_epoch // max(1, args.grad_accum)) * args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps)

    rng = random.Random(args.seed)
    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        batches = make_bucketed_batches(train_items, args.batch_size, rng)
        running_loss = 0.0
        steps_in_ep = 0
        optimizer.zero_grad()

        for step_idx, chunk in enumerate(batches, 1):
            batch = collate_cached(chunk, pad_id, device)
            out = model.forward_decide(batch["input_ids"], batch["attention_mask"], batch["elem_positions"])

            loss_op = F.cross_entropy(out["op_logits"].float(), batch["op_id"])
            loss_key = F.cross_entropy(out["key_logits"].float(), batch["key_id"])
            loss_noul = F.binary_cross_entropy_with_logits(out["noul_logits"].float(), batch["noul_y"])
            loss_tgt_items = []
            for t_logits, t_gold in zip(out["target_logits"], batch["target_idx"]):
                gold_clamped = min(max(0, t_gold), t_logits.size(0) - 1)
                loss_tgt_items.append(
                    F.cross_entropy(
                        t_logits.float().unsqueeze(0),
                        torch.tensor([gold_clamped], device=device, dtype=torch.long),
                    )
                )
            loss_tgt = torch.stack(loss_tgt_items).mean() if loss_tgt_items else torch.tensor(0.0, device=device)

            loss = (loss_op + loss_key + 2.0 * loss_noul + loss_tgt) / args.grad_accum
            loss.backward()
            running_loss += float(loss.item()) * args.grad_accum
            steps_in_ep += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(batches):
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step_idx % 50 == 0 or step_idx == len(batches):
                print(
                    f"[EP {epoch}/{args.epochs} step {step_idx}/{len(batches)}] "
                    f"avg_loss={running_loss / steps_in_ep:.4f} "
                    f"elapsed={time.perf_counter() - t_ep:.1f}s",
                    flush=True,
                )

        val_res = collect_outputs(model, val_items, pad_id, args.batch_size, device)
        val_op_acc = sum(p == g for p, g in zip(val_res["op_preds"], val_res["op_golds"])) / max(1, len(val_res["op_golds"]))
        print(
            f"[EP {epoch}/{args.epochs} DONE] loss={running_loss / max(1, steps_in_ep):.4f} "
            f"| val_op_acc={val_op_acc:.4f} | ep_time={time.perf_counter() - t_ep:.1f}s",
            flush=True,
        )
        # Save checkpoint every epoch so progress is never lost on timeout.
        model.save_artifacts(args.output_dir, tokenizer)

    val_res = collect_outputs(model, val_items, pad_id, args.batch_size, device)
    for j, name in enumerate(NOUL_NAMES):
        logits_j = val_res["noul_logits"][j]
        labels_j = val_res["noul_labels"][j]
        cand_t = fit_temperature_scaling_pure(logits_j, labels_j)
        b_before = brier_score([sigmoid(x) for x in logits_j], labels_j)
        b_after = brier_score([sigmoid(x / max(cand_t, 1e-4)) for x in logits_j], labels_j)
        if b_after <= b_before:
            model.temperatures[name] = cand_t
        else:
            model.temperatures[name] = 1.0
            print(f"[CALIBRATION] Mantendo T=1.0 para {name} (brier {b_before:.6f} -> {b_after:.6f})", flush=True)
    print("[CALIBRATION]", json.dumps(model.temperatures), flush=True)

    test_res = collect_outputs(model, test_items, pad_id, args.batch_size, device)
    metrics = evaluate_predictions(test_res, model.temperatures)

    model.save_artifacts(args.output_dir, tokenizer)
    metrics_path = args.output_dir / "hybrid_eval_metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Artefatos salvos em {args.output_dir}", flush=True)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
