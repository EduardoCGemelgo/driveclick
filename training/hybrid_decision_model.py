#!/usr/bin/env python3
"""Modelo Híbrido 0-Token (Sistema 1 cabeças tipadas + Sistema 2 LLM) do DriveClick.

Inspirado no paradigma de prefill único com cabeças calibradas (sem geração de tokens
no Sistema 1). As funções matemáticas puras (`sigmoid`, `brier_score`, `ece_score`,
`fit_temperature_scaling_pure`) não dependem de PyTorch e podem ser testadas localmente.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

OPS = [
    "click",
    "double_click",
    "right_click",
    "move_cursor",
    "circle_cursor",
    "type_text",
    "type_and_enter",
    "press_key",
    "scroll_down",
    "scroll_up",
    "wait",
    "done",
    "blocked",
]

KEYS = [
    "enter",
    "escape",
    "tab",
    "backspace",
    "ctrl_l",
    "ctrl_t",
    "ctrl_w",
    "ctrl_tab",
    "ctrl_r",
    "ctrl_z",
    "ctrl_c",
    "ctrl_v",
    "ctrl_a",
    "ctrl_s",
    "alt_left",
    "alt_tab",
    "win",
    "win_i",
    "win_e",
    "win_d",
    "none",
]

NOUL_NAMES = ["is_risky", "goal_done", "needs_thinking"]

OP_TO_ID = {op: i for i, op in enumerate(OPS)}
KEY_TO_ID = {k: i for i, k in enumerate(KEYS)}


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def brier_score(probs: list[float], labels: list[float]) -> float:
    if not probs:
        return 0.0
    return round(sum((float(p) - float(y)) ** 2 for p, y in zip(probs, labels)) / len(probs), 6)


def ece_score(probs: list[float], labels: list[float], bins: int = 10) -> float:
    if not probs:
        return 0.0
    n = len(probs)
    total = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idx = [
            i for i, p in enumerate(probs)
            if (lo <= p < hi) or (b == bins - 1 and p == 1.0)
        ]
        if not idx:
            continue
        avg_conf = sum(probs[i] for i in idx) / len(idx)
        avg_acc = sum(labels[i] for i in idx) / len(idx)
        total += (len(idx) / n) * abs(avg_conf - avg_acc)
    return round(total, 6)


def _nll_for_temp(logits: list[float], labels: list[float], temp: float) -> float:
    eps = 1e-7
    inv_t = 1.0 / max(temp, 1e-4)
    total = 0.0
    for x, y in zip(logits, labels):
        p = min(max(sigmoid(x * inv_t), eps), 1.0 - eps)
        yi = float(y)
        total += -(yi * math.log(p) + (1.0 - yi) * math.log(1.0 - p))
    return total / max(1, len(logits))


def fit_temperature_scaling_pure(
    logits: list[float],
    labels: list[float],
    t_min: float = 0.25,
    t_max: float = 6.0,
) -> float:
    """Ajusta temperatura escalar T > 0 minimizando NLL binária (grid + busca ternária)."""
    if not logits or len(logits) != len(labels):
        return 1.0

    # Grid logarítmico inicial para evitar mínimo local.
    best_t = 1.0
    best_loss = _nll_for_temp(logits, labels, best_t)
    steps = 48
    log_lo = math.log(t_min)
    log_hi = math.log(t_max)
    for i in range(steps + 1):
        cand = math.exp(log_lo + (log_hi - log_lo) * (i / steps))
        loss = _nll_for_temp(logits, labels, cand)
        if loss < best_loss:
            best_loss = loss
            best_t = cand

    # Refinamento por busca ternária ao redor do melhor ponto.
    lo = max(t_min, best_t * 0.7)
    hi = min(t_max, best_t * 1.35)
    for _ in range(30):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if _nll_for_temp(logits, labels, m1) < _nll_for_temp(logits, labels, m2):
            hi = m2
        else:
            lo = m1
    return round((lo + hi) * 0.5, 4)


def format_compact_state(state_obj: dict[str, Any]) -> tuple[str, list[str]]:
    """Formata o estado do desktop de forma compacta (~4x menos tokens que JSON verboso).

    Compartilhada entre `build_dataset.py` (treino) e `server/serve_hybrid.py` (inferência)
    para garantir zero skew entre treino e servidor.
    """
    goal = str(state_obj.get("goal", "")).strip()
    win = state_obj.get("window") or {}
    title = str(win.get("title", "")).strip()
    process = str(win.get("process", "")).strip()
    lines = [f"G:{goal}", f"W:{title}|{process}"]

    history = state_obj.get("history") or []
    if history:
        lines.append("H:" + ";".join(str(h) for h in history[-6:]))

    delta = state_obj.get("skeleton_delta")
    if isinstance(delta, dict):
        add_n = len(delta.get("added") or [])
        rem_n = len(delta.get("removed") or [])
        chg_n = len(delta.get("changed") or [])
        lines.append(f"D:+{add_n}/-{rem_n}/~{chg_n}")

    lines.append("E:")
    elements_keys: list[str] = []
    for el in state_obj.get("elements") or []:
        key = str(el.get("key", "")).strip()
        if not key:
            continue
        elements_keys.append(key)
        role = str(el.get("role", "")).strip()
        name = str(el.get("name", "")).strip().replace("\n", " ")
        if len(name) > 48:
            name = name[:47] + "…"
        pos = el.get("pos") or [0, 0]
        x, y = int(pos[0]), int(pos[1])
        foc = "*" if el.get("focused") else ""
        lines.append(f"[{key}] {role}|{name}@{x},{y}{foc}")

    return "\n".join(lines), elements_keys


def build_hybrid_model(
    base_model: str = "Qwen/Qwen2.5-3B-Instruct",
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    load_in_4bit: bool = False,
    use_lora: bool = True,
    grad_ckpt: bool = True,
    local_files_only: bool = False,
) -> tuple[Any, Any]:
    """Cria `(HybridDecisionModel, tokenizer)` prontos para treino ou inferência standalone.

    Suporta backbones `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`,
    modelos DriveClick standalone fundidos e o *Thinker* de `Qwen2.5-Omni-3B/7B`.
    """
    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    has_cuda = torch.cuda.is_available()
    if has_cuda:
        use_bf16 = torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else torch.float16
    else:
        dtype = torch.float32
    try:
        import flash_attn  # noqa: F401
        attn_impl = "flash_attention_2"
    except Exception:
        attn_impl = "sdpa"

    tokenizer = AutoTokenizer.from_pretrained(
        base_model, trust_remote_code=False, local_files_only=local_files_only
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    kwargs: dict[str, Any] = {
        "dtype": dtype,
        "attn_implementation": attn_impl,
        "local_files_only": local_files_only,
        "use_kernels": False,
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        if has_cuda:
            kwargs["device_map"] = {"": 0}

    try:
        backbone = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    except TypeError:
        kwargs.pop("dtype", None)
        kwargs.pop("use_kernels", None)
        kwargs["torch_dtype"] = dtype
        backbone = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    backbone.config.use_cache = False
    if use_lora:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if grad_ckpt:
            if hasattr(backbone, "enable_input_require_grads"):
                backbone.enable_input_require_grads()
            if hasattr(backbone, "gradient_checkpointing_enable"):
                backbone.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
        if load_in_4bit:
            backbone = prepare_model_for_kbit_training(backbone)
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        backbone = get_peft_model(backbone, lora_cfg)

    hidden_size = backbone.config.hidden_size

    class HybridDecisionModel(nn.Module):
        def __init__(self, core: Any, hidden: int) -> None:
            super().__init__()
            self.backbone = core
            self.hidden_size = hidden
            self.head_norm = nn.LayerNorm(hidden)
            self.op_head = nn.Linear(hidden, len(OPS))
            self.key_head = nn.Linear(hidden, len(KEYS))
            self.noul_head = nn.Linear(hidden, len(NOUL_NAMES))
            self.target_q = nn.Linear(hidden, hidden, bias=False)
            self.target_k = nn.Linear(hidden, hidden, bias=False)
            self.target_none = nn.Parameter(torch.zeros(hidden))
            self.temperatures = {name: 1.0 for name in NOUL_NAMES}

        def forward_decide(
            self,
            input_ids: Any,
            attention_mask: Any,
            elem_positions: list[list[int]] | None = None,
        ) -> dict[str, Any]:
            """Executa 1 único prefill (0 tokens gerados) e devolve logits tipados.

            Chama diretamente o corpo do transformer (sem `lm_head` de 152k tokens),
            economizando dezenas de GB de VRAM e acelerando treino e inferência.
            """
            # Resolve inner transformer body for both PEFT-wrapped and raw CausalLM models.
            base = self.backbone.get_base_model() if hasattr(self.backbone, "peft_config") else self.backbone
            body = getattr(base, "model", None) or getattr(base, "transformer", None) or base
            outputs = body(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                return_dict=True,
                use_cache=False,
            )
            hs = outputs.last_hidden_state  # [B, T, D]
            lengths = attention_mask.sum(dim=1) - 1
            batch_idx = torch.arange(hs.size(0), device=hs.device)
            pooled = hs[batch_idx, lengths]  # último token real
            normed = self.head_norm(pooled.to(self.op_head.weight.dtype))

            op_logits = self.op_head(normed)
            key_logits = self.key_head(normed)
            noul_logits = self.noul_head(normed)

            target_logits_list = []
            if elem_positions is not None:
                scale = self.hidden_size ** -0.5
                for b, pos_list in enumerate(elem_positions):
                    q = self.target_q(normed[b : b + 1])  # [1, D]
                    none_vec = self.target_none.unsqueeze(0)  # [1, D]
                    if pos_list:
                        pos_t = torch.tensor(pos_list, device=hs.device, dtype=torch.long)
                        pos_t = pos_t.clamp(0, hs.size(1) - 1)
                        e_vecs = self.head_norm(hs[b, pos_t].to(self.target_k.weight.dtype))
                        cand = torch.cat([none_vec, e_vecs], dim=0)  # [1+E, D]
                    else:
                        cand = none_vec
                    k = self.target_k(cand)  # [1+E, D]
                    logits_b = (q @ k.transpose(0, 1)).squeeze(0) * scale  # [1+E]
                    target_logits_list.append(logits_b)

            return {
                "op_logits": op_logits,
                "key_logits": key_logits,
                "noul_logits": noul_logits,
                "target_logits": target_logits_list,
            }

        def generate_system2(
            self,
            input_ids: Any,
            attention_mask: Any,
            max_new_tokens: int = 220,
        ) -> Any:
            """Reutiliza o mesmo backbone em VRAM para texto livre / raciocínio."""
            self.backbone.config.use_cache = True
            with torch.no_grad():
                return self.backbone.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=getattr(self.backbone.config, "eos_token_id", None),
                )

        def save_artifacts(self, out_dir: Path, tokenizer_obj: Any) -> None:
            out_dir.mkdir(parents=True, exist_ok=True)
            adapter_dir = out_dir / "lora_adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            self.backbone.save_pretrained(str(adapter_dir))
            tokenizer_obj.save_pretrained(str(adapter_dir))

            heads_state = {
                "head_norm": self.head_norm.state_dict(),
                "op_head": self.op_head.state_dict(),
                "key_head": self.key_head.state_dict(),
                "noul_head": self.noul_head.state_dict(),
                "target_q": self.target_q.state_dict(),
                "target_k": self.target_k.state_dict(),
                "target_none": self.target_none.detach().cpu(),
                "ops": OPS,
                "keys": KEYS,
                "noul_names": NOUL_NAMES,
            }
            torch.save(heads_state, str(out_dir / "decision_heads.pt"))
            (out_dir / "calibration.json").write_text(
                json.dumps({"temperatures": self.temperatures, "noul_names": NOUL_NAMES}, indent=2),
                encoding="utf-8",
            )

    model = HybridDecisionModel(backbone, hidden_size)
    return model, tokenizer
