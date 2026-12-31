#!/usr/bin/env python3
"""Servidor de inferência híbrido 0-token do DriveClick (Sistema 1 + Sistema 2).

Expõe no mesmo processo (mesmo backbone em VRAM):
  - GET  /health               -> status, modelo, device, temperaturas
  - POST /v1/decide            -> saída tipada direta (0 tokens gerados)
  - POST /v1/systemone         -> 100% compatível com JevClient do DriveClick Rust
  - POST /v1/chat/completions  -> OpenAI-compatível para Sistema 2 (reusa backbone)
  - POST /inference            -> ASR opcional (Qwen3-ASR Apache 2.0) compatível com VoiceWorker

Pode rodar localmente (PC com GPU) ou hospedado em servidor com `--api-key`.
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from hybrid_decision_model import KEYS, NOUL_NAMES, OPS, sigmoid  # noqa: E402


def format_systemone_response(
    model_name: str,
    op_probs: dict[str, float],
    key_probs: dict[str, float],
    target_probs: dict[str, float],
    noul_probs: dict[str, float],
    input_tokens: int,
) -> dict[str, Any]:
    """Formata saída das cabeças 0-token exatamente no contrato `SystemOneResponse` do Rust."""
    best_op = max(op_probs.items(), key=lambda kv: kv[1])[0] if op_probs else "wait"
    best_key = max(key_probs.items(), key=lambda kv: kv[1])[0] if key_probs else "enter"

    # Remove 'none' apenas do choice press_key_choice se houver outras opções reais.
    pk_clean = {k: round(float(v), 4) for k, v in key_probs.items() if k != "none"}
    if pk_clean:
        total_pk = sum(pk_clean.values())
        if total_pk > 0:
            pk_clean = {k: round(v / total_pk, 4) for k, v in pk_clean.items()}
        best_key = max(pk_clean.items(), key=lambda kv: kv[1])[0]
    else:
        pk_clean = {"enter": 1.0}
        best_key = "enter"

    none_prob = float(target_probs.get("none", 0.0))
    target_present = round(max(0.0, min(1.0, 1.0 - none_prob)), 4)

    # Guardrail: avoid premature "done" when goal_done is low and an actionable target is visible.
    goal_done_prob = float(noul_probs.get("goal_done", 0.0))
    if best_op == "done" and goal_done_prob < 0.50 and target_present >= 0.50:
        actionable = {
            k: v for k, v in op_probs.items() if k not in ("done", "blocked", "wait")
        }
        if actionable:
            best_op = max(actionable.items(), key=lambda kv: kv[1])[0]

    el_clean = {k: round(float(v), 4) for k, v in target_probs.items() if k != "none"}
    answers: dict[str, Any] = {
        "operation": {
            "type": "choice",
            "choice": best_op,
            "confidence": round(float(op_probs.get(best_op, 0.0)), 4),
            "probabilities": {k: round(float(v), 4) for k, v in op_probs.items()},
        },
        "press_key_choice": {
            "type": "choice",
            "choice": best_key,
            "confidence": round(float(pk_clean.get(best_key, 0.0)), 4),
            "probabilities": pk_clean,
        },
        "target_present": {
            "type": "noul",
            "noul": target_present,
        },
        "goal_done": {
            "type": "noul",
            "noul": round(float(noul_probs.get("goal_done", 0.0)), 4),
        },
        "is_risky": {
            "type": "noul",
            "noul": round(float(noul_probs.get("is_risky", 0.0)), 4),
        },
        "needs_thinking": {
            "type": "noul",
            "noul": round(float(noul_probs.get("needs_thinking", 0.0)), 4),
        },
    }
    if el_clean:
        best_el = max(el_clean.items(), key=lambda kv: kv[1])[0]
        answers["target_el"] = {
            "type": "choice",
            "choice": best_el,
            "confidence": round(float(el_clean.get(best_el, 0.0)), 4),
            "probabilities": el_clean,
        }

    return {
        "model": model_name,
        "answers": answers,
        "usage": {
            "input_tokens": int(input_tokens),
            "output_tokens": 0,
        },
    }


def _build_app(args: argparse.Namespace) -> Any:
    import torch
    from fastapi import FastAPI, Header, HTTPException, Request

    from hybrid_decision_model import build_hybrid_model, format_compact_state
    from train_hybrid_heads_a100 import find_element_token_positions

    app = FastAPI(title="Hybrid Inference Server (DriveClick)", version="0.4.0")
    api_key = (args.api_key or os.environ.get("DRIVECLICK_SERVER_API_KEY", "")).strip()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    default_4b = ROOT / "runtime" / "models" / "driveclick-hybrid-4b-standalone"
    default_3b = ROOT / "runtime" / "models" / "driveclick-hybrid-3b-standalone"
    default_standalone = default_4b if default_4b.is_dir() else default_3b
    model_dir = Path(args.model_dir) if args.model_dir else (default_standalone if default_standalone.is_dir() else None)
    is_standalone = bool(
        model_dir
        and (model_dir / "config.json").is_file()
        and (model_dir / "decision_heads.pt").is_file()
    )

    if is_standalone:
        assert model_dir is not None
        model_source = str(model_dir)
        art = model_dir
        print(f"[SERVER] Modo STANDALONE offline: {model_dir} (device={device}, 4bit={bool(args.load_in_4bit)})")
        model, tokenizer = build_hybrid_model(
            base_model=model_source,
            load_in_4bit=args.load_in_4bit,
            use_lora=False,
            local_files_only=True,
        )
        model_label = model_dir.name
    else:
        from peft import PeftModel

        model_source = args.base_model
        art = Path(args.artifacts_dir)
        print(f"[SERVER] Modo adaptador: base={args.base_model} + {art} (device={device}, 4bit={bool(args.load_in_4bit)})")
        model, tokenizer = build_hybrid_model(
            base_model=args.base_model,
            load_in_4bit=args.load_in_4bit,
            use_lora=False,
        )
        adapter_dir = art / "lora_adapter"
        if adapter_dir.is_dir():
            print(f"[SERVER] Carregando LoRA adapter de {adapter_dir}")
            model.backbone = PeftModel.from_pretrained(model.backbone, str(adapter_dir))
        model_label = f"driveclick-hybrid:{args.base_model.split('/')[-1]}"

    heads_file = art / "decision_heads.pt"
    if heads_file.is_file():
        print(f"[SERVER] Carregando cabeças tipadas de {heads_file}")
        hs = torch.load(str(heads_file), map_location="cpu")
        model.head_norm.load_state_dict(hs["head_norm"])
        model.op_head.load_state_dict(hs["op_head"])
        model.key_head.load_state_dict(hs["key_head"])
        model.noul_head.load_state_dict(hs["noul_head"])
        model.target_q.load_state_dict(hs["target_q"])
        model.target_k.load_state_dict(hs["target_k"])
        with torch.no_grad():
            model.target_none.copy_(hs["target_none"])
    cal_file = art / "calibration.json"
    if cal_file.is_file():
        cal = json.loads(cal_file.read_text(encoding="utf-8"))
        model.temperatures.update(cal.get("temperatures", {}))

    if args.load_in_4bit:
        # Never call model.to(device) on bitsandbytes 4-bit modules; move only the typed heads.
        model.head_norm.to(device)
        model.op_head.to(device)
        model.key_head.to(device)
        model.noul_head.to(device)
        model.target_q.to(device)
        model.target_k.to(device)
        with torch.no_grad():
            model.target_none.data = model.target_none.data.to(device)
    else:
        model.to(device)
    model.eval()
    input_device = next(model.backbone.parameters()).device

    asr_model_name = (args.asr_model or "").strip()
    asr_backend: str | None = None
    asr_engine: Any = None
    asr_processor: Any = None
    asr_target_device: str = str(input_device)
    if asr_model_name:
        asr_device = (args.asr_device or "").strip() or str(input_device)
        asr_target_device = asr_device
        asr_dtype = torch.bfloat16 if (torch.cuda.is_available() and "cuda" in asr_device) else torch.float32
        local_asr = Path(asr_model_name).is_dir()
        print(f"[SERVER] Carregando ASR opcional: {asr_model_name} (device={asr_device}, local={local_asr})")
        if "qwen3-asr" in asr_model_name.lower() or "qwen3_asr" in asr_model_name.lower():
            try:
                from transformers import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

                asr_processor = Qwen3ASRProcessor.from_pretrained(asr_model_name, local_files_only=local_asr)
                asr_engine = Qwen3ASRForConditionalGeneration.from_pretrained(
                    asr_model_name,
                    dtype=asr_dtype,
                    device_map=asr_device,
                    local_files_only=local_asr,
                )
                asr_engine.eval()
                asr_backend = "transformers_qwen3_asr"
            except Exception as exc:
                print(f"[SERVER] transformers Qwen3ASR indisponível ({exc}); tentando qwen_asr / pipeline")
        if asr_engine is None:
            try:
                from qwen_asr import Qwen3ASRModel  # type: ignore[import-not-found]

                asr_engine = Qwen3ASRModel.from_pretrained(
                    asr_model_name,
                    dtype=asr_dtype,
                    device_map=asr_device,
                )
                asr_backend = "qwen_asr"
            except Exception as exc:
                print(f"[SERVER] qwen_asr indisponível ({exc}); usando fallback transformers.pipeline")
                from transformers import pipeline as hf_pipeline

                pipe_device = 0 if (torch.cuda.is_available() and "cuda" in asr_device) else -1
                asr_engine = hf_pipeline(
                    "automatic-speech-recognition",
                    model=asr_model_name,
                    dtype=asr_dtype,
                    device=pipe_device,
                )
                asr_backend = "transformers_pipeline"
        print(f"[SERVER] ASR pronto (backend={asr_backend})")

    def check_auth(authorization: str | None) -> None:
        if not api_key:
            return
        expected = f"Bearer {api_key}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="Unauthorized")

    def run_decide(state_obj: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        prompt_str, elem_keys = format_compact_state(state_obj)
        input_ids_list, elem_pos = find_element_token_positions(
            tokenizer, prompt_str, elem_keys, args.max_length
        )
        input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=input_device)
        attention_mask = torch.ones_like(input_ids)
        with torch.no_grad():
            out = model.forward_decide(input_ids, attention_mask, [elem_pos])
            op_p_t = torch.softmax(out["op_logits"][0].float(), dim=-1).cpu().tolist()
            key_p_t = torch.softmax(out["key_logits"][0].float(), dim=-1).cpu().tolist()
            tgt_p_t = torch.softmax(out["target_logits"][0].float(), dim=-1).cpu().tolist()
            nl_raw = out["noul_logits"][0].float().cpu().tolist()

        op_probs = {OPS[i]: op_p_t[i] for i in range(len(OPS))}
        key_probs = {KEYS[i]: key_p_t[i] for i in range(len(KEYS))}
        target_probs = {"none": tgt_p_t[0]}
        for i, ek in enumerate(elem_keys):
            if i + 1 < len(tgt_p_t):
                target_probs[ek] = tgt_p_t[i + 1]
        noul_probs = {
            name: sigmoid(nl_raw[j] / max(float(model.temperatures.get(name, 1.0)), 1e-4))
            for j, name in enumerate(NOUL_NAMES)
        }
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "op_probs": op_probs,
            "key_probs": key_probs,
            "target_probs": target_probs,
            "noul_probs": noul_probs,
            "input_tokens": int(input_ids.shape[1]),
            "latency_ms": latency_ms,
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": model_label,
            "model_dir": str(model_source),
            "standalone": is_standalone,
            "quant_4bit": bool(args.load_in_4bit),
            "device": str(input_device),
            "temperatures": model.temperatures,
            "auth_required": bool(api_key),
            "asr_model": asr_model_name or None,
            "asr_backend": asr_backend,
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": model_label, "object": "model"}],
        }

    @app.post("/v1/decide")
    async def v1_decide(request: Request, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        check_auth(authorization)
        body = await request.json()
        res = run_decide(body)
        best_op = max(res["op_probs"].items(), key=lambda kv: kv[1])[0]
        best_key = max(res["key_probs"].items(), key=lambda kv: kv[1])[0]
        best_tgt = max(res["target_probs"].items(), key=lambda kv: kv[1])[0]
        return {
            "operation": best_op,
            "key": None if best_key == "none" else best_key,
            "target_el": None if best_tgt == "none" else best_tgt,
            "is_risky": round(res["noul_probs"]["is_risky"], 4),
            "goal_done": round(res["noul_probs"]["goal_done"], 4),
            "needs_thinking": round(res["noul_probs"]["needs_thinking"], 4),
            "latency_ms": res["latency_ms"],
            "input_tokens": res["input_tokens"],
            "output_tokens": 0,
        }

    @app.post("/v1/systemone")
    async def v1_systemone(request: Request, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        check_auth(authorization)
        ctype = request.headers.get("content-type", "")
        if "multipart/form-data" in ctype:
            form = await request.form()
            req_part = form.get("request")
            raw_json = await req_part.read() if hasattr(req_part, "read") else str(req_part)
            payload = json.loads(raw_json)
        else:
            payload = await request.json()
        state_obj = payload.get("state", payload)
        res = run_decide(state_obj)
        return format_systemone_response(
            model_name=model_label,
            op_probs=res["op_probs"],
            key_probs=res["key_probs"],
            target_probs=res["target_probs"],
            noul_probs=res["noul_probs"],
            input_tokens=res["input_tokens"],
        )

    @app.post("/v1/chat/completions")
    async def v1_chat(request: Request, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        check_auth(authorization)
        body = await request.json()
        messages = body.get("messages", [])
        max_tokens = int(body.get("max_tokens", 220))
        try:
            prompt_txt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_txt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        enc = tokenizer(prompt_txt, return_tensors="pt", truncation=True, max_length=args.s2_max_length)
        input_ids = enc["input_ids"].to(input_device)
        attention_mask = enc["attention_mask"].to(input_device)
        out_ids = model.generate_system2(input_ids, attention_mask, max_new_tokens=max_tokens)
        gen = out_ids[0][input_ids.shape[1] :]
        text = tokenizer.decode(gen, skip_special_tokens=True).strip()
        return {
            "id": "chatcmpl-driveclick",
            "object": "chat.completion",
            "model": model_label,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": int(input_ids.shape[1]),
                "completion_tokens": int(gen.shape[0]),
                "total_tokens": int(input_ids.shape[1] + gen.shape[0]),
            },
        }

    @app.post("/inference")
    async def asr_inference(request: Request, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        check_auth(authorization)
        if asr_engine is None or not asr_model_name:
            raise HTTPException(
                status_code=503,
                detail="ASR desativado neste servidor. Reinicie com --asr-model Qwen/Qwen3-ASR-0.6B.",
            )
        t0 = time.perf_counter()
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Campo multipart 'file' obrigatório.")
        lang_raw = str(form.get("language") or "").strip().lower()
        lang_arg = None if (not lang_raw or lang_raw == "auto") else lang_raw
        prompt_raw = str(form.get("prompt") or "").strip()

        raw_bytes = await upload.read()
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name

            if asr_backend == "transformers_qwen3_asr" and asr_processor is not None:
                import wave
                import numpy as np

                with wave.open(tmp_path, "rb") as wf:
                    ch = wf.getnchannels()
                    sr = wf.getframerate()
                    sw = wf.getsampwidth()
                    frames = wf.readframes(wf.getnframes())
                if sw != 2:
                    raise HTTPException(status_code=400, detail="WAV deve ser PCM16 (16-bit).")
                audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    audio_np = audio_np.reshape(-1, ch).mean(axis=1)
                msgs: list[dict[str, Any]] = []
                if prompt_raw:
                    msgs.append({"role": "system", "content": prompt_raw})
                msgs.append({"role": "user", "content": [{"type": "audio"}]})
                chat_prompt = asr_processor.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
                enc_asr = asr_processor(
                    text=[chat_prompt],
                    audio=[audio_np],
                    sampling_rate=sr,
                    return_tensors="pt",
                    padding=True,
                )
                enc_asr = {
                    k: (v.to(asr_target_device) if hasattr(v, "to") else v)
                    for k, v in enc_asr.items()
                }
                with torch.no_grad():
                    gen_out = asr_engine.generate(**enc_asr, max_new_tokens=160, do_sample=False)
                gen_slice = gen_out[0][enc_asr["input_ids"].shape[1] :]
                raw_text = asr_processor.decode(gen_slice, skip_special_tokens=True).strip()
                if "<asr_text>" in raw_text:
                    raw_text = raw_text.split("<asr_text>", 1)[1].strip()
                text = raw_text
            elif asr_backend == "qwen_asr":
                kwargs: dict[str, Any] = {"audio": tmp_path, "language": lang_arg}
                if prompt_raw:
                    kwargs["context"] = prompt_raw
                try:
                    results = asr_engine.transcribe(**kwargs)
                except TypeError:
                    kwargs.pop("context", None)
                    results = asr_engine.transcribe(**kwargs)
                if isinstance(results, list) and results:
                    first = results[0]
                    text = str(getattr(first, "text", first.get("text", "") if isinstance(first, dict) else first)).strip()
                else:
                    text = str(getattr(results, "text", results)).strip()
            else:
                gen_kwargs: dict[str, Any] = {}
                if lang_arg:
                    gen_kwargs["language"] = lang_arg
                out = asr_engine(tmp_path, generate_kwargs=gen_kwargs) if gen_kwargs else asr_engine(tmp_path)
                text = str(out.get("text", "") if isinstance(out, dict) else out).strip()
        finally:
            if tmp_path:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "text": text,
            "asr_model": asr_model_name,
            "latency_ms": latency_ms,
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="", help="Pasta do modelo standalone fundido (sem HF/peft em runtime)")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--artifacts-dir", default=str(ROOT / "runtime" / "models" / "driveclick-hybrid-3b"))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=11437)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--s2-max-length", type=int, default=8192)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument(
        "--asr-model",
        default="",
        help="Modelo ASR opcional (ex.: Qwen/Qwen3-ASR-0.6B ou Qwen/Qwen3-ASR-1.7B, Apache 2.0). Vazio = desligado.",
    )
    ap.add_argument("--asr-device", default="", help="Device do ASR opcional (ex.: cuda:0 ou cpu). Vazio = mesmo do backbone.")
    args = ap.parse_args()

    import uvicorn

    app = _build_app(args)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
