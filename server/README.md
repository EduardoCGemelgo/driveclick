# DriveClick Hybrid Server (0-Token Sistema 1 + Sistema 2)

Servidor FastAPI que carrega **um único modelo standalone offline** (`runtime/models/driveclick-hybrid-3b-standalone/`, já fundido com o LoRA e as 4 cabeças tipadas — zero HuggingFace e zero `peft` em runtime) e serve:
- `GET  /health` — status, modo standalone, 4-bit, device e temperaturas
- `POST /v1/decide` — decisão tipada direta (`output_tokens: 0`)
- `POST /v1/systemone` — **compatível 100% com o `JevClient` do DriveClick Rust** (`output_tokens: 0`)
- `POST /v1/chat/completions` — OpenAI-compatível para Sistema 2 (reusa o mesmo backbone em VRAM)
- `POST /inference` — ASR opcional (`--asr-model`, ex.: `Qwen/Qwen3-ASR-0.6B` Apache 2.0), compatível com o `VoiceWorker` do DriveClick Rust

## Subir standalone local (RTX 3050 4 GB em 4-bit, 100% offline)

```powershell
.\server\start-hybrid.ps1
```

Ou em CPU:

```powershell
.\server\start-hybrid.ps1 -Cpu
```

## Subir manualmente (standalone ou adaptador)

```bash
python server/serve_hybrid.py \
  --model-dir runtime/models/driveclick-hybrid-4b-standalone \
  --host 127.0.0.1 --port 11437 \
  --load-in-4bit \
  --api-key "sua-chave-opcional"
```

## ASR opcional (Qwen3-ASR, Apache 2.0) para PCs 8 GB+ / servidor

Desligado por padrão para preservar VRAM em laptops de 4 GB. Para ativar (`POST /inference` aceita multipart `file`, `language` e `prompt` de hotwords):

```bash
python server/serve_hybrid.py \
  --model-dir runtime/models/driveclick-hybrid-4b-standalone \
  --asr-model Qwen/Qwen3-ASR-0.6B \
  --host 127.0.0.1 --port 11437 \
  --load-in-4bit
```

## Apontar o `DriveClick.exe` para o modelo próprio (zero TypeSafe e zero `llama-server`)

No `.env`:

```ini
DRIVECLICK_SYSTEM1_URL=http://127.0.0.1:11437/v1/systemone
DRIVECLICK_SYSTEM1_API_KEY=
DRIVECLICK_LLM_URL=http://127.0.0.1:11437/v1/chat/completions
DRIVECLICK_LLM_API_KEY=
# Opcional: apontar voz para o endpoint ASR (Qwen3-ASR ou Whisper remoto)
DRIVECLICK_WHISPER_URL=http://127.0.0.1:11437/inference
DRIVECLICK_WHISPER_API_KEY=
# Opcional: hotwords extras separados por vírgula (somados aos apps abertos na janela)
DRIVECLICK_VOICE_HOTWORDS=MeuApp,ClienteX
```

Para uso em servidor comercial (PCs leves), troque `127.0.0.1` pela URL HTTPS do seu servidor e defina `DRIVECLICK_SYSTEM1_API_KEY` / `DRIVECLICK_LLM_API_KEY` iguais ao `--api-key`.
