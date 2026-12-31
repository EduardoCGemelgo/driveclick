# DriveClick

Agente desktop open source (**MIT**) para Windows com runtime **100% nativo** (Rust + `llama.cpp` + `whisper.cpp`, zero Python em execução) e arquitetura híbrida **Sistema 1 (decisão calibrada com 0 tokens de saída)** + **Sistema 2 (raciocínio e texto livre no mesmo modelo)**.

> **Nomes oficiais:** **`DriveClick`** = software open source (MIT) | **`Hybrid`** = modelo híbrido 0-token (pesos Apache 2.0 sobre `Qwen/Qwen3-4B`, em preparação para download público).

## Destaques

- **Sistema 1 rápido e tipado (`0` tokens de saída):** compatível com [server/serve_hybrid.py](server/serve_hybrid.py) (`/v1/systemone`, modelo **`Hybrid`**) **ou** TypeSafe Jev (`jev-1.16.0`).
- **Sistema 2 no mesmo backbone:** gera texto livre, decompõe tarefas e recupera bloqueios (`/v1/chat/completions`, `enable_thinking=False` para JSON rápido) — ou usa `llama-server.exe` local em `127.0.0.1:11435`.
- **Voz contínua nativa sub-segundo (zero Python, mesma `sherpa-onnx-c-api.dll`):** roteamento automático por idioma na CPU (`0 GB` VRAM):
  - **25 idiomas europeus (`auto, pt, en, es, fr, de, it...`):** `Parakeet-TDT-0.6B-v3 INT8` (`~176 ms`, hotwords nativos + biblioteca `Start Menu *.lnk` + corretor fonético PT-BR/EN).
  - **Ásia (`zh, ja, ko, yue`):** `SenseVoice-Small INT8` (`~77–98 ms`, **`19–24×`** mais rápido que `whisper-small`).
  - **Árabe + 1.600 idiomas (`ar, hi, tr, vi, th, id...`):** `Omnilingual-300M CTC INT8` (`~271 ms`, **`6.5×`** mais rápido que `whisper-small`).
  - **Fallback automático:** `whisper.cpp` (`whisper-server.exe`, `ggml-small-q5_1.bin`) se o pack ONNX do idioma não estiver presente ou `DRIVECLICK_ASR_ENGINE=whisper`.
- **Harness v2 (tempo real + memória):** `DXGI Desktop Duplication` (`dirty_rects`), `SkeletonTracker` (diff incremental da árvore UIA) e **Memória Procedural** (`logs/skills_memory.jsonl`, reexecuta rotinas aprendidas em ms a custo `$0`; `driveclick-cli memory list|clear`).
- **Cápsula flutuante minimalista:** `DriveClick.exe` (`520 × 50 px` compacta, expande sob demanda para erro/etapas/gaveta `⋯`).
- **Contexto intermediário:** `2.048` tokens no Sistema 1 / `8.192` tokens no Sistema 2.
- **Treino e exportação standalone (offline):** scripts em `training/` (`build_dataset.py` multilíngue com ruído realista do Windows 11, `hybrid_decision_model.py`, `train_hybrid_heads_a100.py`, `export_standalone.py` e notebooks Colab).

## Modo Local vs Servidor API

| Modo | `DRIVECLICK_LLM_URL` | `DRIVECLICK_SYSTEM1_URL` | Indicador na barra |
|---|---|---|---|
| **Local (Hybrid standalone)** | `http://127.0.0.1:11437/v1/chat/completions` | `http://127.0.0.1:11437/v1/systemone` | `Local` |
| **Local (Jev + llama.cpp)** | `http://127.0.0.1:11435/v1/chat/completions` | `https://api.typesafe.ai/v1/systemone` | `Local` |
| **Servidor API** | `https://seu-servidor/v1/chat/completions` | `https://seu-servidor/v1/systemone` | `API` |

## Configuração

Copie `.env.example` para `.env`:

```ini
TYPESAFE_API_KEY=
DRIVECLICK_SYSTEM1_URL=http://127.0.0.1:11437/v1/systemone
DRIVECLICK_SYSTEM1_API_KEY=
DRIVECLICK_MODEL=jev-1.16.0
DRIVECLICK_WHISPER_URL=http://127.0.0.1:11436/inference
DRIVECLICK_WHISPER_MODEL=ggml-small-q5_1.bin
DRIVECLICK_WHISPER_LANG=auto
# auto (Parakeet / SenseVoice / Omnilingual + fallback Whisper) | parakeet | sensevoice | omnilingual | whisper
DRIVECLICK_ASR_ENGINE=auto
DRIVECLICK_HOTWORDS_SCORE=5.0
DRIVECLICK_LLM_URL=http://127.0.0.1:11437/v1/chat/completions
DRIVECLICK_LLM_MODEL=qwen2.5:3b
DRIVECLICK_LLM_API_KEY=
```

## Compilar e usar

```powershell
cargo build --release
.\target\release\driveclick-cli.exe doctor
.\target\release\driveclick-cli.exe inspect
.\target\release\driveclick-cli.exe run "abra o Brave e abra uma nova aba" --dry-run
.\target\release\driveclick-cli.exe voice --dry-run
.\target\release\DriveClick.exe
```

Para subir o servidor **`Hybrid`** standalone offline (4-bit CUDA em GPUs de 4 GB+ ou `-Cpu`):

```powershell
.\server\start-hybrid.ps1
```

## Segurança

- Mover o mouse físico (`>12 px`) ou teclar pausa imediatamente.
- `Esc` duas vezes (`<900 ms`) encerra tudo.
- Ações de risco (`is_risky >= 0.50`) exigem confirmação local (verificado antes de fallback visual/bloqueio).
- A barra e o overlay usam `WDA_EXCLUDEFROMCAPTURE` e se escondem rapidamente (`~60 ms`) quando um clique cai em cima da barra.

## Roadmap

- **Pesos públicos `Hybrid-4B` (Apache 2.0):** lançamento sobre `Qwen/Qwen3-4B` com dataset multilíngue realista (`PT/EN/ES/ZH`).
- **Visão nativa sob demanda:** acionada apenas quando `target_present < 0.30` ou `blocked` (Canvas/CAD/jogos/PDF/RDP), enviando somente o recorte `dirty_rect` do DXGI para um VLM Apache 2.0.
- **Contribuição opt-in da comunidade:** compartilhamento anônimo filtrado localmente (sem senhas, PII ou prints brutos) para melhorar o `Hybrid`; planos pagos com Zero Data Retention.

## Licença

- Software **`DriveClick`:** [MIT](LICENSE).
- Modelo **`Hybrid`** (release pública em breve): **Apache 2.0** (com `NOTICE.txt` de atribuição ao `Qwen/Qwen3-4B`).
