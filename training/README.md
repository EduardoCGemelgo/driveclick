# Treino LoRA e Cabeças Tipadas 0-Token do DriveClick (Colab A100 80GB)

Dois fluxos prontos em `training\`, ambos multilíngues (`PT / EN / ES / ZH`) e com suporte a `skeleton_delta`:

1. **Modelo Híbrido 0-Token (recomendado — arquitetura definitiva):**
   - [hybrid_decision_model.py](hybrid_decision_model.py): Sistema 1 com 4 cabeças tipadas (`op_head`, `key_head`, `noul_head` calibrada por temperature scaling e `target_head` pointer) lidas em **1 único prefill (0 tokens gerados)** + `generate_system2()` no mesmo backbone.
   - [train_hybrid_heads_a100.py](train_hybrid_heads_a100.py) + [DriveClick_Hybrid_Heads_A100_80GB.ipynb](DriveClick_Hybrid_Heads_A100_80GB.ipynb).
2. **LoRA Generativo GGUF (compatível direto com `llama-server.exe`):**
   - [train_lora_a100.py](train_lora_a100.py) + [DriveClick_LoRA_A100_80GB.ipynb](DriveClick_LoRA_A100_80GB.ipynb).

## 1. Gerar o dataset multilíngue localmente

```powershell
cd driveclick
python training\build_dataset.py --langs pt,en,es,zh
```

Arquivos gerados em `training\data\` (ignorados pelo git):
- `train.jsonl`, `val.jsonl`, `test_blind.jsonl` — ChatML (`decide`, `free_text`, `decompose`, `recover`)
- `heads_train.jsonl`, `heads_val.jsonl`, `heads_test_blind.jsonl` — cabeças tipadas 0-token (`op_id`, `key_id`, `target_idx`, `is_risky`, `goal_done`, `needs_thinking`, `lang`)
- `stats.json` — contagens por idioma/split e prova de 0 vazamento

Para incluir episódios locais gravados na v0.3+ (com `elements` completos e sem feedback `-1`):

```powershell
python training\build_dataset.py --langs pt,en,es,zh --include-episodes
```

## 2. Treinar no Google Colab (A100 80GB)

- **0-Token híbrido:** abra [DriveClick_Hybrid_Heads_A100_80GB.ipynb](DriveClick_Hybrid_Heads_A100_80GB.ipynb), selecione `A100 GPU (80GB)`, suba `hybrid_decision_model.py`, `train_hybrid_heads_a100.py` e `heads_*.jsonl`, e execute. Salva `lora_adapter/`, `decision_heads.pt`, `calibration.json` e `hybrid_eval_metrics.json`.
- **GGUF `Q4_K_M`:** abra [DriveClick_LoRA_A100_80GB.ipynb](DriveClick_LoRA_A100_80GB.ipynb), suba `train_lora_a100.py`, `train.jsonl`, `val.jsonl` e `test_blind.jsonl`, e baixe o `.gguf` final para `runtime\models\`.

> **Nota de licença:** por padrão `build_dataset.py` **não** usa saídas da API da TypeSafe, mantendo dataset e pesos limpos para publicação open source (MIT).
