# CSM-1B (Adapter-Capable + Multi-Turn Context Cloning)

`backend/engines/csm_subprocess/` adds a CUDA/ROCm/CPU sidecar skeleton for
`sesame/csm-1b` (24 kHz mono) paired with the guarded rsLoRA trainer in
`backend/services/lora_trainer.py` and rolling context buffer
`RollingAudioContext` in `backend/services/chunked_tts.py`.

## Design

- **Adapter + Cloning together (v8 H11):** Inference accepts both an optional
  PEFT LoRA adapter (`adapter_path`) and reference `(text, audio)` utterance
  pairs plus up to 2 rolling prior turns (`context_history`, capped at 30 s).
- **Guarded 16-bit rsLoRA training (v8 B10):**
  - Consumes `dataset.jsonl` + 24 kHz mono `clips/*.wav` from
    `pipeline/src/narration-dataset.ts`.
  - Targets attention & MLP projections only (`q/k/v/o_proj`,
    `gate/up/down_proj`), keeping `lm_head` and `embed_tokens` frozen.
  - Defaults: `r=32`, `lora_alpha=16`, `use_rslora=True`, `fp16=True`,
    `gradient_checkpointing=True`, `batch_size=1` (tuned for 8 GB GPUs such as
    GTX 1070 Ti / Pascal `sm_61` without BF16 Tensor Cores).
  - Mandatory deterministic train/eval split (`eval_split_ratio=0.15`) and
    `EarlyStopGuard` stopping on `grad_norm > 1.0` or `eval_loss` plateau.

## Setup

1. Create an isolated Python venv and install
   `backend/engines/csm_subprocess/requirements.txt`.
2. Download `sesame/csm-1b` weights into `pretrained_models/csm-1b` inside the
   engine directory and set `OMNIVOICE_CSM_DIR`.
3. Curate a clean >=50-clip dataset via `pipeline`:
   ```powershell
   pnpm pipeline narration-dataset input.json out/dataset --detect-silence --slice
   ```
4. Unload other CUDA TTS engines (e.g. `cosyvoice`) before running 16-bit LoRA
   training on 8 GB VRAM.
