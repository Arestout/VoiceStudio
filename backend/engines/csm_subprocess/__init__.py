"""csm-subprocess: Adapter-capable Sesame CSM-1B sidecar (v8 H11).

Runs ``sesame/csm-1b`` (24 kHz mono) in its own isolated venv, supporting:
- Optional speaker **LoRA/rsLoRA adapter** checkpoint on top of base weights.
- Reference ``(text, audio)`` utterance-pair cloning during inference.
- Rolling multi-turn ``context_history`` pairs from ``RollingAudioContext``
  so long-form narration keeps consistent timbre and pacing across chunks.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

from services.subprocess_backend import SubprocessBackend

VENV_ENV_VAR = "OMNIVOICE_CSM_DIR"
MANAGED_MODEL_SUBDIR = "pretrained_models/csm-1b"


def own_venv_python() -> "Path | None":
    """Return the isolated Python interpreter for CSM-1B, if installed."""
    from services.sidecar_install import engine_venv_python

    return engine_venv_python(VENV_ENV_VAR)


class CSMSubprocessBackend(SubprocessBackend):
    """Sesame CSM-1B with optional LoRA adapter + rolling audio-context cloning."""

    id = "csm"
    display_name = "CSM-1B (24 kHz, LoRA adapter + multi-turn context cloning)"
    supports_cloning = True
    supports_adapter = True
    supports_context_history = True
    supports_voice_design = False
    supports_voice_conversion = False
    honours_speed = False
    gpu_compat = ("cuda", "rocm", "cpu")
    max_ref_seconds = 30.0
    ref_strategy = "head"
    _DEFAULT_SAMPLE_RATE = 24_000
    supports_generation_seed = True

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        if own_venv_python() is None:
            return False, (
                "CSM-1B venv not installed. Set OMNIVOICE_CSM_DIR or install "
                "backend/engines/csm_subprocess/requirements.txt in a dedicated venv."
            )
        return True, "ready"

    @classmethod
    def venv_python(cls) -> Path:
        py = own_venv_python()
        if py is None:
            raise RuntimeError(
                "CSM-1B's environment is missing. Set OMNIVOICE_CSM_DIR to a valid install."
            )
        return py

    @classmethod
    def sidecar_script(cls) -> Path:
        return Path(__file__).resolve().parent / "main.py"

    @classmethod
    def sidecar_python_hint(cls) -> "Path | None":
        return own_venv_python()

    @property
    def recv_timeout_s(self) -> float:
        try:
            v = float(os.environ.get("OMNIVOICE_CSM_RECV_TIMEOUT_S", "600"))
        except (TypeError, ValueError):
            return 600.0
        if not math.isfinite(v):
            return 600.0
        return max(30.0, v)

    @property
    def sample_rate(self) -> int:
        return self._DEFAULT_SAMPLE_RATE
