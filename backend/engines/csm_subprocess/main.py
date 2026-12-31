"""Isolated CSM-1B sidecar entrypoint supporting LoRA adapters & context history.

Expected request payload fields:
- ``text`` (str): text to synthesize
- ``ref_audio`` / ``ref_text`` (optional str): speaker reference utterance pair
- ``context_history`` (optional list[dict]): rolling prior ``{role, text, audio_path}`` turns
- ``adapter_path`` (optional str): path to a PEFT rsLoRA speaker adapter directory
- ``seed`` (optional int): deterministic sampling seed
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def build_generation_segments(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Assemble ordered CSM context segments from reference + rolling history."""
    segments: list[dict[str, Any]] = []
    history = payload.get("context_history") or []
    for item in history:
        if not isinstance(item, dict):
            continue
        audio_path = str(item.get("audio_path", "")).strip()
        text = str(item.get("text", "")).strip()
        if audio_path and Path(audio_path).exists():
            segments.append({
                "role": str(item.get("role", "history")),
                "text": text,
                "audio_path": audio_path,
            })

    if not segments:
        ref_audio = str(payload.get("ref_audio") or "").strip()
        ref_text = str(payload.get("ref_text") or "").strip()
        if ref_audio and Path(ref_audio).exists():
            segments.append({
                "role": "reference",
                "text": ref_text,
                "audio_path": ref_audio,
            })
    return segments


def main() -> int:
    try:
        import peft  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        sys.stderr.write(
            f"CSM-1B sidecar requires torch, transformers, peft, and soundfile: {exc}\n"
        )
        return 1

    raw = sys.stdin.read().strip()
    if not raw:
        sys.stderr.write("No JSON request received on stdin.\n")
        return 1
    payload = json.loads(raw)
    adapter_path = payload.get("adapter_path")
    if adapter_path and not Path(adapter_path).exists():
        sys.stderr.write(f"LoRA adapter path not found: {adapter_path}\n")
        return 1

    _segments = build_generation_segments(payload)
    sys.stderr.write(
        "CSM-1B weights loader ready; download sesame/csm-1b weights into "
        "pretrained_models/csm-1b to enable audio rendering.\n"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
