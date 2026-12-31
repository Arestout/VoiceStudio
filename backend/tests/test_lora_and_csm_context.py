"""Tests for RollingAudioContext (H11), guarded rsLoRA trainer (B10), and CSM sidecar."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.chunked_tts import RollingAudioContext
from services.lora_trainer import (
    EarlyStopGuard,
    EpochMetrics,
    FROZEN_MODULES,
    LoRATrainingConfig,
    build_peft_lora_config_dict,
    load_dataset_jsonl,
    run_lora_training,
    split_train_eval,
)


def test_rolling_audio_context_keeps_reference_and_caps_turns_and_duration() -> None:
    ctx = RollingAudioContext(
        ref_text="Reference speaker line.",
        ref_audio="ref.wav",
        ref_duration_s=10.0,
        max_turns=2,
        max_context_seconds=30.0,
    )
    ctx.push_turn("Turn 1.", "t1.wav", duration_s=12.0)
    ctx.push_turn("Turn 2.", "t2.wav", duration_s=11.0)
    ctx.push_turn("Turn 3.", "t3.wav", duration_s=8.0)

    hist = ctx.build_history()
    assert hist[0]["role"] == "reference"
    assert hist[0]["audio_path"] == "ref.wav"
    # Turn 1 dropped by max_turns=2; Turn 2 + Turn 3 fit within 10+11+8=29 <= 30s
    assert [h["audio_path"] for h in hist] == ["ref.wav", "t2.wav", "t3.wav"]

    # Adding a huge turn still keeps newest turn bounded by max_context_seconds
    ctx.push_turn("Turn 4 long.", "t4.wav", duration_s=22.0)
    hist2 = ctx.build_history()
    assert [h["audio_path"] for h in hist2] == ["ref.wav"]


def test_lora_config_freezes_lm_head_and_embed_tokens() -> None:
    cfg = LoRATrainingConfig(dataset_jsonl="d.jsonl", output_dir="out")
    peft_cfg = build_peft_lora_config_dict(cfg)
    assert peft_cfg["r"] == 32
    assert peft_cfg["lora_alpha"] == 16
    assert peft_cfg["use_rslora"] is True
    assert peft_cfg["modules_to_save"] == []
    assert not (set(peft_cfg["target_modules"]) & set(FROZEN_MODULES))

    bad = LoRATrainingConfig(
        dataset_jsonl="d.jsonl",
        output_dir="out",
        target_modules=("q_proj", "lm_head"),
    )
    with pytest.raises(ValueError, match="Frozen modules"):
        build_peft_lora_config_dict(bad)


def test_load_split_and_early_stop_guard(tmp_path: Path) -> None:
    jsonl = tmp_path / "dataset.jsonl"
    rows_raw = [
        {
            "id": f"anton-{i:04d}",
            "audio": f"clips/anton-{i:04d}.wav",
            "text": f"Sentence number {i}.",
            "durationSeconds": 12.0,
            "speaker": "anton",
        }
        for i in range(10)
    ]
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    for i in range(10):
        (clips_dir / f"anton-{i:04d}.wav").write_bytes(b"RIFFdummy")
    jsonl.write_text("\n".join(json.dumps(r) for r in rows_raw) + "\n", encoding="utf-8")

    rows = load_dataset_jsonl(jsonl)
    assert len(rows) == 10
    assert Path(rows[0].audio) == tmp_path / "clips" / "anton-0000.wav"

    train_a, eval_a = split_train_eval(rows, eval_ratio=0.2, seed=42)
    train_b, eval_b = split_train_eval(rows, eval_ratio=0.2, seed=42)
    assert [r.id for r in eval_a] == [r.id for r in eval_b]
    assert len(eval_a) == 2
    assert len(train_a) == 8

    # Grad norm spike stops immediately
    guard = EarlyStopGuard(grad_norm_limit=1.0, patience=2)
    assert guard.check(EpochMetrics(1, 5.0, 4.8, 0.7)) == (False, None)
    stop, reason = guard.check(EpochMetrics(2, 4.0, 4.5, 1.45))
    assert stop is True
    assert reason and "grad_norm" in reason

    # Non-finite grad_norm (NaN / Inf) must also stop immediately (FP16 Pascal guard)
    nan_stop, nan_reason = EarlyStopGuard(grad_norm_limit=1.0, patience=2).check(
        EpochMetrics(1, 5.0, 4.8, float("nan"))
    )
    assert nan_stop is True
    assert nan_reason and "non-finite" in nan_reason

    # Plateau stops after patience=2 epochs
    out_dir = tmp_path / "lora-out"
    seq = [
        EpochMetrics(1, 5.0, 4.2, 0.6),
        EpochMetrics(2, 4.2, 4.3, 0.5),
        EpochMetrics(3, 3.8, 4.4, 0.5),
        EpochMetrics(4, 3.1, 4.1, 0.4),
    ]
    report = run_lora_training(
        LoRATrainingConfig(
            dataset_jsonl=str(jsonl),
            output_dir=str(out_dir),
            max_epochs=4,
            patience=2,
            eval_split_ratio=0.2,
        ),
        step_fn=lambda ep, _tr, _ev, _cfg: seq[ep - 1],
    )
    assert report["best_epoch"] == 1
    assert len(report["epochs"]) == 3
    assert "plateaued" in report["stop_reason"]
    assert (out_dir / "training-report.json").is_file()


def test_csm_segment_builder_and_backend_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    main_path = BACKEND_DIR / "engines" / "csm_subprocess" / "main.py"
    spec = importlib.util.spec_from_file_location("csm_subprocess_main", main_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    build_generation_segments = mod.build_generation_segments

    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"RIFF")
    segs = build_generation_segments({
        "ref_audio": str(ref),
        "ref_text": "Ref text.",
    })
    assert len(segs) == 1
    assert segs[0]["role"] == "reference"

    # Full SubprocessBackend class check requires torch from VoiceStudio's runtime.
    pytest.importorskip("torch")
    from engines.csm_subprocess import CSMSubprocessBackend

    monkeypatch.delenv("OMNIVOICE_CSM_DIR", raising=False)
    ok, msg = CSMSubprocessBackend.is_available()
    assert isinstance(ok, bool)
    if not ok:
        assert "OMNIVOICE_CSM_DIR" in msg
    assert CSMSubprocessBackend.supports_adapter is True
    assert CSMSubprocessBackend.supports_context_history is True
    assert CSMSubprocessBackend._DEFAULT_SAMPLE_RATE == 24_000


def test_load_dataset_sliced_guard(tmp_path: Path) -> None:
    # 1. Explicit sliced=false is rejected even inside clips/
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    (clips_dir / "a.wav").write_bytes(b"RIFFdummy")
    (clips_dir / "b.wav").write_bytes(b"RIFFdummy")
    j_false = tmp_path / "false.jsonl"
    j_false.write_text(
        "\n".join(
            [
                json.dumps({"id": "1", "audio": "clips/a.wav", "text": "One.", "durationSeconds": 5.0, "sliced": False}),
                json.dumps({"id": "2", "audio": "clips/b.wav", "text": "Two.", "durationSeconds": 5.0, "sliced": False}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="marked unsliced"):
        load_dataset_jsonl(j_false)

    # 2. Explicit sliced=true is accepted even outside clips/
    moved_dir = tmp_path / "moved"
    moved_dir.mkdir()
    (moved_dir / "a.wav").write_bytes(b"RIFFdummy")
    (moved_dir / "b.wav").write_bytes(b"RIFFdummy")
    j_true = tmp_path / "true.jsonl"
    j_true.write_text(
        "\n".join(
            [
                json.dumps({"id": "1", "audio": "moved/a.wav", "text": "One.", "startSeconds": 10.0, "endSeconds": 15.0, "durationSeconds": 5.0, "sliced": True}),
                json.dumps({"id": "2", "audio": "moved/b.wav", "text": "Two.", "startSeconds": 15.0, "endSeconds": 20.0, "durationSeconds": 5.0, "sliced": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert len(load_dataset_jsonl(j_true)) == 2

    # 3. Omitted sliced flag with shared timestamped audio file is rejected
    (tmp_path / "episode.wav").write_bytes(b"RIFFdummy")
    j_shared = tmp_path / "shared.jsonl"
    j_shared.write_text(
        "\n".join(
            [
                json.dumps({"id": "1", "audio": "episode.wav", "text": "One.", "startSeconds": 0.0, "endSeconds": 5.0, "durationSeconds": 5.0}),
                json.dumps({"id": "2", "audio": "episode.wav", "text": "Two.", "startSeconds": 5.0, "endSeconds": 10.0, "durationSeconds": 5.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shared by multiple timestamped rows"):
        load_dataset_jsonl(j_shared)
