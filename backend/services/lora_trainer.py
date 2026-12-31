"""Guarded 16-bit rsLoRA voice-adapter fine-tuning service (v8 B10).

Designed to consume the 24 kHz mono ``dataset.jsonl`` manifest produced by
``pipeline/src/narration-dataset.ts`` and train a lightweight speaker adapter
for CSM-1B (or other PEFT-compatible attention/MLP backbones) on consumer GPUs
such as an 8 GB GTX 1070 Ti (FP16, gradient checkpointing, batch size 1).

Pure configuration, dataset splitting, and early-stopping helpers stay free of
heavy ``torch`` / ``peft`` imports so they remain fast and unit-testable.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
FROZEN_MODULES: tuple[str, ...] = ("lm_head", "embed_tokens")


@dataclass(frozen=True)
class LoRATrainingConfig:
    """Validated hyperparameters for guarded rsLoRA speaker fine-tuning."""

    dataset_jsonl: str
    output_dir: str
    base_model: str = "sesame/csm-1b"
    r: int = 32
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    use_rslora: bool = True
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES
    fp16: bool = True
    gradient_checkpointing: bool = True
    batch_size: int = 1
    learning_rate: float = 1e-4
    max_epochs: int = 5
    eval_split_ratio: float = 0.15
    grad_norm_limit: float = 1.0
    patience: int = 2
    seed: int = 42
    sample_rate: int = 24_000
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.r <= 0:
            raise ValueError("r must be > 0")
        if self.lora_alpha <= 0:
            raise ValueError("lora_alpha must be > 0")
        if not (0.05 <= self.eval_split_ratio <= 0.4):
            raise ValueError("eval_split_ratio must be between 0.05 and 0.40")
        if self.grad_norm_limit <= 0:
            raise ValueError("grad_norm_limit must be > 0")
        if self.patience < 1:
            raise ValueError("patience must be >= 1")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        forbidden = set(self.target_modules) & set(FROZEN_MODULES)
        if forbidden:
            raise ValueError(
                f"Frozen modules cannot be targeted by LoRA: {sorted(forbidden)}"
            )


@dataclass(frozen=True)
class DatasetRow:
    id: str
    audio: str
    text: str
    duration_seconds: float
    speaker: str


def load_dataset_jsonl(jsonl_path: str | Path) -> list[DatasetRow]:
    """Parse ``dataset.jsonl`` emitted by ``pipeline/src/narration-dataset.ts``."""
    p = Path(jsonl_path)
    if not p.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {p}")
    rows: list[DatasetRow] = []
    timestamped_audio_counts: dict[str, int] = {}
    timestamped_rows: list[tuple[int, str, float, float, str]] = []
    base = p.parent
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        audio_raw = str(obj.get("audio", "")).strip()
        text = str(obj.get("text", "")).strip()
        row_id = str(obj.get("id", f"row-{line_no}")).strip()
        dur = float(obj.get("durationSeconds", obj.get("duration_seconds", 0.0)))
        speaker = str(obj.get("speaker", "narrator")).strip()
        if not audio_raw or not text:
            raise ValueError(f"Row {line_no} in {p} is missing 'audio' or 'text'.")
        audio_path = Path(audio_raw)
        resolved_path = audio_path if audio_path.is_absolute() else (base / audio_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"Row {line_no} in {p} references missing audio file: {resolved_path}"
            )
        resolved = str(resolved_path.resolve())
        has_timestamps = "startSeconds" in obj or "endSeconds" in obj
        sliced_flag = obj.get("sliced")
        if sliced_flag is False:
            raw_start = float(obj.get("startSeconds", 0.0))
            raw_end = float(obj.get("endSeconds", dur))
            raise ValueError(
                f"Row {line_no} in {p} is marked unsliced ({raw_start:.2f}..{raw_end:.2f}s in {audio_raw}). "
                "Re-run narration-dataset with --slice before LoRA training."
            )
        if has_timestamps and sliced_flag is not True:
            raw_start = float(obj.get("startSeconds", 0.0))
            raw_end = float(obj.get("endSeconds", dur))
            timestamped_audio_counts[resolved] = timestamped_audio_counts.get(resolved, 0) + 1
            timestamped_rows.append((line_no, resolved, raw_start, raw_end, audio_raw))
        rows.append(
            DatasetRow(
                id=row_id,
                audio=str(resolved_path),
                text=text,
                duration_seconds=dur,
                speaker=speaker,
            )
        )
    for line_no, resolved, raw_start, raw_end, audio_raw in timestamped_rows:
        if timestamped_audio_counts.get(resolved, 0) > 1:
            raise ValueError(
                f"Row {line_no} in {p} appears to be unsliced ({raw_start:.2f}..{raw_end:.2f}s in {audio_raw} "
                "is shared by multiple timestamped rows). Re-run narration-dataset with --slice before LoRA training."
            )
    if len(rows) < 2:
        raise ValueError(
            f"Dataset must contain at least 2 rows for train/eval split (got {len(rows)})."
        )
    return rows


def split_train_eval(
    rows: list[DatasetRow],
    eval_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[DatasetRow], list[DatasetRow]]:
    """Deterministic train/eval split guaranteeing at least 1 eval row."""
    if len(rows) < 2:
        raise ValueError("Need at least 2 rows to create a mandatory eval split.")
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    eval_count = max(1, round(len(shuffled) * eval_ratio))
    eval_count = min(eval_count, len(shuffled) - 1)
    return shuffled[eval_count:], shuffled[:eval_count]


def build_peft_lora_config_dict(cfg: LoRATrainingConfig) -> dict[str, Any]:
    """Return ``peft.LoraConfig`` kwargs keeping ``lm_head`` & ``embed_tokens`` frozen."""
    cfg.validate()
    return {
        "r": cfg.r,
        "lora_alpha": cfg.lora_alpha,
        "lora_dropout": cfg.lora_dropout,
        "use_rslora": cfg.use_rslora,
        "target_modules": list(cfg.target_modules),
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "modules_to_save": [],
    }


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    eval_loss: float
    grad_norm: float


class EarlyStopGuard:
    """Stops training on ``grad_norm > limit`` or ``eval_loss`` plateau."""

    def __init__(self, *, grad_norm_limit: float = 1.0, patience: int = 2) -> None:
        self.grad_norm_limit = grad_norm_limit
        self.patience = patience
        self.best_eval_loss: float | None = None
        self.best_epoch: int | None = None
        self.stale_epochs = 0

    def check(self, metrics: EpochMetrics) -> tuple[bool, str | None]:
        """Return ``(should_stop, reason)`` after an epoch completes."""
        if not math.isfinite(metrics.grad_norm):
            return (
                True,
                f"grad_norm became non-finite ({metrics.grad_norm}); stopping to prevent divergence",
            )
        if not math.isfinite(metrics.train_loss) or not math.isfinite(metrics.eval_loss):
            return (
                True,
                f"loss became non-finite (train={metrics.train_loss}, eval={metrics.eval_loss})",
            )
        if metrics.grad_norm > self.grad_norm_limit:
            return (
                True,
                f"grad_norm {metrics.grad_norm:.3f} exceeded limit {self.grad_norm_limit:.3f}",
            )
        if self.best_eval_loss is None or metrics.eval_loss < self.best_eval_loss:
            self.best_eval_loss = metrics.eval_loss
            self.best_epoch = metrics.epoch
            self.stale_epochs = 0
            return False, None
        self.stale_epochs += 1
        if self.stale_epochs >= self.patience:
            return (
                True,
                f"eval_loss plateaued for {self.stale_epochs} epoch(s) "
                f"(best {self.best_eval_loss:.4f} at epoch {self.best_epoch})",
            )
        return False, None


StepFn = Callable[
    [int, list[DatasetRow], list[DatasetRow], LoRATrainingConfig],
    EpochMetrics,
]


def run_lora_training(
    cfg: LoRATrainingConfig,
    *,
    step_fn: StepFn | None = None,
) -> dict[str, Any]:
    """Execute guarded rsLoRA training and write ``training-report.json``.

    Pass ``step_fn`` in tests or custom runners; otherwise requires ``torch`` and
    ``peft`` to be installed inside the engine's isolated training environment.
    """
    cfg.validate()
    rows = load_dataset_jsonl(cfg.dataset_jsonl)
    train_rows, eval_rows = split_train_eval(rows, cfg.eval_split_ratio, cfg.seed)
    peft_cfg = build_peft_lora_config_dict(cfg)

    if step_fn is None:
        try:
            import peft  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "LoRA training requires torch and peft inside the CSM/training venv. "
                "Install backend/engines/csm_subprocess/requirements.txt first."
            ) from exc
        raise NotImplementedError(
            "Default HuggingFace/CSM training loop hook is not wired to downloaded "
            "weights yet; supply step_fn or install sesame/csm-1b weights."
        )

    guard = EarlyStopGuard(
        grad_norm_limit=cfg.grad_norm_limit,
        patience=cfg.patience,
    )
    history: list[dict[str, Any]] = []
    stop_reason: str | None = None

    for epoch in range(1, cfg.max_epochs + 1):
        metrics = step_fn(epoch, train_rows, eval_rows, cfg)
        should_stop, reason = guard.check(metrics)
        history.append({
            **asdict(metrics),
            "stopped": should_stop,
            "stop_reason": reason,
        })
        if should_stop:
            stop_reason = reason
            break

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "base_model": cfg.base_model,
        "peft_config": peft_cfg,
        "frozen_modules": list(FROZEN_MODULES),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "fp16": cfg.fp16,
        "gradient_checkpointing": cfg.gradient_checkpointing,
        "batch_size": cfg.batch_size,
        "best_epoch": guard.best_epoch,
        "best_eval_loss": guard.best_eval_loss,
        "stop_reason": stop_reason,
        "epochs": history,
    }
    report_path = out_dir / "training-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
