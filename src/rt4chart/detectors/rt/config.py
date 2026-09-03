from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from typing import Literal


@dataclass(frozen=True)
class ChunkingConfig:
    window_sentences: int = 10
    overlap_sentences: int = 2
    max_chunks: int | None = None  # None => must cover full context


RTJudgeStyle = Literal["premise", "direct"]


@dataclass(frozen=True)
class RTDetectorConfig:
    chunking: ChunkingConfig = ChunkingConfig()

    claim_extract_mode: Literal["focus", "once"] = "focus"

    judge_max_concurrency: int = 8
    judge_prompt: str = "baseline"
    judge_prompt_path: Path | None = None
    judge_style: RTJudgeStyle = "premise"
    # RT-only: case_veto stage-2 (second pass / veto) configuration.
    case_veto_second_pass_temperature: float = 0.0
    case_veto_second_pass_prompt_preset: str = "baseline"
    case_veto_second_pass_prompt_config_path: Path | None = None
    case_veto_second_pass_include_stage1_meta: bool | None = None
