# -*- coding: utf-8 -*-
"""说话人区分：pyannote 全量聚类（离线精修用；日常走 fast_identify 的回合级声纹）。

torch / pyannote 一律**惰性导入**：顶层 import 会拖 12 秒（实测），而本模块只被
``diarize_worker`` 的全量模式用到 —— 谁 import 本模块（recorder、测试）都不该被拖住。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

# 纯算法拆到轻模块（无 torch），这里再导出，老调用方 `from .diarization import assign_speakers` 不变
from .speaker_assign import assign_speakers  # noqa: F401

if TYPE_CHECKING:                              # 只给类型检查用，运行时不 import
    from .config import Settings
    from .transcript import Segment


class DiarizationError(Exception):
    """说话人聚类不可用（如未配置 HF token）。"""


class Diarizer:
    def __init__(self, settings: "Settings"):
        if not settings.hf_token:
            raise DiarizationError("缺少 HF_TOKEN，无法使用说话人区分")
        from pyannote.audio import Pipeline

        self._pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=settings.hf_token,
        )

    def label(self, audio, sample_rate: int = 16000,
              num_speakers: int | None = None) -> list[tuple[float, float, str]]:
        """返回 [(start, end, label), ...]，时间以秒为单位。

        ``num_speakers``：已知本场有几个人时传进来，pyannote 不再猜人数，聚类更准
        （尤其短会/人少时）；None = 自动检测。
        """
        import torch

        waveform = torch.from_numpy(audio.astype("float32")).unsqueeze(0)
        kwargs = {}
        if num_speakers and int(num_speakers) > 0:
            kwargs["num_speakers"] = int(num_speakers)
        result = self._pipeline({"waveform": waveform, "sample_rate": sample_rate}, **kwargs)
        spans = []
        for turn, _, label in result.itertracks(yield_label=True):
            spans.append((float(turn.start), float(turn.end), str(label)))
        return spans
