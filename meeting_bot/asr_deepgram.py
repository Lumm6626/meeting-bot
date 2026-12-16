# -*- coding: utf-8 -*-
"""Deepgram 云端识别（Nova 系列）：免费 $200 一次性额度（永不过期）、按分钟计费。

为什么加它：Groq 免费层实测只有 100 次请求/天（逐句识别一场 16 分钟的会就用光），
而 Deepgram 新账号送 $200 额度（Nova 折算 ≈ 700+ 小时音频、无需绑卡），**按分钟
计费、不按请求数** → 「逐句上传」这种高请求数用法不再是瓶颈；文档延迟 0.5~1.5 秒，
支持多语种（``language=multi``）。

接口是普通 REST（不是 WebSocket），和现有「一段音频 → 一批 Segment」的管道完全兼容：

    POST https://api.deepgram.com/v1/listen?model=nova-3&language=multi&...
    Authorization: Token <DEEPGRAM_API_KEY>
    body: 16bit 单声道 16k WAV
    → {"results": {"utterances": [{"start","end","transcript"}], "channels": [...]}}

与 CloudASREngine 同接口：``transcribe(audio, sample_rate=16000, should_stop=None)
-> list[Segment]``。失败抛 CloudASRError（Recorder 按「识别批失败」处理 → 可回退
下一个 provider：groq / sensevoice / local）。key 无效抛 CloudASRConfigError。
"""
from __future__ import annotations

import logging
import os
import time
from typing import Callable

import httpx

from .asr import (CloudASRConfigError, CloudASRError, _is_mostly_cjk,
                  _normalize_lang, encode_wav)
from .config import ConfigError, Settings
from .transcript import Segment

logger = logging.getLogger(__name__)

DEEPGRAM_BASE_URL = "https://api.deepgram.com"
DEEPGRAM_DEFAULT_MODEL = "nova-3"
# 默认 en：实测 nova-3 对英文最准；multi（多语种混说）对英文明显变差、对纯中文直接返回空；
# detect_language 会把中文误判成印尼语。中文会议靠下面的「语种自适应」自动切过去。
DEEPGRAM_DEFAULT_LANGUAGE = "en"
# 语种自适应：主语种的识别结果为空时，换另一语种（en↔zh）再试一次。
# 看最近 WINDOW 句的结果：其中 >= THRESHOLD 句只有另一语种能识别 → 把本场主语种换掉
# （之后不再双倍请求）。滑动窗口：英文会里偶尔夹一两句中文不会误切；中文会里偶尔夹
# 一句英文也不会把趋势清零。
DEEPGRAM_SWITCH_WINDOW = 5
DEEPGRAM_SWITCH_THRESHOLD = 3
DEEPGRAM_TIMEOUT = 20.0                # 单次请求超时（秒）
DEEPGRAM_MAX_ATTEMPTS = 2              # 首次 + 1 次重试
DEEPGRAM_RETRY_BACKOFF = 1.0           # 第 n 次失败后等 n 秒再试
DEEPGRAM_STOP_POLL = 0.1               # 可中断退避的轮询粒度（秒）

_CONFIG_HINT = ("缺少 DEEPGRAM_API_KEY：去 https://console.deepgram.com 免费注册"
                "（送 $200 额度、无需绑卡），把 key 填进 .env 的 DEEPGRAM_API_KEY")


class DeepgramASREngine:
    """Deepgram 实时语音识别（按分钟计费，额度 ¥$200 一次性、不按请求数）。"""

    def __init__(self, settings: Settings,
                 on_notice: Callable[[str], None] | None = None,
                 client: httpx.Client | None = None,
                 language: str | None = None):
        key = ((os.getenv("DEEPGRAM_API_KEY") or "").strip()
               or (getattr(settings, "deepgram_api_key", "") or "").strip())
        if not key:
            raise ConfigError(_CONFIG_HINT)
        self._key = key
        self._model = ((getattr(settings, "deepgram_asr_model", "") or "")
                       or DEEPGRAM_DEFAULT_MODEL).strip()
        self._language = ((language
                           or getattr(settings, "deepgram_language", "")
                           or DEEPGRAM_DEFAULT_LANGUAGE).strip() or DEEPGRAM_DEFAULT_LANGUAGE)
        # 自适应：最近若干句「靠主语种 / 靠另一语种」的结果（见 DEEPGRAM_SWITCH_*）
        self._lang_history: list[str] = []
        self._on_notice = on_notice
        self._client = client or httpx.Client(base_url=DEEPGRAM_BASE_URL,
                                              timeout=DEEPGRAM_TIMEOUT)
        self._owns_client = client is None

    def _params(self, language: str | None = None) -> dict:
        """请求参数：Nova 系列可取 utterance 切句 + 智能标点。"""
        return {
            "model": self._model,
            "language": language or self._language,
            "smart_format": "true",
            "punctuate": "true",
            "utterances": "true",
        }

    def _alternate_language(self) -> str | None:
        """语种自适应的「另一语种」：只在 en ↔ zh 之间互切（其它配置不猜）。"""
        lang = (self._language or "").strip().lower()
        if lang.startswith("en"):
            return "zh"
        if lang.startswith("zh"):
            return "en"
        return None

    def transcribe(self, audio, sample_rate: int = 16000,
                   should_stop: Callable[[], bool] | None = None) -> list[Segment]:
        """一段音频 → Segment 列表（带语种自适应）。失败抛 CloudASRError。

        语种自适应：Deepgram 没有可靠的多语种自动模式（实测 multi 对纯中文返回空；
        detect_language 把中文误判成印尼语）。所以：主语种（默认 en）没听出字时，
        换另一语种（en↔zh）再试一次；看最近 WINDOW 句里是否 >= THRESHOLD 句只能靠
        另一语种 → 把本场主语种换掉（之后不再双倍请求）。
        """
        wav = encode_wav(audio, sample_rate)
        seconds = float(len(audio)) / float(sample_rate or 16000)
        segs = self._transcribe_once(wav, seconds, self._language, should_stop)
        if segs:
            self._note_language("primary")
            return segs
        alt = self._alternate_language()
        if alt is None:
            return segs
        alt_segs = self._transcribe_once(wav, seconds, alt, should_stop)
        if not alt_segs:
            return segs
        self._note_language("alternate")
        return alt_segs

    def _note_language(self, outcome: str) -> None:
        """记一句「靠主语种 / 靠另一语种」的结果；趋势明显就把主语种换掉。"""
        self._lang_history.append(outcome)
        if len(self._lang_history) > DEEPGRAM_SWITCH_WINDOW:
            del self._lang_history[: len(self._lang_history) - DEEPGRAM_SWITCH_WINDOW]
        alt = self._alternate_language()
        if alt is None:
            return
        wins = sum(1 for x in self._lang_history if x == "alternate")
        if wins >= DEEPGRAM_SWITCH_THRESHOLD:
            logger.info("Deepgram 语种自适应：主语种 %s → %s"
                        "（最近 %d 句里 %d 句只有 %s 能识别）",
                        self._language, alt, len(self._lang_history), wins, alt)
            self._language = alt
            self._lang_history.clear()

    def _transcribe_once(self, wav: bytes, seconds: float, language: str,
                         should_stop: Callable[[], bool] | None = None) -> list[Segment]:
        """按指定语种发请求（含重试）；返回 Segment 列表（空 = 没听出东西）。"""
        last_error: object = None
        for attempt in range(DEEPGRAM_MAX_ATTEMPTS):
            # 只在「重试之前」看停止信号（退避里也会查）。attempt 0 绝不能因此拒发：
            # Recorder 收尾时是先置 _stop 再 flush 尾部语句的——收尾批永远是在
            # _stop=True 的状态下开始识别的，在这里拒发就会每场丢最后一句 + 误触发降级。
            if attempt > 0 and should_stop is not None and should_stop():
                raise CloudASRError("识别被停止")
            try:
                resp = self._client.post(
                    "/v1/listen", params=self._params(language),
                    headers={"Authorization": f"Token {self._key}",
                             "Content-Type": "audio/wav"},
                    content=wav)
            except httpx.HTTPError as e:          # 连接失败/超时：瞬时故障，退避重试
                last_error = e
                if attempt + 1 < DEEPGRAM_MAX_ATTEMPTS:
                    _sleep_backoff(attempt, should_stop)
                continue
            status = resp.status_code
            if status in (401, 403):
                raise CloudASRConfigError(
                    f"DEEPGRAM_API_KEY 无效或无权限（HTTP {status}）：请到 "
                    "https://console.deepgram.com 重新生成 key 并更新 .env")
            if status == 429 or status >= 500:
                last_error = CloudASRError(
                    f"Deepgram HTTP {status}: {resp.text[:200]}")
                if attempt + 1 < DEEPGRAM_MAX_ATTEMPTS:
                    _sleep_backoff(attempt, should_stop)
                continue
            if status >= 400:
                raise CloudASRError(
                    f"云端识别请求被拒绝（HTTP {status}）：{resp.text[:200]}")
            try:
                data = resp.json()
            except ValueError as e:
                raise CloudASRError(f"Deepgram 响应不是 JSON：{e}") from e
            segs = _segments_from_deepgram(data, seconds)
            logger.info("Deepgram 识别完成（%s）：%.1fs 音频 → %d 句",
                        language, seconds, len(segs))
            return segs
        cause = last_error if isinstance(last_error, BaseException) else None
        raise CloudASRError(
            f"云端识别不可用（重试 {DEEPGRAM_MAX_ATTEMPTS - 1} 次仍失败）：{last_error}"
        ) from cause

    def close(self) -> None:
        if self._owns_client:
            try:
                self._client.close()
            except Exception:
                pass


def _sleep_backoff(attempt: int, should_stop: Callable[[], bool] | None = None) -> None:
    """退避等待（可被停止信号切片打断）。"""
    deadline = time.monotonic() + DEEPGRAM_RETRY_BACKOFF * (attempt + 1)
    while time.monotonic() < deadline:
        if should_stop is not None and should_stop():
            raise CloudASRError("识别被停止")
        time.sleep(DEEPGRAM_STOP_POLL)


def _segment_lang(text: str, detected: str) -> str:
    """逐句语种：中文为主标 zh（跳过翻译）；否则用检测到的语种（未知则留空）。

    ``detected`` 可能是 Deepgram 的 ``multi``（多语种混说模式）/ ``unknown`` —— 那些
    不是真语种，当空处理（否则会被归一化成 ``mu`` 之类，字幕里冒出个怪前缀）。
    """
    if _is_mostly_cjk(text):
        return "zh"
    raw = str(detected or "").strip()
    if raw.lower() in ("multi", "unknown", "auto", ""):
        return ""
    lang = _normalize_lang(raw)
    return "" if lang in ("", "zh") else lang


def _segments_from_deepgram(data: object, seconds: float) -> list[Segment]:
    """Deepgram 响应 → Segment 列表（优先 utterances，回退 channel 替代文本）。"""
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, dict):
        raise CloudASRError("Deepgram 响应缺少 results（接口格式异常）")
    channels = results.get("channels") or []
    detected = ""
    if channels and isinstance(channels[0], dict):
        detected = str(channels[0].get("detected_language")
                       or channels[0].get("language") or "")

    out: list[Segment] = []
    utterances = results.get("utterances")
    if isinstance(utterances, list) and utterances:
        for u in utterances:
            if not isinstance(u, dict):
                continue
            text = str(u.get("transcript") or "").strip()
            if not text:
                continue
            start = _as_float(u.get("start"), 0.0)
            end = max(start, _as_float(u.get("end"), start))
            # utterance 自带的 language 优先（多语种混说时逐句不同）
            seg_detected = str(u.get("language") or detected or "")
            out.append(Segment(start=start, end=end, text=text,
                               lang=_segment_lang(text, seg_detected)))
        if out:
            return out

    alt: dict = {}
    if channels and isinstance(channels[0], dict):
        alternatives = channels[0].get("alternatives") or []
        if alternatives and isinstance(alternatives[0], dict):
            alt = alternatives[0]
    text = str(alt.get("transcript") or "").strip()
    if not text:
        return []
    words = alt.get("words") or []
    start = 0.0
    end = seconds
    if words and isinstance(words[0], dict):
        start = _as_float(words[0].get("start"), 0.0)
    if words and isinstance(words[-1], dict):
        end = max(start, _as_float(words[-1].get("end"), seconds))
    return [Segment(start=start, end=end, text=text,
                    lang=_segment_lang(text, detected))]


def _as_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
