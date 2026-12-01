# -*- coding: utf-8 -*-
"""从会议录音里切出「某个说话人的一小段」用来试听确认。

为什么单独做切片而不是整段播放：

- 整场录音动辄一小时、几十上百 MB，用户只想听 3~6 秒就能认出是谁；
- 声纹向量是从整场里算的，人耳确认却只需要一小段干净、连续、不与人重叠的语音
  —— 挑错片段（"嗯""OK" 半秒）等于没听。

设计约束：

- 切片只用标准库 ``wave``：会议录音本来就是 16kHz 单声道 16bit PCM，直读直写；
- 播放走 QtMultimedia，但**延迟到第一次播放时才创建播放器**，这样切片函数可以
  在没有任何 Qt 事件循环的地方（脚本 / 测试）直接用；
- 临时文件由调用方给路径，播放器不负责删（Windows 上播放中删文件会失败）。
"""
from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

# 太短的片段听不出音色（"嗯""OK"这种），太长用户等得不耐烦
CLIP_MIN_SECONDS = 2.0
CLIP_MAX_SECONDS = 6.0
# 相邻语句间隔小于这个值就拼成一段（换气/停顿不算断开）
SPAN_JOIN_GAP = 1.0


@dataclass(frozen=True)
class Clip:
    """一段可播放的切片。"""
    start: float
    end: float

    @property
    def seconds(self) -> float:
        return max(0.0, self.end - self.start)


def pick_window(spans, max_seconds: float = CLIP_MAX_SECONDS,
                join_gap: float = SPAN_JOIN_GAP) -> Clip | None:
    """从某人的语句区间里挑一段最适合听音色的。

    ``spans`` 是 ``[(start, end), ...]``（同一说话人的语句时间戳，顺序不限）。
    先按 ``join_gap`` 把相邻语句拼成连续窗口（换气停顿不算断开），再取**最长**
    的那个（长 = 信息多 = 更容易听出是谁），截到 ``max_seconds``。

    没有可用区间（空 / 全是零长度）→ None，调用方据此禁用试听按钮。
    """
    clean = sorted((float(s), float(e)) for s, e in spans if float(e) - float(s) > 0.0)
    if not clean:
        return None
    windows: list[list[float]] = []
    for start, end in clean:
        if windows and start - windows[-1][1] <= join_gap:
            windows[-1][1] = max(windows[-1][1], end)
        else:
            windows.append([start, end])
    best = max(windows, key=lambda w: w[1] - w[0])
    start, end = best[0], best[1]
    if end - start > max_seconds:
        end = start + max_seconds          # 从窗口开头截，避免切到句中
    return Clip(start=start, end=end)


def write_clip(src_wav: str | Path, clip: Clip, out_path: str | Path) -> Path | None:
    """把 ``clip`` 那段从 ``src_wav`` 切出来写成新的 wav（同采样率/声道/位深）。

    返回写好的路径；源文件不存在、不是 PCM wav、或切片落在文件外 → None
    （调用方据此提示「本场没有可用录音」而不是崩掉）。
    """
    src_path = Path(src_wav)
    if not src_path.is_file():
        return None
    out = Path(out_path)
    try:
        with wave.open(str(src_path), "rb") as src:
            rate = src.getframerate()
            channels = src.getnchannels()
            width = src.getsampwidth()
            if width != 2 or rate <= 0:       # 只处理 16bit PCM（会议录音就是这个）
                return None
            total = src.getnframes()
            first = max(0, int(clip.start * rate))
            last = min(total, int(clip.end * rate))
            if last <= first:
                return None
            src.setpos(first)
            frames = src.readframes(last - first)
    except (wave.Error, OSError):
        return None
    if not frames:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with wave.open(str(out), "wb") as dst:
            dst.setnchannels(channels)
            dst.setsampwidth(width)
            dst.setframerate(rate)
            dst.writeframes(frames)
    except (wave.Error, OSError):
        return None
    return out


class ClipPlayer:
    """试听播放器：一次只播一段，重播会先停掉上一段。"""

    def __init__(self) -> None:
        self._player = None                # 延迟创建：切片测试不需要 Qt
        self._output = None
        self.last_error = ""

    # ---------------------------------------------------------------- 内部
    def _ensure(self) -> bool:
        if self._player is not None:
            return True
        try:
            from PyQt6.QtCore import QUrl                  # noqa: F401
            from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
        except Exception as e:                            # 没装 QtMultimedia / 无音频后端
            self.last_error = f"播放器不可用：{e}"
            return False
        try:
            self._player = QMediaPlayer()
            self._output = QAudioOutput()
            self._player.setAudioOutput(self._output)
            self._player.errorOccurred.connect(self._on_error)
            self._output.setVolume(1.0)
        except Exception as e:
            self.last_error = f"播放器初始化失败：{e}"
            self._player = None
            return False
        return True

    def _on_error(self, _err, msg: str = "") -> None:
        self.last_error = msg or "播放失败"

    # ---------------------------------------------------------------- 对外
    def play(self, wav_path: str | Path) -> bool:
        """播放一个 wav；成功返回 True（异步播放，立即返回）。"""
        if not self._ensure():
            return False
        from PyQt6.QtCore import QUrl
        try:
            self._player.stop()
            self._player.setSource(QUrl.fromLocalFile(str(wav_path)))
            self._player.play()
        except Exception as e:
            self.last_error = f"播放失败：{e}"
            return False
        return True

    def stop(self) -> None:
        if self._player is not None:
            try:
                self._player.stop()
            except Exception:
                pass

    def is_playing(self) -> bool:
        if self._player is None:
            return False
        try:
            return self._player.playbackState().name == "PlayingState"
        except Exception:
            return False
