# -*- coding: utf-8 -*-
"""从会议录音里切出「某个说话人的一小段」并**立刻**放出来，用来试听确认。

为什么单独做切片而不是整段播放：

- 整场录音动辄一小时、几十上百 MB，用户只想听 3~6 秒就能认出是谁；
- 声纹向量是从整场里算的，人耳确认却只需要一小段干净、连续、不与人重叠的语音
  —— 挑错片段（"嗯""OK" 半秒）等于没听。

为什么不写临时 wav 文件、不用 QMediaPlayer（2026-12-03 实测换掉）：

- QMediaPlayer 要先探测/解封装/解码，再开音频设备，一次点击到出声 300~600ms；
- 更要命的是它依赖多媒体后端插件：本机 PyQt6 6.7.1 的 FFmpeg 后端直接返回
  ``ResourceError: Not available``，而 ``play()`` 照样返回成功 —— 用户点了没声音、
  界面上也没有任何报错。试听是「听着声音确认是谁」的最后一道关，不能靠这么脆的链路。

现在的做法（实测点击到出声 ≈ 一块缓冲，耳朵听不出来）：

- 录音本来就是 16kHz 单声道 16bit PCM，直接 ``wave`` 读进内存，**不落盘**；
- 输出走 ``soundcard``（和录制同一个 WASAPI 库），**面板打开时就把流开好**（开设备
  那 ~300ms 藏在用户看卡片的时间里），空闲时不往里写数据（缓冲留空，点击才即时）；
- 点击只做一件事：把「当前要播的这段 PCM」换成它。没有解码、没有开设备、没有写盘。
"""
from __future__ import annotations

import threading
import wave
from dataclasses import dataclass
from pathlib import Path

# 太短的片段听不出音色（"嗯""OK"这种），太长用户等得不耐烦
CLIP_MIN_SECONDS = 2.0
CLIP_MAX_SECONDS = 6.0
# 相邻语句间隔小于这个值就拼成一段（换气/停顿不算断开）
SPAN_JOIN_GAP = 1.0
# 输出块大小：20ms 一块。再小对延迟没有帮助（瓶颈是 WASAPI 缓冲），只会空转
BLOCK_MS = 20.0


@dataclass(frozen=True)
class Clip:
    """一段可播放的切片（时间区间）。"""
    start: float
    end: float

    @property
    def seconds(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class PcmClip:
    """一段切片的声音本体：16bit 小端 PCM（会议录音就是这个格式）。"""
    data: bytes
    rate: int
    channels: int = 1

    @property
    def seconds(self) -> float:
        per_frame = max(1, self.rate * self.channels * 2)
        return len(self.data) / per_frame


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


def read_pcm(src_wav: str | Path, clip: Clip) -> PcmClip | None:
    """把 ``clip`` 那段从 ``src_wav`` 读成内存里的 PCM（不写任何临时文件）。

    源文件不存在、不是 16bit PCM wav、或切片落在文件外 → None（调用方据此不显示
    试听按钮，而不是给一个点了没反应的按钮）。
    """
    src_path = Path(src_wav)
    if not src_path.is_file():
        return None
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
    except (wave.Error, OSError, EOFError):
        return None
    if not frames:
        return None
    return PcmClip(data=frames, rate=rate, channels=channels)


class ClipPlayer:
    """试听播放器：常开输出流 + 内存 PCM，点击到出声 ≈ 一块缓冲。

    用法（面板打开 → 预载 → 点谁播谁）::

        player.prepare({"SPEAKER_00": pcm, "SPEAKER_01": pcm})
        player.play("SPEAKER_00")      # 立即返回，声音马上出来
        player.stop()                  # 停播（流保持常开，再点还是即时）
        player.close()                 # 面板关掉：放掉音频设备

    一次只播一段，换人重播会直接切过去。任何失败都写 ``last_error`` 让界面提示，
    绝不静默 —— 上一版「点了没反应」就是被静默吞掉的。
    """

    def __init__(self, block_ms: float = BLOCK_MS) -> None:
        self._block_ms = max(5.0, float(block_ms))
        self._lock = threading.Lock()
        self._clips: dict[str, PcmClip] = {}
        self._active: PcmClip | None = None
        self._pos = 0                            # 已送出的字节数
        self._playing = False
        self._thread: threading.Thread | None = None
        self._close_flag = threading.Event()     # 通知线程收摊（关流）
        self._wake = threading.Event()           # 点击时叫醒空闲的播放线程
        self._stream_format: tuple[int, int] | None = None
        self.last_error = ""

    # ---------------------------------------------------------------- 对外
    def prepare(self, clips: dict[str, PcmClip]) -> None:
        """预载所有切片并把输出流开好（面板打开时调用，耗时藏在用户看卡片时）。"""
        with self._lock:
            self._clips = {str(k): v for k, v in dict(clips or {}).items()}
            first = next(iter(self._clips.values()), None)
        if first is not None:
            self._ensure_stream(first.rate, first.channels)

    def play(self, key: str) -> bool:
        """播放 ``key`` 对应的切片；成功返回 True（异步播放，立即返回）。"""
        with self._lock:
            clip = self._clips.get(str(key))
        if clip is None:
            self.last_error = "这段录音没有载入（本场没有可用音频？）"
            return False
        # 先确保流是开的（必要时重开；重开会先 stop，所以必须排在设 _active 之前）
        self._ensure_stream(clip.rate, clip.channels)
        with self._lock:
            self._active = clip
            self._pos = 0
            self._playing = True
        self._wake.set()                 # 空闲线程在睡：立刻叫醒它去写这一段
        return True

    def stop(self) -> None:
        """停播（不关流：再点还是即时出声）。"""
        with self._lock:
            self._active = None
            self._pos = 0
            self._playing = False

    def close(self) -> None:
        """放掉音频设备与播放线程（面板关闭 / 退出时调用，幂等）。"""
        self.stop()
        self._close_flag.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self._stream_format = None

    def is_playing(self) -> bool:
        return self._playing

    @property
    def is_ready(self) -> bool:
        """输出流是否已开好（真点下去就能出声）。"""
        thread = self._thread
        return thread is not None and thread.is_alive()

    # ---------------------------------------------------------------- 内部
    def _ensure_stream(self, rate: int, channels: int) -> None:
        fmt = (int(rate), int(channels))
        if self._thread is not None and self._thread.is_alive() \
                and self._stream_format == fmt:
            return
        self.close()
        self._stream_format = fmt
        self._close_flag.clear()
        self._wake.clear()
        self._thread = threading.Thread(target=self._run, args=fmt,
                                        name="clip-player", daemon=True)
        self._thread.start()

    def _take_block(self, block_frames: int) -> bytes | None:
        """取下一块要播的 PCM；没有在播 → None（线程据此喂静音保活）。"""
        with self._lock:
            clip, pos = self._active, self._pos
            if clip is None:
                return None
            frame_bytes = 2 * max(1, clip.channels)
            chunk = clip.data[pos:pos + block_frames * frame_bytes]
            chunk = chunk[:len(chunk) - len(chunk) % frame_bytes]   # 对齐到采样帧
            if not chunk:
                self._active = None
                self._pos = 0
                self._playing = False
                return None
            self._pos = pos + len(chunk)
            if self._pos >= len(clip.data):
                self._active = None            # 最后一块送完就算播完
                self._playing = False
        return chunk

    def _run(self, rate: int, channels: int) -> None:
        """播放线程：设备开一次，之后一直喂数据（没在播就喂静音）。"""
        try:
            import numpy as np
            import soundcard as sc
        except Exception as e:                       # 依赖缺失：明确报错，别静默
            self.last_error = f"播放器不可用：{e}"
            return
        block_frames = max(64, int(rate * self._block_ms / 1000.0))
        try:
            speaker = sc.default_speaker()
            with speaker.player(samplerate=rate, channels=channels,
                                blocksize=block_frames) as player:
                while not self._close_flag.is_set():
                    chunk = self._take_block(block_frames)
                    if chunk is None:
                        # 空闲时**不写**任何数据：WASAPI 的缓冲空着，点击那一刻这段
                        # PCM 才能立刻写进去。若一直喂静音把缓冲灌满，点击后得先等
                        # 缓冲里那一段静音放完（实测多出 60~80ms）。设备本身不关
                        # （Start 过就一直活着），所以不用喂数据保活。
                        self._wake.wait(0.05)
                        self._wake.clear()
                        continue
                    data = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
                    if channels > 1:
                        data = data.reshape(-1, channels)
                    if len(data) < block_frames:     # 最后一块补齐，别让设备等数据
                        pad = np.zeros((block_frames - len(data),)
                                       if channels == 1 else (block_frames - len(data), channels),
                                       dtype=np.float32)
                        data = np.concatenate([data, pad]) if channels == 1 \
                            else np.vstack([data, pad])
                    player.play(data)
        except Exception as e:                       # 没有输出设备 / 设备被独占
            self.last_error = f"播放器打不开（没有可用扬声器？）：{e}"
        finally:
            with self._lock:
                self._playing = False
