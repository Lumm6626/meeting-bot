# -*- coding: utf-8 -*-
"""从会议录音里切出「某个说话人的一小段」并**立刻**放出来，用来试听确认。

为什么单独做切片而不是整段播放：

- 整场录音动辄一小时、几十上百 MB，用户只想听 3~6 秒就能认出是谁；
- 声纹向量是从整场里算的，人耳确认却只需要一小段干净、连续、不与人重叠的语音
  —— 挑错片段（"嗯""OK" 半秒）等于没听。

播放链路（2026-12-23 重做：一次「点了完全没声音」的复盘）

上一版只有一条路：soundcard 常开输出流，空闲时一个采样都不写。这条路本身没错
（实测点击到出声 ≈ 一块缓冲），但它有个致命性质：**出不了声时没有任何出口**。
复盘「点了根本听不到」时发现，所有失败都掉进同一个坑：

- 设备打不开 / soundcard 导入失败 / 输出流卡住不再消费 → 只在后台线程里写一句
  ``last_error``，而 ``play()`` 照样返回 True、界面照样显示「正在播放…→已播完」；
- 一个字的日志都没有（桌面快捷方式用 pythonw 启动，连 stderr 都没有），事后完全
  无法判断当时是哪种失败；
- 挑出来的片段落在整场录音的静音区（录音设备没选对、两人抢话）时，放出来当然
  是安静，而界面一切正常。

现在改成「两条腿 + 永不静默」：

1. 主路：soundcard 常开输出流（点击即时），开流要等它就绪 —— 起不来当场记日志、
   直接换备用路，不再等用户点下去才知道；
2. 备用路：``winsound.PlaySound``（标准库 winmm，Windows 自带，不碰 soundcard 的缓冲
   逻辑）：写一个临时 wav 异步播放，面板关闭即删。主路起不来 **或播到一半挂掉/卡死**
   都自动切过去重播这一段；
3. ``poll()`` 由界面每 ~200ms 调一次：判定 playing / done / error / idle，并在「点了之后
   一个采样都没送出去」「送了一半卡住」时给出具体原因 —— 界面据此显示错误文字，
   **不会再把「根本没播」显示成「已播完」**；
4. 每一步都写日志：设备名、采样率、声道、片段秒数、响度、走的哪条路、失败原因；
5. 挑片段先看响度：最响的一个 100ms 窗都低于 ``SILENCE_RMS`` 的窗口不要（换下一个
   候选），一个都不够响就告诉用户「这段录音几乎没有声音」，而不是给一个点了没反应的
   按钮。

线程模型（别改坏，这里踩过坑）：一次播放 = 一个 token，一代输出流 = 一个 ``_Stream``。
每个 ``_Stream`` 自带 stop/wake/ready 事件和序号 ``gen``；线程回写任何共享状态前都要
核对 ``gen`` / token —— 卡死的僵尸线程醒过来也不会污染新流、不会把下一次播放的状态
清掉。关流时 ``join`` 有超时，收不掉的线程进 ``_zombies`` 慢慢收，绝不阻塞界面。
"""
from __future__ import annotations

import logging
import math
import struct
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# 太短的片段听不出音色（"嗯""OK"这种），太长用户等得不耐烦
CLIP_MAX_SECONDS = 6.0
# 相邻语句间隔小于这个值就拼成一段（换气/停顿不算断开）
SPAN_JOIN_GAP = 1.0
# 输出块大小：20ms 一块。再小对延迟没有帮助（瓶颈是 WASAPI 缓冲），只会空转
BLOCK_MS = 20.0
# 响度阈值：最响的 100ms 窗 RMS 低于这个就当「这一段没有声音」（≈ -54 dBFS）。
# 语音窗一般 0.02~0.3，纯静音 0.0001 —— 用「最响的窗」而不是整段平均，是因为
# 6 秒里只有 1 秒说话时整段平均会被静音稀释到听不见也照样判成静音。
SILENCE_RMS = 0.002
# 响度按 100ms 窗算最大值
LOUDNESS_WINDOW_MS = 100.0
# 看门狗：点了这么久还没送出第一个采样 = 输出流没在消费（设备没开/被占/流死了）
PROGRESS_TIMEOUT = 1.2
# 播到一半这么久没有新的一块出去 = 流卡死
STALL_TIMEOUT = 1.0
# 等主路开流就绪的上限（冷启动实测 0.4~0.6 秒；超时 = 这条设备起不来，换备用路）
READY_TIMEOUT = 1.0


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

    @property
    def rms(self) -> float:
        """整段的平均音量（0~1）。0 = 纯静音，正常语音 0.03~0.3。"""
        return pcm_rms(self.data)

    @property
    def loudness(self) -> float:
        """最响的一个 100ms 窗的 RMS（0~1）——「这段到底有没有声音」看这个。"""
        return pcm_loudness(self.data, self.rate, self.channels)

    @property
    def audible(self) -> bool:
        return self.loudness >= SILENCE_RMS


def pcm_rms(data: bytes) -> float:
    """16bit 小端 PCM 的整段平均 RMS（0~1）。算不出来就当 0（宁可不播也不放哑巴）。"""
    if not data:
        return 0.0
    usable = data[:len(data) - len(data) % 2]
    if not usable:
        return 0.0
    try:
        import numpy as np
        x = np.frombuffer(usable, dtype="<i2").astype(np.float32)
        if x.size == 0:
            return 0.0
        return float(np.sqrt(float((x * x).mean())) / 32768.0)
    except Exception:                    # numpy 不在：退回标准库抽样估算
        import array
        arr = array.array("h")
        arr.frombytes(usable)
        if not arr:
            return 0.0
        step = max(1, len(arr) // 2000)
        picked = arr[::step]
        return math.sqrt(sum(float(v) * float(v) for v in picked) / len(picked)) / 32768.0


def pcm_loudness(data: bytes, rate: int = 16000, channels: int = 1,
                 window_ms: float = LOUDNESS_WINDOW_MS) -> float:
    """最响的一个 ``window_ms`` 窗的 RMS（0~1）。

    比整段平均更能回答「这段录音里到底有没有人声」：整段里只要有一小段在说话
    （哪怕只有 1 秒、声音还很小），这里就能看出来；整段平均会被静音稀释。
    """
    if not data:
        return 0.0
    frame_bytes = max(1, 2 * max(1, int(channels)))
    window_frames = max(1, int(int(rate) * window_ms / 1000.0))
    window_bytes = window_frames * frame_bytes
    usable = data[:len(data) - len(data) % frame_bytes]
    if not usable:
        return 0.0
    try:
        import numpy as np
        x = np.frombuffer(usable, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            x = x[:(x.size // channels) * channels].reshape(-1, channels)
        else:
            x = x.reshape(-1, 1)
        frames = x.shape[0]
        step = max(1, window_frames)
        best = 0.0
        for start in range(0, max(1, frames), step):
            piece = x[start:start + window_frames]
            if piece.size == 0:
                continue
            best = max(best, float(np.sqrt(float((piece * piece).mean()))))
        return best
    except Exception:                    # numpy 不在：整段平均兜底
        return pcm_rms(usable)


def overlaps_any(window: Clip, spans, max_ratio: float = 0.15) -> bool:
    """窗口里是否混进了**别人**的发言（重叠超过窗口长度的 ``max_ratio``）。

    试听要听「这个人的音色」，片段里混进另一个人的声音就分不清是谁了。逐字稿里
    每个人的语句时间都有 —— 挑窗口时避开别人的时间段，零成本。
    """
    total = window.seconds
    if total <= 0.0 or not spans:
        return False
    covered = 0.0
    for start, end in spans:
        try:
            lo = max(float(window.start), float(start))
            hi = min(float(window.end), float(end))
        except (TypeError, ValueError):
            continue
        if hi > lo:
            covered += hi - lo
    return covered > max_ratio * total


def candidate_windows(spans, max_seconds: float = CLIP_MAX_SECONDS,
                      join_gap: float = SPAN_JOIN_GAP) -> list[Clip]:
    """把某人的语句区间拼成若干候选窗口，按「最适合听音色」排序（最长优先）。

    ``spans`` 是 ``[(start, end), ...]``（同一说话人的语句时间戳，顺序不限）。
    先把相邻语句按 ``join_gap`` 拼成连续窗口（换气停顿不算断开），再按窗口长度
    从长到短排好 —— 调用方可以依次试：第一个太小声（录到静音区）就换下一个。
    """
    clean = sorted((float(s), float(e)) for s, e in spans if float(e) - float(s) > 0.0)
    if not clean:
        return []
    windows: list[list[float]] = []
    for start, end in clean:
        if windows and start - windows[-1][1] <= join_gap:
            windows[-1][1] = max(windows[-1][1], end)
        else:
            windows.append([start, end])
    clips: list[Clip] = []
    for start, end in windows:
        if end - start > max_seconds:
            end = start + max_seconds          # 从窗口开头截，避免切到句中
        clips.append(Clip(start=start, end=end))
    clips.sort(key=lambda c: c.seconds, reverse=True)
    return clips


def pick_window(spans, max_seconds: float = CLIP_MAX_SECONDS,
                join_gap: float = SPAN_JOIN_GAP) -> Clip | None:
    """从某人的语句区间里挑一段最适合听音色的（= 最长的那段候选项）。

    没有可用区间（空 / 全是零长度）→ None，调用方据此禁用试听按钮。
    """
    candidates = candidate_windows(spans, max_seconds, join_gap)
    return candidates[0] if candidates else None


def _scan_wav_header(path: Path) -> dict | None:
    """扫 WAV 头（不经过 ``wave`` 模块）：返回 rate / channels / bits / data_offset。

    为什么不用 ``wave.open``：录音写入用的是 libsndfile，它要到 ``close()`` 才把
    RIFF 与 data 的长度回填。**进程被硬杀**（段错误 / 断电 / 强杀进程）时来不及回填，
    头里就写着 ``data size = 0``、``RIFF size = 8`` —— ``wave.open`` 直接抛
    「fmt chunk and/or data chunk missing」，可后面几十 MB 音频其实完好
    （2026-12-15 那场崩溃的录音就是这样：复核发言人里没有试听按钮，
    因为 ``read_pcm`` 读不出来）。
    """
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
    except OSError:
        return None
    if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
        return None
    fmt_at = head.find(b"fmt ")
    if fmt_at < 0 or fmt_at + 24 > len(head):
        return None
    try:
        _tag, channels, rate, _bytes_per_sec, _align, bits = struct.unpack(
            "<HHIIHH", head[fmt_at + 8:fmt_at + 24])
    except struct.error:
        return None
    data_at = head.find(b"data")
    if data_at < 0:
        data_offset = fmt_at + 24          # 没有 data 块头：把 fmt 之后当裸 PCM
        declared = 0
    else:
        data_offset = data_at + 8
        try:
            declared = struct.unpack("<I", head[data_at + 4:data_at + 8])[0]
        except struct.error:
            declared = 0
    try:
        size = path.stat().st_size
    except OSError:
        return None
    return {"rate": int(rate), "channels": int(channels), "bits": int(bits),
            "data_offset": int(data_offset), "declared": int(declared), "size": int(size)}


def _header_is_broken(info: dict) -> bool:
    """头里的长度没回填 / 明显不对（声明 0 或比文件实际还大）。"""
    actual = info["size"] - info["data_offset"]
    return actual > 0 and (info["declared"] <= 0 or info["declared"] > actual + 64)


def _repair_wav_header(path: Path, info: dict) -> bool:
    """把没写完的 WAV 头补齐（RIFF 长度 + data 长度），**就地修**；返回是否修了。

    只是把「本来就在文件里的音频长度」写进了该写的两个字段，不动一个采样 ——
    修完 python ``wave`` / 其它播放器都能正常打开这个录音。
    """
    actual = info["size"] - info["data_offset"]
    if actual <= 0:
        return False
    try:
        with open(path, "r+b") as fh:
            fh.seek(4)
            fh.write(struct.pack("<I", min(0xFFFFFFFF, info["size"] - 8)))
            fh.seek(info["data_offset"] - 4)
            fh.write(struct.pack("<I", min(0xFFFFFFFF, actual)))
    except (OSError, struct.error) as e:
        logger.warning("修复 WAV 头失败（%s）：%s", e, path)
        return False
    logger.warning("录音 WAV 头没写完（上次进程被硬杀？），已就地补齐长度：%s", path)
    return True


def _read_pcm_raw(path: Path, info: dict, clip: Clip) -> PcmClip | None:
    """绕开 wave 模块直接按偏移读 PCM（头坏了也能读）。"""
    rate, channels, bits = info["rate"], info["channels"], info["bits"]
    if bits != 16 or rate <= 0 or channels <= 0:
        return None
    frame_bytes = 2 * channels
    total_frames = max(0, (info["size"] - info["data_offset"]) // frame_bytes)
    first = max(0, int(clip.start * rate))
    last = min(total_frames, int(clip.end * rate))
    if last <= first:
        return None
    try:
        with open(path, "rb") as fh:
            fh.seek(info["data_offset"] + first * frame_bytes)
            frames = fh.read((last - first) * frame_bytes)
    except OSError:
        return None
    if not frames:
        return None
    frames = frames[:len(frames) - len(frames) % frame_bytes]
    if not frames:
        return None
    return PcmClip(data=frames, rate=rate, channels=channels)


def read_pcm(src_wav: str | Path, clip: Clip) -> PcmClip | None:
    """把 ``clip`` 那段从 ``src_wav`` 读成内存里的 PCM（不写任何临时文件）。

    源文件不存在、不是 16bit PCM wav、或切片落在文件外 → None（调用方据此不显示
    试听按钮，而不是给一个点了没反应的按钮）。

    头没写完的录音（进程被硬杀过）会自动兜底：先就地补齐长度，补不上就直接按偏移读
    —— 音频明明是好的，只因为头里缺两个数字就把整场录音判成「不能试听」太冤。
    """
    src_path = Path(src_wav)
    if not src_path.is_file():
        return None
    try:
        with wave.open(str(src_path), "rb") as src:
            return _read_from_wave(src, clip)
    except (wave.Error, OSError, EOFError):
        pass
    info = _scan_wav_header(src_path)
    if info is None:
        return None
    if _header_is_broken(info) and _repair_wav_header(src_path, info):
        try:
            with wave.open(str(src_path), "rb") as src:
                return _read_from_wave(src, clip)
        except (wave.Error, OSError, EOFError):
            pass
    return _read_pcm_raw(src_path, info, clip)


def _read_from_wave(src, clip: Clip) -> PcmClip | None:
    """从已打开的 wave 文件读一段（16bit PCM 才要）。"""
    rate = src.getframerate()
    channels = src.getnchannels()
    width = src.getsampwidth()
    if width != 2 or rate <= 0:               # 只处理 16bit PCM（会议录音就是这个）
        return None
    total = src.getnframes()
    first = max(0, int(clip.start * rate))
    last = min(total, int(clip.end * rate))
    if last <= first:
        return None
    src.setpos(first)
    frames = src.readframes(last - first)
    if not frames:
        return None
    return PcmClip(data=frames, rate=rate, channels=channels)


# 分轨文件名后缀（与混音 wav 同目录同名）：rec_x.wav → rec_x.loopback.wav / rec_x.mic.wav
SIDE_TRACK_SUFFIXES = (("loopback", ".loopback.wav"), ("mic", ".mic.wav"))
# 两路响度差多少倍才算「这一路明显是这个人在说」（2.0 ≈ 6 dB）
TRACK_DOMINANCE = 2.0


def find_tracks(src_wav: str | Path) -> dict[str, Path]:
    """找混音 wav 旁边的分轨（``rec_x.wav`` → ``rec_x.loopback.wav`` / ``rec_x.mic.wav``）。

    老录音没有分轨（只有混音）→ 返回空 dict，调用方照旧用混音（会有回声，见下）。
    """
    if not src_wav:
        return {}
    path = Path(src_wav)
    out: dict[str, Path] = {}
    for label, suffix in SIDE_TRACK_SUFFIXES:
        try:
            cand = path.with_suffix(suffix)
        except ValueError:                    # 奇怪的路径（无后缀等）
            continue
        if cand.is_file():
            out[label] = cand
    return out


def pick_clean_pcm(tracks: dict[str, Path], clip: Clip,
                   dominance: float = TRACK_DOMINANCE) -> PcmClip | None:
    """给一段窗口，从分轨里挑**这个说话人真正所在的那一路**（干净、没回声）。

    为什么要挑：录音默认把「系统声音（远端）+ 麦克风（现场）」相加成混音。麦克风
    会把它自己扬声器里放的远端声音又录一遍（延迟 30~40ms）→ 听感上是回声、像两个
    人在说；现场多人时同一个片段里还会混进别人的声音 —— 听着就没法确认是谁。
    分轨里这两路本来就是分开的：远端说话人的声音只在 loopback 那路（响、干净），
    现场说话人只在 mic 那路（AGC 后同样响）。所以按响度挑那一路即可。

    ``dominance``：最响那路要比第二响的那路至少响这么多倍才算「就是这个人」
    （两路差不多响 = 同时有人说话/回声太近）→ 返回 None，调用方换下一个窗口。
    """
    if not tracks:
        return None
    measured: list[tuple[float, PcmClip]] = []
    for _label, path in tracks.items():
        pcm = read_pcm(path, clip)
        if pcm is None or pcm.seconds <= 0.0:
            continue
        measured.append((pcm.loudness, pcm))
    if not measured:
        return None
    measured.sort(key=lambda item: item[0], reverse=True)
    best_loudness, best = measured[0]
    if best_loudness < SILENCE_RMS:           # 哪一路都听不见
        return None
    if len(measured) > 1:
        second = measured[1][0]
        if second > 0 and best_loudness < dominance * second:
            return None                       # 两路都在响：这个窗口不干净，换一段
    return best


def _load_winsound():
    """备用后端：标准库 ``winsound``（winmm，Windows 自带）。

    先看 ``sys.modules``（测试可以注入替身 / 用 None 模拟缺失），再按平台 import。
    """
    mod = sys.modules.get("winsound")
    if mod is not None:
        return mod
    if sys.platform != "win32":
        return None
    try:
        import winsound
    except Exception:
        return None
    return winsound


class _Stream:
    """一代输出流：自己的线程 + 自己的信号（绝不与下一代共用）。"""

    __slots__ = ("gen", "rate", "channels", "thread", "stop", "wake", "ready", "ok",
                 "device")

    def __init__(self, gen: int, rate: int, channels: int) -> None:
        self.gen = gen
        self.rate = rate
        self.channels = channels
        self.thread: threading.Thread | None = None
        self.stop = threading.Event()        # 让这一代线程收摊（一次性，不会再清）
        self.wake = threading.Event()        # 点击时叫醒空闲线程
        self.ready = threading.Event()       # 设备开好（或失败）时置位
        self.ok = False
        self.device = ""

    def alive(self) -> bool:
        thread = self.thread
        return bool(thread is not None and thread.is_alive())


class ClipPlayer:
    """试听播放器：预载切片 → 点谁播谁；**出不了声一定说出来**。

    用法（面板打开 → 预载 → 点谁播谁）::

        player.prepare({"SPEAKER_00": pcm, "SPEAKER_01": pcm})
        player.play("SPEAKER_00")         # 立即返回；播不成返回 False + last_error
        state = player.poll()             # 界面每 ~200ms 轮询：playing/done/error/idle
        player.stop()                     # 停播（主路流保持常开，再点还是即时）
        player.close()                    # 面板关掉：放掉音频设备 + 删临时 wav

    两条路：主路 soundcard 常开输出流（点击即出声），备用路 winsound（临时 wav +
    PlaySound）。主路开不起来、卡住、或播到一半挂掉 → 自动切备用路并写日志；两条
    都不行 → ``play()``/``poll()`` 明确报错，绝不静默。
    """

    def __init__(self, block_ms: float = BLOCK_MS,
                 progress_timeout: float = PROGRESS_TIMEOUT,
                 stall_timeout: float = STALL_TIMEOUT,
                 ready_timeout: float = READY_TIMEOUT,
                 prefer_fallback: bool = False) -> None:
        self._block_ms = max(5.0, float(block_ms))
        self._progress_timeout = max(0.05, float(progress_timeout))
        self._stall_timeout = max(0.05, float(stall_timeout))
        self._ready_timeout = max(0.05, float(ready_timeout))
        self._prefer_fallback = bool(prefer_fallback)
        self._lock = threading.RLock()
        self._clips: dict[str, PcmClip] = {}
        # --- 本次播放的状态（token 一变，旧的回写一律作废）---
        self._token = 0                          # 每次 play/stop 自增
        self._active_key = ""
        self._active: PcmClip | None = None
        self._pos = 0                            # 已送出的字节数
        self._playing = False
        self._mode = ""                          # "" / "stream" / "winsound"
        self._frames_sent = 0                    # 主路真正写给设备的字节数
        self._last_progress = 0.0
        self._started_at = 0.0
        self._ended = False                      # 本次播放正常播完
        self._failure = ""                       # 本次播放没成的原因
        self._fallback_duration = 0.0
        self._fallback_done = False              # 本次播放已经试过备用路（别反复重试）
        # --- 主路 ---
        self._gen = 0
        self._stream: _Stream | None = None
        self._zombies: list[threading.Thread] = []
        self._dead = False                       # 主路这次会话不可用（开不起/卡死/挂了）
        self.device_name = ""
        # --- 备用路 ---
        self._temp_files: list[Path] = []
        self.last_error = ""
        self.backend = ""                        # 当前实际在用的后端名
        self.fallback_reason = ""                # 主路为什么换成了备用路（留痕/排查）

    # ---------------------------------------------------------------- 对外
    def prepare(self, clips: dict[str, PcmClip]) -> None:
        """预载切片并**在后台**把主路输出流开好（不阻塞面板打开）。

        开设备要 0.3~0.5 秒（冷启动更久），所以这里不等；由界面上的 ``ensure_ready()``
        过一小会儿确认它到底开没开起来（开不起来就写日志、改用备用路）。
        """
        self.stop()
        with self._lock:
            self._clips = {str(k): v for k, v in dict(clips or {}).items()}
            self._dead = bool(self._prefer_fallback)   # 每开一次面板都重试主路
            self.fallback_reason = ""
            self.last_error = ""
            first = next(iter(self._clips.values()), None)
        if first is None:
            return
        if self._open_stream(first.rate, first.channels, wait=False):
            self.backend = "soundcard"
            logger.info("试听预载 %d 段切片，开始打开主路输出流（%s Hz x %s 声道）",
                        len(self._clips), first.rate, first.channels)
        else:
            self.backend = "winsound"
            logger.warning("试听主路不可用（%s）→ 改用备用播放器 winsound",
                           self.last_error or "强制走备用路")

    def ensure_ready(self, timeout: float = 0.0) -> bool:
        """主路输出流准备好了吗？``timeout>0`` 时等它一会儿（开设备要几百毫秒）。

        起不来就当场标死主路、写日志、把后端切到备用路 —— 这样用户第一次点下去
        走的就是能出声的那条。返回「现在点下去能不能出声」。
        """
        if self._dead:                      # 主路已经判死：能出声的就只剩备用路
            available = _load_winsound() is not None
            if available:
                self.backend = "winsound"
            return available
        with self._lock:
            stream = self._stream
        if stream is None:
            return False
        if timeout > 0 and not stream.ready.is_set():
            stream.ready.wait(timeout)
        if stream.ok and stream.alive():
            self.backend = "soundcard"
            logger.info("试听播放器就绪：主路 soundcard（设备=%s）",
                        stream.device or self.device_name or "?")
            return True
        with self._lock:
            self._dead = True
        if not self.last_error:
            self.last_error = f"输出设备 {timeout or 0:.1f} 秒内没就绪"
        self._teardown_stream(join_timeout=0.0)
        self.backend = "winsound"
        logger.error("试听主路不可用（%s）→ 改用备用播放器 winsound", self.last_error)
        return _load_winsound() is not None

    def play(self, key: str) -> bool:
        """播放 ``key`` 对应的切片（异步，立即返回）。播不成返回 False + last_error。"""
        key = str(key)
        self.stop()                              # 一次只播一段；也让旧的在途块作废
        with self._lock:
            clip = self._clips.get(key)
        if clip is None:
            self._reject("这段录音没有载入（本场没有可用音频？）")
            return False
        if clip.seconds <= 0.0:
            self._reject("这段录音长度是 0（切片区间不对）")
            return False
        if not clip.audible:
            # 数据在、声压几乎为 0：放出来就是安静，不如直接说
            self._reject(f"这段录音几乎没有声音（响度 {clip.loudness:.4f}，"
                         f"可能录错了设备）—— 换一段或检查录音设备")
            logger.warning("试听拒绝播放：%s 响度过低（loudness=%.4f）", key, clip.loudness)
            return False
        self.last_error = ""
        if not self._dead and self._open_stream(clip.rate, clip.channels, wait=True):
            now = time.monotonic()
            with self._lock:
                self._token += 1
                self._active_key = key
                self._active = clip
                self._pos = 0
                self._playing = True
                self._mode = "stream"
                self._frames_sent = 0
                self._last_progress = now
                self._started_at = now
                self._ended = False
                self._failure = ""
                self._fallback_duration = 0.0
                self._fallback_done = False
                stream = self._stream
            if stream is not None:
                stream.wake.set()                # 空闲线程在睡：立刻叫醒它去写这一段
            logger.info("试听开始：%s %.1f 秒（响度=%.3f）路=soundcard 设备=%s",
                        key, clip.seconds, clip.loudness, self.device_name or "?")
            return True
        return self._play_fallback(key, clip, why=self.last_error or "主路不可用")

    def poll(self) -> str:
        """界面每 ~200ms 调一次：返回 ``idle`` / ``playing`` / ``done`` / ``error``。

        同时充当看门狗 —— 主路点了之后不消费（一个采样都没送出去 / 送了一半卡住）
        就判定流死了；主路中途挂掉也一样：**只要这次播放还没走过备用路，就自动切过去
        把这一段重播出来**。两条路都不行才返回 ``error``（原因写在 ``last_error``）。
        **绝不会把「根本没播」判成 ``done``。**
        """
        now = time.monotonic()
        self._reap_zombies()
        with self._lock:
            playing, mode = self._playing, self._mode
            started, sent = self._started_at, self._frames_sent
            last, ended, failure = self._last_progress, self._ended, self._failure
            key, clip = self._active_key, self._active
            duration = self._fallback_duration
        if playing and mode == "winsound":
            # winsound 是异步的、查不到状态：只能按片长推算（SND_ASYNC 在极少数情况下
            # 也可能不出声，这条路的保底是「窗口里真的响过一次」由 selftest 保证）
            if duration > 0 and now - started >= duration:
                with self._lock:
                    self._playing = False
                    self._ended = True
                return "done"
            return "playing"
        if playing and mode == "stream":
            stalled = ((sent == 0 and now - started > self._progress_timeout)
                       or (sent > 0 and now - last > self._stall_timeout))
            if not stalled:
                return "playing"
            why = ("输出流卡住了（设备开着却不消费数据）" if sent
                   else f"点了 {self._progress_timeout:.1f} 秒还没送出一个采样")
            logger.error("试听主路失败：%s（设备=%s，已送 %d 字节，%s）",
                         why, self.device_name or "?", sent, key or "-")
            with self._lock:
                self._dead = True
                self._playing = False
                self._failure = why
                self._active = None              # 别让卡住的线程接着往下播
                self._pos = 0
                self._mode = ""
            self.last_error = why
            self._teardown_stream(join_timeout=0.0)   # 卡死的线程交给 zombies，别卡界面
            if clip is not None and self._play_fallback(key, clip, why):
                return "playing"
            return "error"
        if failure:
            # 主路中途挂了（设备被拔 / 被独占 / 驱动异常）：这次还没走过备用路就换过去，
            # 用户点的是「听一下」，不是「看报错」
            if mode == "stream":
                # 死流先摘掉：否则它的 finally 晚一步跑，会把备用路的播放状态清掉
                self._teardown_stream(join_timeout=0.0)
            if clip is not None and not self._fallback_done \
                    and self._play_fallback(key, clip, failure):
                return "playing"
            return "error"
        if ended:
            return "done"
        return "idle"

    def stop(self) -> None:
        """停播（主路流不关：再点还是即时出声；备用路要把 winsound 停掉）。"""
        with self._lock:
            self._token += 1                     # 在途的旧块回写作废
            was_winsound = self._mode == "winsound"
            self._active_key = ""
            self._active = None
            self._pos = 0
            self._playing = False
            self._mode = ""
            self._frames_sent = 0
            self._ended = False
            self._failure = ""
            self._fallback_duration = 0.0
            self._fallback_done = False
        if was_winsound:
            ws = _load_winsound()
            if ws is None:
                return
            try:
                ws.PlaySound(None, 0)            # None = 立刻停
            except Exception as e:               # 停不下来也得留痕（声音可能还在响）
                logger.warning("试听备用路停播失败：%s", e)

    def close(self) -> None:
        """放掉音频设备与播放线程、删掉备用路的临时 wav（面板关闭 / 退出时调用，幂等）。"""
        self.stop()
        self._teardown_stream(join_timeout=0.5)
        self._cleanup_temp()

    def is_playing(self) -> bool:
        with self._lock:
            if (self._playing and self._mode == "winsound"
                    and self._fallback_duration > 0
                    and time.monotonic() - self._started_at >= self._fallback_duration):
                self._playing = False
                self._ended = True
            return self._playing

    @property
    def is_ready(self) -> bool:
        """现在点下去能不能出声（主路流活着，或备用路可用）。"""
        with self._lock:
            if self._dead:
                return _load_winsound() is not None
            stream = self._stream
        return bool(stream is not None and stream.ok and stream.alive())

    # ---------------------------------------------------------------- 主路
    def _open_stream(self, rate: int, channels: int, wait: bool = False) -> bool:
        """确保主路常开输出流在跑；``wait=True`` 等它真的就绪（起不来就返回 False）。

        每次开流都是一代新流（``gen`` 自增 + 自带事件），上一代即使卡死也有自己的
        ``stop`` 事件，不会被这一代清掉后「复活」。
        """
        fmt = (int(rate), int(channels))
        with self._lock:
            if self._dead:                       # 这次会话已经判定主路不可用
                return False
            stream = self._stream
            if (stream is not None and stream.alive()
                    and (stream.rate, stream.channels) == fmt):
                # 已经有一代在开（或已开好）：等它，不另起一代
                reuse = stream
            else:
                reuse = None
        if reuse is None:
            self._teardown_stream(join_timeout=0.0 if wait else 0.1)
            with self._lock:
                if self._dead:
                    return False
                self._gen += 1
                stream = _Stream(self._gen, fmt[0], fmt[1])
                stream.thread = threading.Thread(target=self._run, args=(stream,),
                                                 name=f"clip-player-{stream.gen}",
                                                 daemon=True)
                self._stream = stream
                self.last_error = ""             # 上一次的失败别拖累这一次
                stream.thread.start()
            reuse = stream
        if not wait:
            return True
        if not reuse.ready.is_set():
            reuse.ready.wait(self._ready_timeout)
        if reuse.ok and reuse.alive():
            return True
        # 起不来：记下原因、标死主路（这次会话别再试），让调用方走备用路
        with self._lock:
            self._dead = True
        self._teardown_stream(join_timeout=0.0)
        if not self.last_error:
            self.last_error = f"输出设备 {self._ready_timeout:.1f} 秒内没就绪"
        return False

    def _teardown_stream(self, join_timeout: float = 1.5) -> None:
        """关掉主路输出流（幂等）：先置 stop 事件，收不掉的线程进 zombies。"""
        with self._lock:
            stream, self._stream = self._stream, None
        if stream is None:
            return
        stream.stop.set()
        stream.wake.set()
        stream.ok = False
        thread = stream.thread
        if thread is not None and thread is not threading.current_thread():
            if join_timeout > 0:
                thread.join(timeout=join_timeout)
            if thread.is_alive():
                with self._lock:
                    self._zombies.append(thread)
                    if len(self._zombies) > 8:    # 别无限攒（老僵尸多半已经没了）
                        self._zombies = [t for t in self._zombies if t.is_alive()][-8:]

    def _reap_zombies(self) -> None:
        """清掉已经结束的僵尸线程引用（只查状态，不等待）。"""
        with self._lock:
            if self._zombies:
                self._zombies = [t for t in self._zombies if t.is_alive()]

    def _take_block(self, block_frames: int,
                    gen: int) -> tuple[bytes | None, bool, int]:
        """取下一块要播的 PCM。

        返回 ``(chunk, is_last, token)``：没有在播 → ``None``（线程据此空闲等待）；
        ``is_last=True`` 表示这是最后一块；``token`` 是这一块的归属 —— 线程回写状态
        前要核对 token，否则会把上一次播放的状态写到下一次头上。
        """
        with self._lock:
            if self._gen != gen:                 # 这一代流已经作废
                return None, False, -1
            clip, pos = self._active, self._pos
            if clip is None:
                return None, False, self._token
            frame_bytes = 2 * max(1, clip.channels)
            chunk = clip.data[pos:pos + block_frames * frame_bytes]
            chunk = chunk[:len(chunk) - len(chunk) % frame_bytes]   # 对齐到采样帧
            if not chunk:
                self._active = None
                self._pos = 0
                return None, False, self._token
            self._pos = pos + len(chunk)
            is_last = self._pos >= len(clip.data)
            return chunk, is_last, self._token

    def _run(self, stream: _Stream) -> None:
        """主路播放线程：设备开一次，之后一直喂数据（没在播就不写任何东西）。"""
        gen, rate, channels = stream.gen, stream.rate, stream.channels
        try:
            import numpy as np
            import soundcard as sc
        except Exception as e:                       # 依赖缺失：明确报错，别静默
            self._fail(gen, f"播放器不可用：{e}")
            stream.ready.set()
            return
        block_frames = max(64, int(rate * self._block_ms / 1000.0))
        try:
            speaker = sc.default_speaker()
            if speaker is None:
                raise RuntimeError("系统没有返回默认扬声器")
            device = str(getattr(speaker, "name", "") or speaker)
            stream.device = device
            with self._lock:
                if self._stream is stream:
                    self.device_name = device
            with speaker.player(samplerate=rate, channels=channels,
                                blocksize=block_frames) as player:
                stream.ok = True
                stream.ready.set()                   # 设备真开了：之后点击就能出声
                while not stream.stop.is_set():
                    chunk, is_last, token = self._take_block(block_frames, gen)
                    if chunk is None:
                        # 空闲时**不写**任何数据：WASAPI 的缓冲空着，点击那一刻这段
                        # PCM 才能立刻写进去。若一直喂静音把缓冲灌满，点击后得先等
                        # 缓冲里那一段静音放完（实测多出 60~80ms）。设备本身不关
                        # （Start 过就一直活着），所以不用喂数据保活。
                        stream.wake.wait(0.05)
                        stream.wake.clear()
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
                    player.play(data)                # 卡在这里 = 设备不消费 → poll() 判定
                    with self._lock:
                        if token != self._token:     # 这块属于上一次播放：作废
                            continue
                        self._frames_sent += len(chunk)
                        self._last_progress = time.monotonic()
                        if is_last:                  # 最后一块真送出去了才算播完
                            self._active = None
                            self._pos = 0
                            self._playing = False
                            self._ended = True
        except Exception as e:                       # 没有输出设备 / 设备被独占 / 中途掉了
            self._fail(gen, f"播放器打不开（没有可用扬声器？）：{e}")
        finally:
            stream.ok = False
            stream.ready.set()                       # 别让等就绪的调用方白等满超时
            with self._lock:
                if self._stream is stream:           # 只有「还是当前那代」才动共享状态
                    self._stream = None
                    # 只有这次播放还停在主路才收 _playing：已经切到备用路（winsound）
                    # 的那次播放正响着，不能被晚一步跑完的这条线程清掉
                    if not self._ended and self._mode == "stream":
                        self._playing = False

    def _reject(self, msg: str) -> None:
        """拒绝播放（切片没载入 / 长度 0 / 静音）：原因写进 last_error，poll() 报 error。"""
        with self._lock:
            self._failure = msg
            self._playing = False
            self._ended = False
            self._mode = ""
            self._active = None
            self._active_key = ""
        self.last_error = msg

    def _fail(self, gen: int, msg: str) -> None:
        """主路失败：记原因（界面要显示）+ 写日志 + 把这次会话主路标死。

        旧一代（已被换掉的流）报错就忽略 —— 否则僵尸线程一句话就能把新流的状态
        和界面提示搅乱。
        """
        with self._lock:
            stream = self._stream
            current = stream is not None and stream.gen == gen
            if current:
                self._dead = True
                self._playing = False
                self._failure = msg
        if not current:
            logger.warning("试听旧输出流报错（已被换掉，忽略）：%s", msg)
            return
        self.last_error = msg
        logger.error("试听主路失败：%s（设备=%s）", msg, self.device_name or "?")

    # ------------------------------------------------------------ 备用路
    def _play_fallback(self, key: str, clip: PcmClip, why: str = "") -> bool:
        """备用路：写一个临时 wav 交给 winsound（标准库 winmm，不碰 soundcard）。"""
        with self._lock:
            if self._fallback_done:              # 同一次播放只降级一次（别反复重试）
                return False
            self._fallback_done = True
        ws = _load_winsound()
        if ws is None:
            self._fallback_failed(f"{why}；备用播放器也不可用（系统没有 winsound）")
            return False
        try:
            path = self._write_temp_wav(clip)
            ws.PlaySound(str(path), ws.SND_FILENAME | ws.SND_ASYNC | ws.SND_NODEFAULT)
        except Exception as e:
            self._fallback_failed(f"{why}；备用播放器也失败：{e}")
            return False
        now = time.monotonic()
        with self._lock:
            self._token += 1
            self._active_key = key
            self._active = None                  # 备用路不需要自己送数据
            self._playing = True
            self._mode = "winsound"
            self._ended = False
            self._failure = ""
            self._started_at = now
            self._fallback_duration = clip.seconds
        self.backend = "winsound"
        self.fallback_reason = why or "主路不可用"
        self.last_error = ""                     # 声音已经出来了，别把换道原因当错误挂着
        logger.info("试听开始：%s %.1f 秒（响度=%.3f）路=winsound（%s）",
                    key, clip.seconds, clip.loudness, self.fallback_reason)
        return True

    def _fallback_failed(self, msg: str) -> None:
        with self._lock:
            self._failure = msg
            self._playing = False
            self._ended = False
            self._mode = ""
        self.last_error = msg
        logger.error("试听两条路都不可用：%s", msg)

    def _temp_dir(self) -> Path:
        return Path(tempfile.gettempdir()) / "meeting_bot_audition"

    def _write_temp_wav(self, clip: PcmClip) -> Path:
        """把切片写成临时 wav（只有备用路用；每次都换新文件名，关闭面板全删）。"""
        self._cleanup_temp()                     # 上一次的临时文件先删（winsound 已停）
        directory = self._temp_dir()
        directory.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix="audition-", suffix=".wav", dir=str(directory))
        target = Path(name)
        try:
            with open(fd, "wb") as fh, wave.open(fh, "wb") as w:
                w.setnchannels(clip.channels)
                w.setsampwidth(2)
                w.setframerate(clip.rate)
                w.writeframes(clip.data)
        except Exception:
            try:
                target.unlink()
            except OSError:
                pass
            raise
        with self._lock:
            self._temp_files.append(target)
        return target

    def _cleanup_temp(self) -> None:
        with self._lock:
            paths, self._temp_files = list(self._temp_files), []
        leftovers: list[Path] = []
        for path in paths:
            try:
                path.unlink()
            except OSError as e:                 # 还被 winmm 攥着：留着下次再试
                leftovers.append(path)
                logger.warning("试听临时文件删不掉（%s）：%s", e, path)
        if leftovers:
            with self._lock:
                self._temp_files.extend(leftovers)
