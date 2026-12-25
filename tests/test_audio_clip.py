# -*- coding: utf-8 -*-
"""试听切片：挑窗口 / 读进内存 / 点击即播（不依赖 Qt、不碰真声卡、不跑模型）。"""
import logging
import math
import struct
import sys
import threading
import time
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from meeting_bot.audio_clip import (CLIP_MAX_SECONDS, SILENCE_RMS, Clip, ClipPlayer,
                                    PcmClip, candidate_windows, pcm_loudness, pcm_rms,
                                    pick_window, read_pcm)


def _write_wav(path, seconds: float = 10.0, rate: int = 16000, channels: int = 1):
    """写一段 16bit PCM 正弦波（会议录音就是 16k 单声道 16bit）。"""
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        data = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / rate)))
                        for i in range(frames))
        w.writeframes(data)
    return path


def _frames(path) -> tuple[int, int]:
    with wave.open(str(path), "rb") as w:
        return w.getnframes(), w.getframerate()


# ---------------------------------------------------------------------------
# pick_window：挑一段适合听音色的
# ---------------------------------------------------------------------------

def test_pick_window_prefers_longest_run():
    """相邻语句间隔 ≤1s 视为同一段：应挑最长的连续窗口（一次能听清更多）。"""
    spans = [(0.0, 1.0), (1.2, 3.0),          # 拼成 0.0~3.0 → 3.0s
             (10.0, 14.5),                     # 单独 4.5s  ← 最长
             (30.0, 31.0)]
    clip = pick_window(spans)
    assert clip == Clip(start=10.0, end=14.5)
    assert clip.seconds == pytest.approx(4.5)


def test_pick_window_caps_long_window_from_its_start():
    """超长窗口从开头截（切到句中会听不出是谁）。"""
    clip = pick_window([(100.0, 200.0)], max_seconds=CLIP_MAX_SECONDS)
    assert clip == Clip(start=100.0, end=100.0 + CLIP_MAX_SECONDS)


def test_pick_window_returns_none_without_usable_spans():
    assert pick_window([]) is None
    assert pick_window([(5.0, 5.0)]) is None      # 零长度
    assert pick_window([(9.0, 3.0)]) is None      # 反向（脏数据）
    assert pick_window(None or []) is None


def test_pick_window_keeps_short_clip_as_is():
    """只有一句很短的话（"嗯""好的"）也照切，不因为短就返回 None。"""
    clip = pick_window([(2.0, 3.1)])
    assert clip == Clip(start=2.0, end=3.1)


def test_pick_window_handles_unsorted_and_overlapping_spans():
    """乱序 + 重叠（两人抢话时时间戳会重叠）：先排序，重叠段拼成一个窗口。"""
    spans = [(10.0, 12.0), (0.0, 1.0), (11.5, 20.0)]
    clip = pick_window(spans)
    # 排序后 (0,1) 独立；(10,12) 与 (11.5,20) 重叠 → 拼成 10~20，截到 6 秒
    assert clip == Clip(start=10.0, end=16.0)


def test_candidate_windows_lists_all_sorted_by_length():
    """候选窗口按长度从长到短排：最长那段太小声时可以换下一个。"""
    spans = [(0.0, 1.0), (30.0, 33.0), (60.0, 66.0), (100.0, 102.0)]
    cands = candidate_windows(spans)
    assert [c.seconds for c in cands] == [6.0, 3.0, 2.0, 1.0]
    assert cands[1] == Clip(start=30.0, end=33.0)
    assert candidate_windows([]) == []


# ---------------------------------------------------------------------------
# 音量：静音录不到声音的片段，就别给用户一个点了没声音的按钮
# ---------------------------------------------------------------------------

def test_pcm_rms_reports_silence_and_speech_levels():
    assert pcm_rms(b"") == 0.0
    assert pcm_rms(struct.pack("<h", 0) * 1000) == 0.0
    loud = _dc_pcm(level=0x2000, frames=1000).data
    assert pcm_rms(loud) == pytest.approx(0x2000 / 32768, rel=0.02)
    assert SILENCE_RMS < pcm_rms(loud)


def test_loudness_keeps_short_quiet_speech_audible():
    """6 秒里只有 0.5 秒小声说话：整段平均会被静音稀释，响度（最响的 100ms 窗）不会。

    否则真实会议里「小声 + 话少」的那位会被判成「没有声音」，试听按钮直接消失。
    """
    rate = 16000
    silence = struct.pack("<h", 0) * int(rate * 5.6)
    quiet = b"".join(struct.pack("<h", int(300 * math.sin(2 * math.pi * 220 * i / rate)))
                     for i in range(int(rate * 0.4)))          # 振幅 300/32768 ≈ 0.009
    data = silence + quiet
    assert pcm_rms(data) < SILENCE_RMS            # 整段平均：被静音稀释到阈值以下
    assert pcm_loudness(data, rate) > SILENCE_RMS  # 最响的窗：确实是有人在说话
    clip = PcmClip(data=data, rate=rate)
    assert clip.audible is True
    # 双声道也按帧对齐算，不能算成噪声
    stereo = struct.pack("<h", 0) * int(rate * 2) * 2
    assert pcm_loudness(stereo, rate, channels=2) == 0.0


# ---------------------------------------------------------------------------
# read_pcm：读进内存（不写临时文件）
# ---------------------------------------------------------------------------

def test_read_pcm_extracts_requested_seconds(tmp_path):
    src = _write_wav(tmp_path / "meeting.wav", seconds=10.0)
    pcm = read_pcm(src, Clip(start=4.0, end=6.0))
    assert isinstance(pcm, PcmClip)
    assert pcm.rate == 16000 and pcm.channels == 1
    assert pcm.seconds == pytest.approx(2.0, abs=0.01)      # 2 秒
    assert len(pcm.data) == pytest.approx(2.0 * 16000 * 2, abs=32)


def test_read_pcm_clamps_to_file_end(tmp_path):
    """切片越界（用户标记的时间戳比文件长）→ 截到文件尾，不抛异常。"""
    src = _write_wav(tmp_path / "meeting.wav", seconds=3.0)
    pcm = read_pcm(src, Clip(start=2.0, end=999.0))
    assert pcm is not None
    assert pcm.seconds == pytest.approx(1.0, abs=0.01)


def test_read_pcm_rejects_missing_or_short_file(tmp_path):
    assert read_pcm(tmp_path / "nope.wav", Clip(0.0, 1.0)) is None
    src = _write_wav(tmp_path / "meeting.wav", seconds=2.0)
    assert read_pcm(src, Clip(start=1.9, end=5.0)) is not None
    # 完全落在文件外（start 超过总长）→ None
    assert read_pcm(src, Clip(start=50.0, end=51.0)) is None


def test_read_pcm_preserves_channels(tmp_path):
    """双声道录音也要按原样读（声道数搞错会让声音变调）。"""
    src = _write_wav(tmp_path / "stereo.wav", seconds=4.0, channels=2)
    pcm = read_pcm(src, Clip(1.0, 2.0))
    assert pcm is not None and pcm.channels == 2
    assert pcm.seconds == pytest.approx(1.0, abs=0.01)


def test_read_pcm_rejects_non_pcm_wav(tmp_path):
    """不是 16bit PCM（比如浮点 wav）就明确拒绝，返回 None 让界面别显示按钮。"""
    bad = tmp_path / "float.wav"
    bad.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    assert read_pcm(bad, Clip(0.0, 1.0)) is None


def test_read_pcm_writes_no_file(tmp_path):
    """切片只在内存里：不写临时文件（上一版会在磁盘上堆 .audition-*.wav）。"""
    src = _write_wav(tmp_path / "meeting.wav", seconds=5.0)
    before = {p.name for p in tmp_path.iterdir()}
    assert read_pcm(src, Clip(1.0, 3.0)) is not None
    assert {p.name for p in tmp_path.iterdir()} == before


# ---------------------------------------------------------------------------
# ClipPlayer：预载 + 点击即播（用假 soundcard，绝不碰真声卡）
# ---------------------------------------------------------------------------

class _FakeSink:
    """假的 soundcard 输出流：把收到的每一块记下来（float32 ndarray）。"""

    def __init__(self, log, gate=None):
        self._log = log
        self._gate = gate

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def play(self, data):
        if self._gate is not None:            # 卡住设备，模拟「还在放」的状态
            self._gate.wait(3.0)
        self._log.append(np.array(data, dtype=np.float32))


def _fake_soundcard(monkeypatch, log, gate=None):
    class _Speaker:
        def player(self, samplerate=None, channels=None, blocksize=None):
            return _FakeSink(log, gate)

    fake = types.SimpleNamespace(default_speaker=lambda: _Speaker())
    monkeypatch.setitem(sys.modules, "soundcard", fake)


class _FakeWinsound:
    """假的 winsound（备用路）：记下每次 PlaySound 的参数，不真出声。"""

    SND_FILENAME = 0x20000
    SND_ASYNC = 0x0001
    SND_NODEFAULT = 0x0002

    def __init__(self):
        self.calls: list[tuple] = []

    def PlaySound(self, sound, flags):
        self.calls.append((sound, flags))

    def played_files(self) -> list[str]:
        return [s for s, _ in self.calls if s]

    @property
    def stopped(self) -> bool:
        return any(s is None for s, _ in self.calls)


def _wait(predicate, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def _dc_pcm(level: int = 0x1000, frames: int = 1600) -> PcmClip:
    """造一段**够大声**的方波 PCM（level 是峰值，0 即静音）。

    测试只关心「送出去的样本对不对」；但播放器会拒绝近乎无声的片段（真实用户
    点了也听不到），所以默认给一个正常语音级别的音量。
    """
    half = frames // 2
    samples = [level] * half + [-level] * (frames - half)
    return PcmClip(data=struct.pack(f"<{len(samples)}h", *samples), rate=16000)


def test_player_plays_prepared_clip_and_reports_playing(monkeypatch):
    """预载后点击：PCM 立刻从流里出去（不用开设备、不用解码、不用落盘）。"""
    log = []
    gate = threading.Event()
    _fake_soundcard(monkeypatch, log, gate=gate)
    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(frames=1600)})          # 0.1 秒
    assert player.is_playing() is False
    assert player.play("A") is True
    assert player.is_playing() is True                   # 设备被 gate 卡着：确实在播
    assert player.poll() == "playing"
    gate.set()
    assert _wait(lambda: not player.is_playing())        # 播完自己停
    assert _wait(lambda: player.poll() == "done")        # 而且报的是「播完」，不是别的
    player.close()
    sent = np.abs(np.concatenate(log))
    assert sent.size >= 1600                             # 一整段都送出去了
    assert sent.max() == pytest.approx(0x1000 / 32768, rel=0.01)
    assert (sent > 0).sum() >= 1600                      # 一个样本都没丢


def test_player_keeps_stream_open_but_silent_while_idle(monkeypatch):
    """没点击时不往设备里写东西：缓冲留空，点击那一刻数据才进得去（延迟 100ms→10ms）。

    设备本身是开着的（线程活着），所以点击也不用等开设备。
    """
    log = []
    _fake_soundcard(monkeypatch, log)
    player = ClipPlayer()
    player.prepare({"A": _dc_pcm()})
    assert _wait(lambda: player.is_ready)                # 流已经开好
    time.sleep(0.1)
    assert log == []                                     # 空闲时一个采样都没写
    player.play("A")
    assert _wait(lambda: log)                            # 点击后立刻有数据出去
    player.close()
    assert not player.is_ready                           # 关掉就真把设备还回去


def test_player_switches_clip_on_second_click(monkeypatch):
    """一次只播一段：再点另一位就直接切过去（不用等上一段播完）。"""
    log = []
    _fake_soundcard(monkeypatch, log)
    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(level=0x1000, frames=8000),
                    "B": _dc_pcm(level=0x2000, frames=8000)})
    player.play("A")
    time.sleep(0.05)
    player.play("B")
    assert _wait(lambda: log and np.abs(np.concatenate(log)).max() >= 0x1F00 / 32768)
    player.close()
    played = np.abs(np.concatenate(log))
    assert played.max() == pytest.approx(0x2000 / 32768, rel=0.01)   # 最后播的是 B


def test_player_reopens_stream_after_close(monkeypatch):
    """流被关过（面板关了再开）再点：重开流并照常播，不能因为重开把这次点击丢掉。"""
    log = []
    _fake_soundcard(monkeypatch, log)
    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(frames=1600)})
    player.close()
    log.clear()
    assert player.play("A") is True
    assert _wait(lambda: log and np.abs(np.concatenate(log)).max() >= 0x0F00 / 32768)
    player.close()


def test_player_reports_unknown_clip_instead_of_silence(monkeypatch):
    """没载入的切片：返回 False + last_error（绝不静默失败——上一版点了没反应）。"""
    log = []
    _fake_soundcard(monkeypatch, log)
    player = ClipPlayer()
    assert player.play("SPEAKER_99") is False
    assert player.last_error
    assert player.is_playing() is False
    player.stop()                        # 未播放时 stop 也要安全
    player.close()


def test_player_reports_missing_audio_backend(monkeypatch):
    """soundcard 缺失 / 打不开：写 last_error 让界面提示，而不是崩掉或静默。"""
    monkeypatch.setitem(sys.modules, "soundcard", None)
    monkeypatch.setitem(sys.modules, "winsound", None)      # 备用路也堵死
    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(frames=160)})
    assert _wait(lambda: bool(player.last_error))
    assert "播放器" in player.last_error
    assert player.play("A") is False                         # 播不成要说出来
    player.close()


# ---------------------------------------------------------------------------
# 「点了没声音」回归：出不了声必须报出来 / 自动换备用路
# ---------------------------------------------------------------------------

class _BrokenSpeaker:
    """主路：设备根本打不开（没有扬声器 / 设备被独占 / 驱动异常）。"""

    def __init__(self, why="The specified device is not available"):
        self.why = why

    def player(self, **kw):
        raise RuntimeError(self.why)


def test_player_falls_back_to_winsound_when_stream_cannot_open(monkeypatch):
    """主路打不开 → 自动走备用路把声音放出来（并记下原因），而不是静默。"""
    fake = types.SimpleNamespace(default_speaker=lambda: _BrokenSpeaker())
    monkeypatch.setitem(sys.modules, "soundcard", fake)
    ws = _FakeWinsound()
    monkeypatch.setitem(sys.modules, "winsound", ws)

    player = ClipPlayer(ready_timeout=0.5)
    player.prepare({"A": _dc_pcm(frames=1600)})            # 0.1 秒
    # 等后台线程报出失败（别用 ensure_ready 的超时路径：机器忙时线程启动可能慢半秒）
    assert _wait(lambda: bool(player.last_error), timeout=20.0), "主路打不开必须报错"
    assert player.ensure_ready(0.0) is True                # 主路起不来 → 备用路可用
    assert "播放器" in player.last_error
    assert player.backend == "winsound"

    assert player.play("A") is True
    assert ws.played_files(), "备用路没被调用：用户会听不到任何声音"
    path, flags = ws.calls[-1]
    assert flags & ws.SND_ASYNC and flags & ws.SND_FILENAME
    assert Path(path).is_file()                            # 备用路需要真实 wav 文件
    assert player.fallback_reason                              # 换道原因留痕
    assert _wait(lambda: player.poll() == "done", timeout=2.0)
    player.close()
    assert not Path(path).exists(), "关闭面板后临时 wav 要删掉"


def test_player_switches_to_fallback_when_stream_stalls(monkeypatch):
    """主路开着却不消费（流卡死）→ 看门狗判定后自动换备用路重播，不能干等。"""
    class _StuckSink:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def play(self, data):
            time.sleep(30)                # 设备不再消费：卡死（daemon 线程，测试结束即终止）

    class _Speaker:
        def player(self, **kw):
            return _StuckSink()

    monkeypatch.setitem(sys.modules, "soundcard",
                        types.SimpleNamespace(default_speaker=lambda: _Speaker()))
    ws = _FakeWinsound()
    monkeypatch.setitem(sys.modules, "winsound", ws)

    player = ClipPlayer(progress_timeout=0.1, stall_timeout=0.1)
    player.prepare({"A": _dc_pcm(frames=1600)})
    assert player.play("A") is True
    # 界面每 200ms 调一次 poll() —— 看门狗就挂在那儿
    assert _wait(lambda: player.poll() == "playing" and bool(ws.played_files()),
                 timeout=2.0), "流卡住后没有自动换备用路 → 用户点了就是没声音"
    assert player.poll() == "playing"
    assert player.fallback_reason
    player.close()


def test_player_reports_error_when_stream_dies_instead_of_pretending_done(monkeypatch):
    """核心回归：主路播到一半挂了、备用路也没有 → poll() 必须报 error，绝不能报 done。"""
    class _DeadSink:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def play(self, data):
            raise RuntimeError("device invalidated")

    class _Speaker:
        def player(self, **kw):
            return _DeadSink()

    monkeypatch.setitem(sys.modules, "soundcard",
                        types.SimpleNamespace(default_speaker=lambda: _Speaker()))
    monkeypatch.setitem(sys.modules, "winsound", None)      # 备用路也没有

    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(frames=1600)})
    assert player.play("A") is True
    assert _wait(lambda: player.poll() == "error", timeout=2.0)
    assert "device invalidated" in player.last_error
    assert player.is_playing() is False
    player.close()


def test_player_refuses_silent_clip_with_reason(monkeypatch):
    """切片是静音（录音设备选错）：直接说「没有声音」，不要假装开始播。"""
    monkeypatch.setitem(sys.modules, "soundcard", None)
    monkeypatch.setitem(sys.modules, "winsound", None)
    silent = PcmClip(data=struct.pack("<h", 0) * 1600, rate=16000)
    player = ClipPlayer()
    player.prepare({"A": silent})
    assert player.play("A") is False
    assert "几乎没有声音" in player.last_error
    assert player.poll() == "error"
    player.close()


# ---------------------------------------------------------------------------
# 并发/重入回归（审查抓出来的三个竞态：在途块、僵尸线程、中途挂掉）
# ---------------------------------------------------------------------------

def test_player_play_b_while_a_block_in_flight_keeps_playing_b(monkeypatch):
    """A 的一块还在写，用户已经点了 B：A 的旧块回写不能把 B 的播放状态清掉。"""
    import threading

    gate = threading.Event()
    entered = threading.Event()
    sent: list = []

    class _GatedSink:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def play(self, data):
            if not entered.is_set():
                entered.set()
                gate.wait(3.0)               # 第一块卡在设备里
            sent.append(np.array(data, dtype=np.float32))

    class _Speaker:
        def player(self, **kw):
            return _GatedSink()

    monkeypatch.setitem(sys.modules, "soundcard",
                        types.SimpleNamespace(default_speaker=lambda: _Speaker()))
    ws = _FakeWinsound()
    monkeypatch.setitem(sys.modules, "winsound", ws)

    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(level=0x1000, frames=8000),
                    "B": _dc_pcm(level=0x2000, frames=8000)})
    assert player.play("A") is True
    assert entered.wait(3.0)
    assert player.play("B") is True          # 换人：A 的在途块作废
    gate.set()
    assert _wait(lambda: player.poll() == "done", timeout=5.0), \
        "B 没播完 —— 上一块的回写把 B 的播放状态清掉了"
    player.close()
    played = np.abs(np.concatenate(sent))
    assert played[-1600:].max() == pytest.approx(0x2000 / 32768, rel=0.02)   # 后面是 B


def test_player_falls_back_when_stream_dies_mid_play(monkeypatch):
    """主路播到一半挂了（设备被拔/被独占）→ 有备用路就直接换过去，别只报个错。"""
    class _DeadSink:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def play(self, data):
            raise RuntimeError("device invalidated")

    class _Speaker:
        def player(self, **kw):
            return _DeadSink()

    monkeypatch.setitem(sys.modules, "soundcard",
                        types.SimpleNamespace(default_speaker=lambda: _Speaker()))
    ws = _FakeWinsound()
    monkeypatch.setitem(sys.modules, "winsound", ws)

    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(frames=1600)})
    assert player.play("A") is True
    assert _wait(lambda: player.poll() == "playing" and bool(ws.played_files()),
                 timeout=3.0), "主路中途挂了没有切备用路 → 用户还是听不到"
    assert player.fallback_reason and "device invalidated" in player.fallback_reason
    player.close()


def test_player_new_panel_after_stall_uses_fresh_stream_not_zombie(monkeypatch):
    """主路卡死（僵尸线程还没醒）后重开面板：新流照常播，僵尸线程醒了也不能碰状态。"""
    import threading

    gate = threading.Event()
    first_sent: list = []
    second_sent: list = []

    class _FirstSink:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def play(self, data):
            gate.wait(5.0)
            first_sent.append(np.array(data, dtype=np.float32))

    class _SecondSink:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def play(self, data):
            second_sent.append(np.array(data, dtype=np.float32))

    sinks = [_FirstSink(), _SecondSink()]

    class _Speaker:
        def player(self, **kw):
            return sinks.pop(0)

    monkeypatch.setitem(sys.modules, "soundcard",
                        types.SimpleNamespace(default_speaker=lambda: _Speaker()))
    ws = _FakeWinsound()
    monkeypatch.setitem(sys.modules, "winsound", ws)

    player = ClipPlayer(progress_timeout=0.1, stall_timeout=0.1)
    player.prepare({"A": _dc_pcm(frames=1600)})
    assert player.play("A") is True
    assert _wait(lambda: player.poll() == "playing" and bool(ws.played_files()),
                 timeout=3.0)                              # 卡死 → 备用路

    player.prepare({"A": _dc_pcm(level=0x2000, frames=1600)})   # 重开面板：重试主路
    assert player.backend == "soundcard"
    gate.set()                                             # 僵尸线程醒了
    assert player.play("A") is True
    assert _wait(lambda: player.poll() == "done", timeout=3.0)
    assert player.is_ready is True                          # 僵尸没把新流打成死的
    assert np.abs(np.concatenate(second_sent)).max() == pytest.approx(0x2000 / 32768, rel=0.02)
    player.close()


def test_player_fallback_uses_fresh_temp_file_and_stops_on_stop(monkeypatch):
    """备用路：每次换新临时文件（不复用同一个路径）、stop 真的停、close 全删。"""
    fake = types.SimpleNamespace(default_speaker=lambda: _BrokenSpeaker())
    monkeypatch.setitem(sys.modules, "soundcard", fake)
    ws = _FakeWinsound()
    monkeypatch.setitem(sys.modules, "winsound", ws)

    player = ClipPlayer(prefer_fallback=True, ready_timeout=0.2)
    player.prepare({"A": _dc_pcm(frames=1600), "B": _dc_pcm(frames=1600)})
    assert player.backend == "winsound"
    assert player.play("A") is True
    first = Path(ws.played_files()[-1])
    assert first.is_file()
    player.stop()
    assert ws.stopped, "stop() 没把 winsound 停掉（声音会一直在响）"
    assert player.play("B") is True
    second = Path(ws.played_files()[-1])
    assert second != first, "两次播放复用了同一个临时文件（会互相覆盖/播到残留）"
    assert not first.exists()
    player.close()
    assert not second.exists()


def test_player_partial_play_is_not_reported_as_done(monkeypatch):
    """播了一部分就断了：poll 不能报 done（否则界面会说「已播完」）。"""
    import threading

    release = threading.Event()

    class _HalfSink:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def play(self, data):
            if not getattr(self, "seen", False):
                self.seen = True
                return                        # 第一块正常送出去
            release.wait(2.0)
            raise RuntimeError("device lost")

    class _Speaker:
        def player(self, **kw):
            return _HalfSink()

    monkeypatch.setitem(sys.modules, "soundcard",
                        types.SimpleNamespace(default_speaker=lambda: _Speaker()))
    monkeypatch.setitem(sys.modules, "winsound", None)      # 备用路也没有

    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(frames=8000)})             # 0.5 秒 = 多块
    assert player.play("A") is True
    release.set()
    assert _wait(lambda: player.poll() == "error", timeout=3.0)
    assert "device lost" in player.last_error
    player.close()


# ---------------------------------------------------------------------------
# 第二轮审查补的回归：线程晚一步收尾 / 旧代报错 / 只降级一次 / 停播 / 停不下来
# ---------------------------------------------------------------------------

def test_player_fallback_state_survives_the_dead_streams_late_cleanup(monkeypatch):
    """主路挂了 → 已切备用路在响：死流线程晚一步跑完 finally，不能把播放状态清掉。

    （这一段窗口只有几毫秒；把 _fail 放慢一点把它放大出来。）
    """
    class _DeadSink:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def play(self, data):
            raise RuntimeError("device invalidated")

    class _Speaker:
        def player(self, **kw):
            return _DeadSink()

    monkeypatch.setitem(sys.modules, "soundcard",
                        types.SimpleNamespace(default_speaker=lambda: _Speaker()))
    ws = _FakeWinsound()
    monkeypatch.setitem(sys.modules, "winsound", ws)

    original_fail = ClipPlayer._fail

    def slow_fail(self, gen, msg):
        time.sleep(0.2)                        # 窗口：线程还没跑到 finally
        original_fail(self, gen, msg)

    monkeypatch.setattr(ClipPlayer, "_fail", slow_fail)

    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(frames=8000)})       # 0.5 秒
    assert player.play("A") is True
    assert _wait(lambda: player.poll() == "playing" and bool(ws.played_files()),
                 timeout=3.0), "没切到备用路"
    time.sleep(0.4)                                   # 等死流的 finally 跑完
    assert player.poll() == "playing", "备用路正在响，状态却被死流清成了别的"
    assert player.is_playing() is True
    assert player.backend == "winsound"
    player.close()


def test_old_generation_failure_does_not_poison_new_stream(monkeypatch):
    """被换掉的旧流后来又抛异常：不能写 last_error、不能把新流打成死的。"""
    gate = threading.Event()

    class _OldSink:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def play(self, data):
            gate.wait(3.0)
            raise RuntimeError("old stream died")

    class _NewSink:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def play(self, data):
            pass

    sinks = [_OldSink(), _NewSink()]

    class _Speaker:
        def player(self, **kw):
            return sinks.pop(0)

    monkeypatch.setitem(sys.modules, "soundcard",
                        types.SimpleNamespace(default_speaker=lambda: _Speaker()))
    ws = _FakeWinsound()
    monkeypatch.setitem(sys.modules, "winsound", ws)

    player = ClipPlayer(progress_timeout=0.1, stall_timeout=0.1)
    player.prepare({"A": _dc_pcm(frames=1600)})
    player.play("A")
    assert _wait(lambda: player.poll() == "playing" and bool(ws.played_files()), timeout=3.0)
    player.prepare({"A": _dc_pcm(frames=1600)})       # 新一代流
    assert player.backend == "soundcard"
    gate.set()                                        # 旧流醒来后抛异常
    time.sleep(0.3)
    assert player.is_ready is True
    assert "old stream died" not in player.last_error
    player.close()


def test_total_failure_downgrades_only_once(monkeypatch):
    """两条路都不行：每次点只试一次备用路（不能每 200ms 轮询就重写文件/重放）。"""
    class _DeadSink:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def play(self, data):
            raise RuntimeError("device invalidated")

    class _Speaker:
        def player(self, **kw):
            return _DeadSink()

    class _RaisingWinsound(_FakeWinsound):
        def PlaySound(self, sound, flags):
            super().PlaySound(sound, flags)
            raise RuntimeError("winmm busy")

    monkeypatch.setitem(sys.modules, "soundcard",
                        types.SimpleNamespace(default_speaker=lambda: _Speaker()))
    ws = _RaisingWinsound()
    monkeypatch.setitem(sys.modules, "winsound", ws)

    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(frames=1600)})
    assert player.play("A") is True
    assert _wait(lambda: player.poll() == "error", timeout=3.0)
    for _ in range(5):
        assert player.poll() == "error"
    assert len(ws.played_files()) == 1, "轮询把备用路重试了多次"
    assert "winmm busy" in player.last_error
    player.close()


def test_stopping_winsound_playback_is_not_reported_as_done(monkeypatch):
    """备用路播放中被 stop：poll() 不能报 done（用户点了别的，不是听完了）。"""
    fake = types.SimpleNamespace(default_speaker=lambda: _BrokenSpeaker())
    monkeypatch.setitem(sys.modules, "soundcard", fake)
    ws = _FakeWinsound()
    monkeypatch.setitem(sys.modules, "winsound", ws)

    player = ClipPlayer(prefer_fallback=True, ready_timeout=0.2)
    player.prepare({"A": _dc_pcm(frames=16000)})       # 1 秒
    assert player.play("A") is True
    assert player.poll() == "playing"
    player.stop()
    assert player.poll() == "idle"
    assert ws.stopped
    player.close()


def test_stop_warns_when_winsound_cannot_be_stopped(monkeypatch, caplog):
    """停不下来也要留痕（声音可能还在响），不能默默吞掉。"""
    fake = types.SimpleNamespace(default_speaker=lambda: _BrokenSpeaker())
    monkeypatch.setitem(sys.modules, "soundcard", fake)

    class _BadStopWinsound(_FakeWinsound):
        def PlaySound(self, sound, flags):
            super().PlaySound(sound, flags)
            if sound is None:
                raise RuntimeError("cannot stop")

    monkeypatch.setitem(sys.modules, "winsound", _BadStopWinsound())

    player = ClipPlayer(prefer_fallback=True, ready_timeout=0.2)
    player.prepare({"A": _dc_pcm(frames=1600)})
    assert player.play("A") is True
    with caplog.at_level(logging.WARNING, logger="meeting_bot.audio_clip"):
        player.stop()
    assert "停播失败" in caplog.text
    player.close()


# ---------------------------------------------------------------------------
# 头没写完的录音（进程被硬杀过）：音频是好的，不能因为头里缺两个数字就「不能试听」
# （2026-12-15 那场崩溃的录音就是这样，复核发言人里没有 ▶ 按钮）
# ---------------------------------------------------------------------------

def _write_unfinalized_wav(path, seconds: float = 6.0, rate: int = 16000):
    """写一个「头没回填」的 wav：data 长度=0、RIFF 长度=8，但音频数据是完整的。"""
    normal = _write_wav(path, seconds=seconds, rate=rate)
    raw = bytearray(normal.read_bytes())
    raw[4:8] = (8).to_bytes(4, "little")            # RIFF 长度没回填
    data_at = raw.find(b"data")
    raw[data_at + 4:data_at + 8] = (0).to_bytes(4, "little")   # data 长度没回填
    path.write_bytes(bytes(raw))
    return path


def test_read_pcm_recovers_unfinalized_wav_header(tmp_path):
    """头没写完的 wav：read_pcm 照样能读出切片（顺手把长度补齐）。"""
    import wave as _wave

    from meeting_bot.audio_clip import _scan_wav_header

    path = _write_unfinalized_wav(tmp_path / "broken.wav", seconds=6.0)
    with pytest.raises(_wave.Error):
        _wave.open(str(path), "rb")                  # 确认它确实是坏的

    pcm = read_pcm(path, Clip(start=1.0, end=3.0))
    assert pcm is not None, "头坏了的录音也要能试听"
    assert pcm.rate == 16000 and pcm.channels == 1
    assert pcm.seconds == pytest.approx(2.0, abs=0.02)
    assert pcm.loudness > SILENCE_RMS                # 真的是那段有声音的音频

    info = _scan_wav_header(path)
    assert not info or info["declared"] > 0, "读完应当把长度补齐，别让它一直是坏文件"
    with _wave.open(str(path), "rb") as w:           # 修好之后 wave 也能开了
        assert w.getnframes() / w.getframerate() == pytest.approx(6.0, abs=0.05)


def test_read_pcm_falls_back_to_raw_when_header_cannot_be_repaired(tmp_path, monkeypatch):
    """文件只读 / 修不了：仍然按偏移直接读 PCM（绝不能因为修不了就放弃试听）。"""
    from meeting_bot import audio_clip as ac

    path = _write_unfinalized_wav(tmp_path / "readonly.wav", seconds=6.0)
    monkeypatch.setattr(ac, "_repair_wav_header", lambda p, i: False)
    pcm = read_pcm(path, Clip(start=2.0, end=4.0))
    assert pcm is not None and pcm.seconds == pytest.approx(2.0, abs=0.02)


def test_read_pcm_still_rejects_real_garbage(tmp_path):
    """真不是 wav（乱字节）还是 None —— 兜底不能变成「什么都当音频读」。"""
    bad = tmp_path / "garbage.wav"
    bad.write_bytes(b"\x00\x01\x02\x03" * 64)
    assert read_pcm(bad, Clip(0.0, 1.0)) is None


# ---------------------------------------------------------------------------
# 分轨：混音里有回声（麦克风把扬声器里放的远端声音又录了一遍）+ 串音（现场多人），
# 试听要挑「这个说话人真正所在的那一路」
# ---------------------------------------------------------------------------

def _tone_wav(path, level: int, seconds: float = 6.0, rate: int = 16000):
    """写一段指定振幅的正弦波 wav（用来区分两路：哪一路更响）。"""
    frames = int(seconds * rate)
    data = b"".join(struct.pack("<h", int(level * math.sin(2 * math.pi * 220 * i / rate)))
                    for i in range(frames))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data)
    return path


def test_find_tracks_finds_side_files_next_to_mix(tmp_path):
    from meeting_bot.audio_clip import find_tracks

    mix = _tone_wav(tmp_path / "rec_x.wav", 8000)
    assert find_tracks(mix) == {}                      # 老录音：只有混音
    loop = _tone_wav(tmp_path / "rec_x.loopback.wav", 8000)
    mic = _tone_wav(tmp_path / "rec_x.mic.wav", 4000)
    assert find_tracks(mix) == {"loopback": loop, "mic": mic}
    assert find_tracks("") == {}


def test_pick_clean_pcm_chooses_the_loud_track(tmp_path):
    """远端说话人只在 loopback 那路（响）→ 挑 loopback；现场说话人只在 mic → 挑 mic。"""
    from meeting_bot.audio_clip import pick_clean_pcm

    loop = _tone_wav(tmp_path / "rec_x.loopback.wav", 9000)
    mic = _tone_wav(tmp_path / "rec_x.mic.wav", 300)     # 只有一点回声
    tracks = {"loopback": loop, "mic": mic}
    pcm = pick_clean_pcm(tracks, Clip(1.0, 3.0))
    assert pcm is not None and pcm.loudness == pytest.approx(9000 / 32768 / math.sqrt(2), rel=0.05)

    # 反过来：现场说话人（mic 响）
    loop2 = _tone_wav(tmp_path / "rec_y.loopback.wav", 200)
    mic2 = _tone_wav(tmp_path / "rec_y.mic.wav", 8000)
    pcm2 = pick_clean_pcm({"loopback": loop2, "mic": mic2}, Clip(1.0, 3.0))
    assert pcm2 is not None and pcm2.loudness == pytest.approx(8000 / 32768 / math.sqrt(2), rel=0.05)


def test_pick_clean_pcm_skips_windows_where_both_tracks_are_loud(tmp_path):
    """两路一样响（两人同时说话 / 回声太近）→ 这个窗口不干净，返回 None 让调用方换一段。"""
    from meeting_bot.audio_clip import pick_clean_pcm

    loop = _tone_wav(tmp_path / "rec_x.loopback.wav", 8000)
    mic = _tone_wav(tmp_path / "rec_x.mic.wav", 7000)
    assert pick_clean_pcm({"loopback": loop, "mic": mic}, Clip(1.0, 3.0)) is None
    # 两路都没声音 → 也不给（宁可不播）
    silent = _tone_wav(tmp_path / "rec_s.loopback.wav", 0)
    assert pick_clean_pcm({"loopback": silent}, Clip(1.0, 3.0)) is None
    assert pick_clean_pcm({}, Clip(1.0, 3.0)) is None


def test_overlaps_any_detects_other_speaker_inside_window():
    """窗口里混进别人的发言（重叠超过 15%）→ 判为「不干净」，挑试听时避开。"""
    from meeting_bot.audio_clip import overlaps_any

    window = Clip(0.0, 6.0)
    assert overlaps_any(window, [(20.0, 25.0)]) is False          # 别人在别处说话
    assert overlaps_any(window, [(5.5, 9.0)]) is False            # 0.5s/6s = 8% < 15%：能忍
    assert overlaps_any(window, [(4.0, 8.0)]) is True             # 2s/6s = 33% → 被别人占了
    assert overlaps_any(window, []) is False
    assert overlaps_any(Clip(0.0, 0.0), [(0.0, 5.0)]) is False    # 零长度窗口不算
