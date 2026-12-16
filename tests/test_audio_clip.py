# -*- coding: utf-8 -*-
"""试听切片：挑窗口 / 读进内存 / 点击即播（不依赖 Qt、不碰真声卡、不跑模型）。"""
import math
import struct
import sys
import time
import types
import wave

import numpy as np
import pytest

from meeting_bot.audio_clip import (CLIP_MAX_SECONDS, Clip, ClipPlayer, PcmClip,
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

    def __init__(self, log):
        self._log = log

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def play(self, data):
        self._log.append(np.array(data, dtype=np.float32))


def _fake_soundcard(monkeypatch, log):
    class _Speaker:
        def player(self, samplerate=None, channels=None, blocksize=None):
            return _FakeSink(log)

    fake = types.SimpleNamespace(default_speaker=lambda: _Speaker())
    monkeypatch.setitem(sys.modules, "soundcard", fake)


def _wait(predicate, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def _dc_pcm(level: int = 0x10, frames: int = 1600) -> PcmClip:
    """造一段直流 PCM（level=0 即静音）：测试只关心「送出去的样本对不对」。"""
    return PcmClip(data=struct.pack("<h", level) * frames, rate=16000)


def test_player_plays_prepared_clip_and_reports_playing(monkeypatch):
    """预载后点击：PCM 立刻从流里出去（不用开设备、不用解码、不用落盘）。"""
    log = []
    _fake_soundcard(monkeypatch, log)
    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(frames=1600)})          # 0.1 秒
    assert player.is_playing() is False
    assert player.play("A") is True
    assert player.is_playing() is True
    assert _wait(lambda: not player.is_playing())        # 播完自己停
    player.close()
    sent = np.abs(np.concatenate(log))
    assert sent.size >= 1600                             # 一整段都送出去了
    assert sent.max() == pytest.approx(0x10 / 32768, rel=0.01)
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
    player.prepare({"A": _dc_pcm(level=0x10, frames=8000),
                    "B": _dc_pcm(level=0x20, frames=8000)})
    player.play("A")
    time.sleep(0.05)
    player.play("B")
    assert _wait(lambda: log and np.abs(np.concatenate(log)).max() >= 0x1F / 32768)
    player.close()
    played = np.abs(np.concatenate(log))
    assert played.max() == pytest.approx(0x20 / 32768, rel=0.01)   # 最后播的是 B


def test_player_reopens_stream_after_close(monkeypatch):
    """流被关过（面板关了再开）再点：重开流并照常播，不能因为重开把这次点击丢掉。"""
    log = []
    _fake_soundcard(monkeypatch, log)
    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(frames=1600)})
    player.close()
    log.clear()
    assert player.play("A") is True
    assert _wait(lambda: log and np.abs(np.concatenate(log)).max() >= 0x0F / 32768)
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
    player = ClipPlayer()
    player.prepare({"A": _dc_pcm(frames=160)})
    assert _wait(lambda: bool(player.last_error))
    assert "播放器" in player.last_error
    player.close()
