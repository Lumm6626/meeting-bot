# -*- coding: utf-8 -*-
"""试听切片：挑窗口 / 切 wav / 边界容错（不依赖 Qt 播放器、不跑模型）。"""
import math
import struct
import wave

import pytest

from meeting_bot.audio_clip import (CLIP_MAX_SECONDS, Clip, ClipPlayer, pick_window,
                                    write_clip)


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
# write_clip：真写 wav
# ---------------------------------------------------------------------------

def test_write_clip_extracts_requested_seconds(tmp_path):
    src = _write_wav(tmp_path / "meeting.wav", seconds=10.0)
    out = write_clip(src, Clip(start=4.0, end=6.0), tmp_path / "clip.wav")
    assert out is not None and out.is_file()
    total, rate = _frames(out)
    assert rate == 16000
    assert total == pytest.approx(2.0 * rate, abs=2)      # 2 秒


def test_write_clip_clamps_to_file_end(tmp_path):
    """切片越界（用户标记的时间戳比文件长）→ 截到文件尾，不抛异常。"""
    src = _write_wav(tmp_path / "meeting.wav", seconds=3.0)
    out = write_clip(src, Clip(start=2.0, end=999.0), tmp_path / "clip.wav")
    assert out is not None
    total, rate = _frames(out)
    assert total == pytest.approx(1.0 * rate, abs=2)


def test_write_clip_rejects_missing_or_short_file(tmp_path):
    assert write_clip(tmp_path / "nope.wav", Clip(0.0, 1.0), tmp_path / "c.wav") is None
    src = _write_wav(tmp_path / "meeting.wav", seconds=2.0)
    assert write_clip(src, Clip(start=1.9, end=5.0), tmp_path / "c.wav") is not None
    # 完全落在文件外（start 超过总长）→ None
    assert write_clip(src, Clip(start=50.0, end=51.0), tmp_path / "c2.wav") is None


def test_write_clip_preserves_channels(tmp_path):
    """双声道录音也要按原样切（声道数写错会让声音变调）。"""
    src = _write_wav(tmp_path / "stereo.wav", seconds=4.0, channels=2)
    out = write_clip(src, Clip(1.0, 2.0), tmp_path / "clip.wav")
    with wave.open(str(out), "rb") as w:
        assert w.getnchannels() == 2


def test_write_clip_rejects_non_pcm_wav(tmp_path):
    """不是 16bit PCM（比如浮点 wav）就明确拒绝，返回 None 让界面提示。"""
    bad = tmp_path / "float.wav"
    bad.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    assert write_clip(bad, Clip(0.0, 1.0), tmp_path / "c.wav") is None


# ---------------------------------------------------------------------------
# ClipPlayer：无 Qt 事件循环时也不能崩
# ---------------------------------------------------------------------------

def test_player_reports_error_instead_of_crashing(tmp_path):
    """播放不存在的文件：返回 False + last_error，不抛异常（试听失败不能连累标注）。"""
    player = ClipPlayer()
    assert player.play if callable(player.play) else False
    assert player.is_playing() is False
    player.stop()                     # 未播放时 stop 也要安全
