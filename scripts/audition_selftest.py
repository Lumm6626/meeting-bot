# -*- coding: utf-8 -*-
"""试听自检：真的放一段声音出来，再从扬声器 loopback 录回来确认「耳朵能听到」。

为什么要有这个脚本：2026-12 出现过一次「复核发言人 → 点试听，一点声音都没有」，
而界面上一切正常（显示「正在播放…→已播完」）。这种故障在代码里查不出来 —— 它取决于
机器的音频设备状态。所以把它做成一条能随时跑的体检命令：

    python scripts/audition_selftest.py            # 主路 + 备用路各放一声「嘟」
    python scripts/audition_selftest.py --quiet    # 不真的播（只看设备/后端能不能开）

每一步都检查「设备里真的收到声音了没有」：

1. 主路（soundcard 常开输出流）——点下去能不能出声；
2. 备用路（winsound 临时 wav）——主路坏掉时的保底；
3. 顺手报一下默认扬声器是谁、面板会拿到哪条录音路径（下次出问题照着看日志）。

退出码 0 = 两条路都听到声音了；非 0 = 有声卡/播放问题（看上面打印的原因）。
"""
from __future__ import annotations

import argparse
import io
import math
import struct
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from meeting_bot.audio_clip import ClipPlayer, PcmClip, SILENCE_RMS, pcm_rms  # noqa: E402

# 中文输出在 Windows 控制台（GBK）下的兜底：不这么做打出来全是乱码
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

RATE = 16000
TONE_SECONDS = 1.0
LEVEL = 12000                      # ≈ -8.7 dBFS：够响，又不至于炸音箱


def _tone(seconds: float = TONE_SECONDS, freq: float = 440.0) -> PcmClip:
    frames = int(seconds * RATE)
    samples = [int(LEVEL * math.sin(2 * math.pi * freq * i / RATE)) for i in range(frames)]
    return PcmClip(data=struct.pack(f"<{frames}h", *samples), rate=RATE, channels=1)


def _capture(seconds: float, action) -> tuple[float, str]:
    """一边放声音一边用 loopback 录回来，返回 (最大 0.1 秒窗 RMS, 说明)。"""
    try:
        import numpy as np
        import soundcard as sc
    except Exception as e:                          # 依赖缺失：明确说，别假装通过
        return 0.0, f"录制回环不可用（{e}）"
    try:
        speaker = sc.default_speaker()
        mic = sc.get_microphone(id=str(speaker.id), include_loopback=True)
    except Exception as e:
        return 0.0, f"拿不到扬声器回环设备（{e}）"
    result: dict = {}

    def _record() -> None:
        try:
            with mic.recorder(samplerate=RATE, channels=1) as rec:
                result["data"] = rec.record(numframes=RATE * seconds)
        except Exception as e:                      # 录不回来：也写清楚
            result["error"] = str(e)

    thread = threading.Thread(target=_record, daemon=True)
    thread.start()
    time.sleep(0.3)
    action()
    thread.join(timeout=seconds + 5.0)
    if "error" in result:
        return 0.0, f"回环录音失败（{result['error']}）"
    data = result.get("data")
    if data is None:
        return 0.0, "回环录音没拿到数据"
    flat = np.asarray(data, dtype="float32").ravel()
    if flat.size == 0:
        return 0.0, "回环录音是空的（设备没返回数据）"
    window = RATE // 10
    peak = max((float(np.sqrt((flat[i:i + window] ** 2).mean()))
                for i in range(0, max(1, flat.size - window), window)), default=0.0)
    return peak, "ok"


def _check_path(label: str, player: ClipPlayer, clip: PcmClip) -> bool:
    player.prepare({"T": clip})
    player.ensure_ready(1.0)                  # 等主路真的就绪（起不来会切备用路）
    state = {"played": False, "poll": "idle", "err": ""}

    def _act() -> None:
        state["played"] = player.play("T")
        if not state["played"]:
            state["err"] = player.last_error
            return
        deadline = time.time() + clip.seconds + 3.0
        while time.time() < deadline:
            time.sleep(0.1)
            state["poll"] = player.poll()
            if state["poll"] != "playing":
                break
        state["err"] = player.last_error

    peak, note = _capture(clip.seconds + 1.0, _act)
    backend = player.backend or "-"
    print(f"[{label}] 后端={backend} 播放={state['played']} 状态={state['poll']} "
          f"回环峰值={peak:.3f}")
    if note != "ok":
        print(f"    ⚠ {note}")
    if state["err"]:
        print(f"    ⚠ {state['err']}")
    if player.fallback_reason:
        print(f"    （备用路原因：{player.fallback_reason}）")
    ok = bool(state["played"]) and state["poll"] == "done" and peak > SILENCE_RMS * 2
    if not ok:
        print(f"    ✗ 没听到声音（回环峰值 ≤ {SILENCE_RMS * 2:.3f} = 设备里真的没出声）")
    player.close()
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="试听自检：放一声出来，从 loopback 确认能听到")
    parser.add_argument("--quiet", action="store_true", help="不真的播（只看设备/后端能不能开）")
    args = parser.parse_args(argv)

    try:
        import soundcard as sc
        print(f"默认扬声器：{sc.default_speaker()}")
    except Exception as e:
        print(f"⚠ 拿不到默认扬声器：{e}")

    clip = _tone()
    print(f"测试片段：{clip.seconds:.1f} 秒 440Hz（rms={pcm_rms(clip.data):.3f}）")
    if args.quiet:
        player = ClipPlayer()
        player.prepare({"T": clip})
        ready = player.ensure_ready(1.0)
        print(f"主路就绪：{ready}  设备：{player.device_name or '?'}  "
              f"后端：{player.backend or '-'}  last_error={player.last_error or '-'}")
        player.close()
        return 0

    ok_primary = _check_path("主路 soundcard", ClipPlayer(), clip)
    ok_backup = _check_path("备用路 winsound", ClipPlayer(prefer_fallback=True), clip)
    if ok_primary and ok_backup:
        print("✓ 两条路都能听到声音")
        return 0
    if ok_primary or ok_backup:
        print("⚠ 只有一条路能出声 —— 复核发言人时靠它能扛住，但请看上面的告警")
        return 0
    print("✗ 两条路都没声音：检查系统默认扬声器 / 音量，把 logs/meeting-*.log 里的试听行一起发来")
    return 1


if __name__ == "__main__":
    sys.exit(main())
