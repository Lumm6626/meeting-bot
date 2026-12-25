# -*- coding: utf-8 -*-
"""下载本机要用的模型（装好依赖后由 ``安装.bat`` 调；也可以自己单跑）。

三份模型，全都是 ONNX（不再需要 HF token / 三个模型点 Agree）：

1. **SenseVoice**（229MB）→ ``models/sense-voice/``：本地语音识别（无配额、零成本，
   回退链最后一环）；走 ``HF_ENDPOINT``（默认 hf-mirror.com）；
2. **声纹模型 CAM++**（28MB）→ ``models/speaker-embedding/``：分说话人 / 认熟人
   （sherpa-onnx 用；GitHub release 下载）；
3. **silero VAD**（2.3MB）→ ``models/silero-vad/``：切句（onnxruntime 直接跑）。

用法::

    python scripts/fetch_models.py            # 缺哪个下哪个
    python scripts/fetch_models.py --check    # 只检查缺什么（不下载）
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

SENSEVOICE_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
SENSEVOICE_FILES = ("model.int8.onnx", "tokens.txt")
SPEAKER_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
               "speaker-recongition-models/wespeaker_en_voxceleb_CAM++.onnx")
VAD_URL = ("https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/"
           "data/silero_vad.onnx")


def _endpoint() -> str:
    return ((os.getenv("HF_ENDPOINT") or "").strip() or "https://hf-mirror.com").rstrip("/")


def _download(url: str, target: Path, timeout: float = 60.0, retries: int = 3) -> bool:
    """带进度的下载；先写 .part 再改名（下到一半断了不会留个坏文件冒充成功）。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "meeting-bot"})
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                with open(part, "wb") as fh:
                    while True:
                        block = resp.read(1024 * 256)
                        if not block:
                            break
                        fh.write(block)
                        done += len(block)
                        if total:
                            print(f"\r    {target.name} {done / total * 100:5.1f}% "
                                  f"({done // 1048576}/{total // 1048576} MB)", end="")
            if total and part.stat().st_size < total:
                raise IOError(f"只下到 {part.stat().st_size}/{total} 字节")
            part.replace(target)
            print(f"\r    {target.name} 完成（{target.stat().st_size // 1048576} MB）          ")
            return True
        except Exception as e:
            print(f"\n    第 {attempt}/{retries} 次下载失败：{e}")
            try:
                part.unlink()
            except OSError:
                pass
    return False


def _targets() -> list[tuple[str, Path, str]]:
    """(说明, 目标文件, 下载地址)：缺哪个下哪个。"""
    from meeting_bot.voiceprints import EMBED_MODEL, speaker_model_path
    from meeting_bot.vad import SILERO_ONNX

    sense_dir = ROOT / "models" / "sense-voice"
    out = [(f"SenseVoice/{name}",
            sense_dir / name,
            f"{_endpoint()}/{SENSEVOICE_REPO}/resolve/main/{name}")
           for name in SENSEVOICE_FILES]
    out.append((EMBED_MODEL, speaker_model_path(), SPEAKER_URL))
    out.append(("silero_vad.onnx", Path(SILERO_ONNX), VAD_URL))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="下载本机要用的模型（都是 ONNX，不需要 token）")
    parser.add_argument("--check", action="store_true", help="只检查缺什么，不下载")
    args = parser.parse_args(argv)

    ok = True
    for label, target, url in _targets():
        if target.is_file() and target.stat().st_size > 0:
            print(f"已有：{label}（{target.stat().st_size // 1024} KB）")
            continue
        if args.check:
            print(f"缺：{label} → {target}")
            ok = False
            continue
        print(f"下载 {label} …")
        if not _download(url, target):
            print(f"⚠ {label} 没下成（可手动下载放到 {target}）")
            ok = False
    if ok:
        print("模型齐全（SenseVoice 识别 + CAM++ 声纹 + silero VAD）")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
