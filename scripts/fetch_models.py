# -*- coding: utf-8 -*-
"""下载本机要用的模型（装好依赖后由 ``安装.bat`` 调；也可以自己单跑）。

两件事，按需做：

1. **SenseVoice**（必下，229MB）：本地语音识别引擎（无配额、零成本，默认回退链的
   最后一环）。走 ``HF_ENDPOINT``（默认 hf-mirror.com，国内官方 CDN 常被墙）；
2. **HuggingFace 模型**（可选，要 token）：说话人声纹模型（wespeaker）和本地
   faster-whisper（``ASR_PROVIDER=local`` 才需要）。

用法::

    python scripts/fetch_models.py                # 只下 SenseVoice
    python scripts/fetch_models.py --hf           # 顺带下 HF 模型（读 .env / 环境变量里的 HF_TOKEN）
    python scripts/fetch_models.py --check        # 只检查缺什么（不下载）
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

SENSEVOICE_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
SENSEVOICE_FILES = ("model.int8.onnx", "tokens.txt")
HF_EMBED_MODEL = "pyannote/wespeaker-voxceleb-resnet34-LM"
HF_WHISPER_REPO = "Systran/faster-whisper-small"


def _endpoint() -> str:
    raw = (os.getenv("HF_ENDPOINT") or "").strip() or "https://hf-mirror.com"
    return raw.rstrip("/")


def _sensevoice_dir() -> Path:
    """与 app 一致：SENSEVOICE_MODEL_DIR 或 <项目根>/models/sense-voice。"""
    try:
        from meeting_bot.config import load_settings

        raw = (getattr(load_settings(), "sense_voice_model_dir", "") or "").strip()
        if raw:
            path = Path(raw)
            return path if path.is_absolute() else ROOT / raw
    except Exception:
        pass
    return ROOT / "models" / "sense-voice"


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


def fetch_sensevoice(check_only: bool = False) -> bool:
    """SenseVoice 的两个文件（缺哪个下哪个）。返回是否齐全。"""
    directory = _sensevoice_dir()
    missing = [name for name in SENSEVOICE_FILES if not (directory / name).is_file()]
    if not missing:
        print(f"SenseVoice 模型已在：{directory}")
        return True
    if check_only:
        print(f"缺 SenseVoice 模型（{directory}）：{', '.join(missing)}")
        return False
    print(f"下载 SenseVoice 模型 → {directory}（共约 229MB）")
    ok = True
    for name in missing:
        url = f"{_endpoint()}/{SENSEVOICE_REPO}/resolve/main/{name}"
        ok = _download(url, directory / name) and ok
    if ok:
        print("SenseVoice 模型就绪")
    else:
        print("⚠ SenseVoice 模型没下全：本地识别（sensevoice / local）会不可用，"
              "云端识别（groq / deepgram）不受影响")
    return ok


def _hf_token() -> str:
    token = (os.getenv("HF_TOKEN") or "").strip()
    if token:
        return token
    try:
        from meeting_bot.config import load_settings

        return str(getattr(load_settings(), "hf_token", "") or "").strip()
    except Exception:
        return ""


def _hf_home() -> Path:
    raw = (os.getenv("HF_HOME") or "").strip()
    if raw:
        return Path(raw)
    try:
        from meeting_bot.config import load_settings

        raw = (getattr(load_settings(), "hf_home", "") or "").strip()
        if raw:
            path = Path(raw)
            return path if path.is_absolute() else ROOT / path
    except Exception:
        pass
    return ROOT / "cache" / "huggingface"


def fetch_hf_models(check_only: bool = False) -> bool:
    """说话人声纹模型 + 本地 whisper-small（要 HF token；huggingface_hub 必须在 venv 里）。"""
    token = _hf_token()
    if not token:
        print("没有 HF_TOKEN：跳过 HuggingFace 模型（分人/本地 whisper 用不了，"
              "其余功能照旧）")
        return True
    try:
        from huggingface_hub import hf_hub_download
    except Exception as e:
        print(f"⚠ 装不了 huggingface_hub：{e}")
        return False
    os.environ.setdefault("HF_ENDPOINT", _endpoint())
    cache = _hf_home()
    files = ((HF_EMBED_MODEL, "pytorch_model.bin"),)
    ok = True
    for repo, filename in files:
        try:
            if check_only:
                print(f"（检查）需要 {repo}/{filename}")
                continue
            print(f"下载 {repo}/{filename} …")
            hf_hub_download(repo_id=repo, filename=filename, token=token,
                            cache_dir=str(cache / "hub"))
        except Exception as e:
            print(f"⚠ {repo} 下载失败：{e}")
            ok = False
    if not check_only:
        try:
            from faster_whisper import download_model

            print("下载本地 whisper-small（只有 ASR_PROVIDER=local 才用到）…")
            download_model("small", cache_dir=str(cache / "hub"))
        except Exception as e:
            print(f"（本地 whisper 没下成，不影响云端识别：{e}）")
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="下载本机要用的模型")
    parser.add_argument("--hf", action="store_true", help="顺带下 HuggingFace 模型（要 token）")
    parser.add_argument("--check", action="store_true", help="只检查缺什么，不下载")
    args = parser.parse_args(argv)

    ok = fetch_sensevoice(check_only=args.check)
    if args.hf:
        ok = fetch_hf_models(check_only=args.check) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
