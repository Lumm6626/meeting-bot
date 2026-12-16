# -*- coding: utf-8 -*-
"""本地语音识别子进程（faster-whisper / CTranslate2 或 sherpa-onnx SenseVoice）—— 不加载 Qt。

为什么要独立进程：实测在**创建过 QApplication 的进程里**构造 CTranslate2 模型
（``faster_whisper.WhisperModel``）会段错误崩溃（Windows access violation），
整个进程静默消失、没有任何提示；同样的代码在纯脚本进程里正常。所以本地识别
（本地模式、云端识别失败后的自动回退）一律走本子进程 —— 与 ``diarize_worker``
同一套路：子进程崩了只表现为「这一批识别失败」，主程序活着，下一批还能重启。

两种引擎（``--engine``）：
- ``whisper``（默认）：faster-whisper，准但本机 CPU 每次调用固定开销 ~10 秒，
  只适合批处理；
- ``sensevoice``：sherpa-onnx + SenseVoice-Small（中英日韩粤，onnx int8）。
  本机实测 RTF ~0.12（2 秒音频 0.2 秒、5 秒 0.7 秒）→ VAD 断句后当即可出字幕，
  是无配额低延迟的本地方案（模型目录见 ``--sense-voice-dir``）。

协议（行分隔 JSON；stdin 请求 / stdout 响应；响应是纯 ASCII JSON）：
    请求 {"op": "transcribe", "rate": 16000, "pcm16": "<base64 的 int16 小端 PCM>"}
    响应 {"ok": true, "segments": [{"start": 0.0, "end": 1.5, "text": "...", "lang": "en"}]}
         {"ok": false, "error": "..."}
    {"op": "quit"} 或 stdin 关闭 → 退出

模型在第一条 transcribe 请求时才加载（进程起来很快），加载后常驻复用 ——
一批音频只多花一次管道往返（毫秒级），不会每批重新加载模型。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import traceback
import types
from typing import Callable, Iterable, TextIO


def _build_whisper(model_name: str):
    """faster-whisper：只有子进程才 import faster_whisper / ctranslate2。"""
    from faster_whisper import WhisperModel
    return WhisperModel(model_name, device="cpu", compute_type="int8")


def _build_sense_voice(model_dir: str, num_threads: int = 4, language: str = "auto"):
    """sherpa-onnx + SenseVoice-Small（多语种、int8 onnx、无配额）。"""
    from pathlib import Path

    import sherpa_onnx

    directory = Path(model_dir)
    model = directory / "model.int8.onnx"
    tokens = directory / "tokens.txt"
    if not model.is_file() or not tokens.is_file():
        raise FileNotFoundError(
            f"SenseVoice 模型缺失：{model} / {tokens}（见 .env.example 的下载说明）")
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model), tokens=str(tokens),
        num_threads=max(1, int(num_threads)), use_itn=True,
        language=(language or "auto"), debug=False)
    return _SenseVoiceAdapter(recognizer)


def _normalize_lang_tag(raw: str) -> str:
    """SenseVoice 的语种标签（``<|zh|>`` / ``<|en|>`` …）→ ISO 短码（未知 → ""）。

    必须归一化：Recorder 用 ``seg.lang == "zh"`` 判断中文句直接原文入译文（跳过翻译
    请求）—— 留着 ``<|zh|>`` 的话中文句会每句多打一次 LLM（延迟 +2~4s、token 翻倍）。
    """
    aliases = {"chinese": "zh", "english": "en", "japanese": "ja", "korean": "ko",
               "cantonese": "yue", "yue": "yue",
               "zh": "zh", "en": "en", "ja": "ja", "ko": "ko"}
    text = str(raw or "").replace("<|", "|").replace("|>", "|")
    for part in text.split("|"):
        tag = part.strip().lower()
        if tag in aliases:
            return aliases[tag]
    return ""


def _guess_cjk_lang(text: str) -> str:
    """语种标签缺失时的兜底：中文为主 → zh（与 asr.py 的逐句判定同口径）。"""
    letters = [c for c in text if not c.isspace() and (c.isalpha() or "\u4e00" <= c <= "\u9fff")]
    if not letters:
        return ""
    cjk = sum(1 for c in letters if "\u4e00" <= c <= "\u9fff")
    return "zh" if cjk / len(letters) >= 0.5 else ""


class _SenseVoiceAdapter:
    """把 SenseVoice 包成和 faster-whisper 一样的 transcribe(audio) 接口。

    SenseVoice 是整段识别（无逐词时间戳）→ 返回一条覆盖整批的段；调用方（Recorder）
    在 sensevoice 模式下是「一句一批」（流式 provider 策略）→ 整段时间轴换算回该句，
    不会错位。
    """

    def __init__(self, recognizer):
        self._rec = recognizer

    def transcribe(self, audio, **kwargs):
        s = self._rec.create_stream()
        s.accept_waveform(16000, audio.astype("float32"))
        self._rec.decode_stream(s)
        text = str(s.result.text or "").strip()
        seconds = float(len(audio)) / 16000.0
        lang = _normalize_lang_tag(getattr(s.result, "lang", ""))
        if not lang:
            lang = _guess_cjk_lang(text)
        segs = [types.SimpleNamespace(start=0.0, end=seconds, text=text)] if text else []
        return segs, types.SimpleNamespace(language=lang)


def _decode_pcm(pcm16_b64: str):
    """base64 的 int16 小端 PCM → float32 [-1,1] 单声道音频（采集侧恒 16kHz）。"""
    import numpy as np

    raw = base64.b64decode(pcm16_b64 or "")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _transcribe(model, audio) -> list[dict]:
    """模型 → 段落字典列表（识别参数与原进程内实现保持一致）。"""
    segments, info = model.transcribe(
        audio.astype("float32"),
        language=None,                    # 自动检测语种（whisper）；SenseVoice 适配器忽略
        vad_filter=True,
        beam_size=1,
        condition_on_previous_text=False,
    )
    lang = str(getattr(info, "language", "") or getattr(info, "lang", "") or "")
    out: list[dict] = []
    for s in segments:
        text = str(getattr(s, "text", "") or "").strip()
        if text:
            out.append({"start": float(s.start), "end": float(s.end),
                        "text": text, "lang": lang or str(getattr(s, "lang", ""))})
    return out


def _write(out: TextIO, obj: dict) -> None:
    """写一行响应：纯 ASCII（ensure_ascii），管道两端不依赖编码设置。"""
    out.write(json.dumps(obj, ensure_ascii=True) + "\n")
    out.flush()


def serve(build_model: Callable[[], object], lines: Iterable[str], out: TextIO) -> None:
    """协议主循环：读请求行 → 写响应行（stdin 关闭或收到 quit 即退出）。

    单条请求失败只回一条 ``{"ok": false, ...}``，循环继续 —— 不能因为一批音频
    的异常把整个子进程带走（主程序那边只丢这一批）。``build_model`` 第一次
    需要时才调用；加载失败则下次请求再试（模型可能还没下载完）。
    """
    model = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        if not isinstance(req, dict):
            continue
        op = str(req.get("op", "transcribe"))
        if op == "quit":
            break
        if op != "transcribe":
            _write(out, {"ok": False, "error": f"未知操作：{op}"})
            continue
        try:
            if model is None:
                model = build_model()
            audio = _decode_pcm(req.get("pcm16") or "")
            segs = _transcribe(model, audio)
            _write(out, {"ok": True, "segments": segs})
        except Exception as e:      # 单批失败：回错误行，别死
            _write(out, {"ok": False, "error": f"{type(e).__name__}: {e}",
                         "traceback": traceback.format_exc()[-1000:]})


def _build_model(args) -> Callable[[], object]:
    """根据 --engine 返回一个「何时真正加载模型」的工厂（首次请求才加载）。"""
    engine = (args.engine or "whisper").strip().lower()
    if engine == "sensevoice":
        return lambda: _build_sense_voice(args.sense_voice_dir, args.threads, args.language)
    return lambda: _build_whisper(args.model)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="本地语音识别子进程（whisper / sensevoice）")
    parser.add_argument("--engine", default="whisper", choices=("whisper", "sensevoice"))
    parser.add_argument("--model", default="small")
    parser.add_argument("--sense-voice-dir", default="")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--language", default="auto")
    args = parser.parse_args(argv)
    for stream in (sys.stdin, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    # 协议独占 fd 1 的副本，把 sys.stdout 改道到 stderr：faster-whisper / hf_hub /
    # ctranslate2 / sherpa-onnx 哪怕自己 print 了进度条，也只会写进 stderr（→ 日志），
    # 不会插进协议通道把响应行撞坏（那会让父进程解析失败、白等到超时）。
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", errors="replace", buffering=1)
    sys.stdout = sys.stderr
    try:
        serve(_build_model(args), sys.stdin, proto)
    finally:
        try:
            proto.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
