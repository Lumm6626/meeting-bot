# -*- coding: utf-8 -*-
"""常驻分人子进程客户端：协议往返 / 进度 / 崩溃重启 / 超时 / 关闭。

用真子进程（几十行的假 worker 脚本）跑协议，但不加载 torch / 声纹模型 ——
客户端要保证的是「子进程怎么作妖都不把复核流程弄死」。

假 worker 的行为按 wav 文件名决定（只用公开 API 驱动）：
  *crash.wav → 直接退出（模拟段错误）；*hang.wav → 不响应（模拟卡死）；其余正常。
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from meeting_bot.diarize_client import DiarizeWorkerError, FastDiarizer

_FAKE_WORKER = r'''
import json, sys, time

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    if req.get("op") == "quit":
        break
    rid = req.get("id")
    wav = str(req.get("wav") or "")
    if req.get("op") == "embed":
        print(json.dumps({"id": rid, "ok": True, "vector": [0.6, 0.8],
                          "windows": 3}), flush=True)
        continue
    if wav.endswith("crash.wav"):
        raise SystemExit(3)                  # 进程直接没了（段错误 / 被杀）
    if wav.endswith("hang.wav"):
        time.sleep(30)                       # 卡住，什么都不输出
        continue
    print(json.dumps({"id": rid, "stage": "load"}), flush=True)
    print(json.dumps({"id": rid, "progress": [1, 2]}), flush=True)
    if wav.endswith("slow.wav"):
        time.sleep(0.6)                      # 让「进度节流」有东西可测
    print(json.dumps({"id": rid, "progress": [2, 2]}), flush=True)
    print(json.dumps({"id": rid, "ok": True, "spans": [[0.0, 2.0, "SPEAKER_00"]],
                      "names": {"SPEAKER_00": "张总"}, "scores": {}, "counts": {},
                      "embeddings": {}, "echo": wav}), flush=True)
'''


def _spawn(tmp_path: Path):
    script = tmp_path / "fake_worker.py"
    script.write_text(_FAKE_WORKER, encoding="utf-8")

    def spawn() -> subprocess.Popen:
        kwargs = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                      stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                      bufsize=1)
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return subprocess.Popen([sys.executable, str(script)], **kwargs)

    return spawn


def test_fast_diarize_round_trip_with_progress(tmp_path):
    """一次 fast 请求：拿到 spans/names；进度行被节流后仍会来，且不会被当成结果。"""
    client = FastDiarizer(spawn=_spawn(tmp_path))
    progress = []
    try:
        res = client.fast_diarize(tmp_path / "slow.wav", [(0.0, 2.0), (3.0, 5.0)],
                                  num_speakers=2, first_index=3,
                                  library={"张总": [[1.0, 0.0]]},
                                  on_progress=lambda d, t: progress.append((d, t)))
    finally:
        client.close()
    assert res["ok"] and res["names"] == {"SPEAKER_00": "张总"}
    assert res["spans"] == [[0.0, 2.0, "SPEAKER_00"]]
    assert res["echo"].endswith("slow.wav")         # 请求真的发过去了
    assert progress and progress[-1] == (2, 2)


def test_client_restarts_dead_worker_on_next_request(tmp_path):
    """子进程崩了（段错误/被杀）：这次报错，下一次请求自动重启一个新进程。"""
    client = FastDiarizer(spawn=_spawn(tmp_path))
    try:
        with pytest.raises(DiarizeWorkerError) as e:
            client.fast_diarize("crash.wav", [(0.0, 1.0)])
        assert "异常退出" in str(e.value)
        res = client.fast_diarize("ok.wav", [(0.0, 1.0)])
        assert res["ok"] is True, "子进程崩了之后下一次请求必须能自动重启"
    finally:
        client.close()


def test_client_reports_timeout_and_restarts(tmp_path):
    """子进程卡住不响应：按超时报错（不能永远等），下次请求重启新进程。"""
    # 超时给 1.2 秒：机器很忙时子进程启动 + 响应也要几百毫秒，留足余量（不然偶发假失败）
    client = FastDiarizer(spawn=_spawn(tmp_path), timeout=1.2)
    try:
        with pytest.raises(DiarizeWorkerError) as e:
            client.fast_diarize("hang.wav", [(0.0, 1.0)])
        assert "无响应" in str(e.value)
        assert client.fast_diarize("ok.wav", [(0.0, 1.0)])["ok"] is True
    finally:
        client.close()


def test_close_is_terminal_and_idempotent(tmp_path):
    """close() 之后不再重启子进程（终态），并且可以重复调用。"""
    client = FastDiarizer(spawn=_spawn(tmp_path))
    assert client.fast_diarize("a.wav", [(0.0, 1.0)])["ok"] is True
    client.close()
    client.close()                                   # 幂等
    with pytest.raises(DiarizeWorkerError) as e:
        client.fast_diarize("b.wav", [(0.0, 1.0)])
    assert "已关闭" in str(e.value)


def test_spawn_failure_is_reported_to_caller(tmp_path):
    """子进程起不来（解释器/句柄异常）：抛 DiarizeWorkerError，由调用方降级。"""
    def boom():
        raise OSError("句柄耗尽")

    client = FastDiarizer(spawn=boom)
    with pytest.raises(DiarizeWorkerError) as e:
        client.fast_diarize("a.wav", [(0.0, 1.0)])
    assert "启动失败" in str(e.value)
    client.close()


def test_spawn_worker_injects_token_and_utf8(monkeypatch):
    """HF token 必须显式塞进子进程环境（密钥可能只存在 keyring，环境变量里没有）；
    协议通道的编码强制 utf-8（用户的 gbk 会把 JSON 解坏）。"""
    from meeting_bot import diarize_client as dc

    seen = {}

    class _FakePopen:
        def __init__(self, args, **kwargs):
            seen["args"] = args
            seen["env"] = kwargs.get("env") or {}

    monkeypatch.setattr(dc.subprocess, "Popen", _FakePopen)
    monkeypatch.setenv("PYTHONIOENCODING", "gbk")
    monkeypatch.delenv("HF_TOKEN", raising=False)

    dc.spawn_worker("hf_secret_token")
    assert seen["env"]["HF_TOKEN"] == "hf_secret_token"
    assert seen["env"]["PYTHONIOENCODING"] == "utf-8"
    assert "diarize_worker" in " ".join(seen["args"]) and "--serve" in seen["args"]

    dc.spawn_worker("")
    assert "HF_TOKEN" not in seen["env"], "空 token 不该污染子进程环境"


def test_client_embed_spans_returns_vector(tmp_path):
    """embed_spans：一组时间区间 → 一条平均向量（同一套请求/响应管道）。"""
    client = FastDiarizer(spawn=_spawn(tmp_path))
    try:
        vec = client.embed_spans(tmp_path / "m.wav", [(0.0, 3.0), (4.0, 7.0)])
    finally:
        client.close()
    assert vec == [0.6, 0.8]
