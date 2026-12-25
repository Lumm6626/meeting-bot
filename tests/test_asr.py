# -*- coding: utf-8 -*-
import base64
import dataclasses
import json
import sys
import threading
import time
import types

import numpy as np

from meeting_bot.asr import ASREngineError, SenseVoiceEngine


def _settings():
    from meeting_bot.config import Settings
    return Settings("https://x", "sk-test", "m1", "m2", None, None)


_FAKE_WORKER = r'''
import base64, json, os, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    op = req.get("op", "transcribe")
    if op == "quit":
        break
    rate = req.get("rate") or 16000
    if rate == 8888:
        os._exit(3)          # 模拟子进程当场死亡（段错误 / 被杀）
    if rate == 9999:
        sys.stdout.write(json.dumps({"ok": False, "error": "模型炸了"}) + "\n")
        sys.stdout.flush()
        continue
    n = len(base64.b64decode(req.get("pcm16") or "")) // 2
    seg = {"start": 0.0, "end": 1.5, "text": f"n={n}", "lang": "en"}
    sys.stdout.write(json.dumps({"ok": True, "segments": [seg]}) + "\n")
    sys.stdout.flush()
'''


def _spawn_fake_worker(tmp_path):
    """造一个「假识别子进程」的启动器：先写脚本，再像真启动器一样 Popen 它。

    同时造一份假 SenseVoice 模型文件（构造函数会检查模型在不在）。
    """
    import subprocess

    script = tmp_path / "fake_asr_worker.py"
    script.write_text(_FAKE_WORKER, encoding="utf-8")
    model_dir = tmp_path / "sense-voice"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "model.int8.onnx").write_bytes(b"0")
    (model_dir / "tokens.txt").write_text("a\n", encoding="utf-8")
    seen: list[int] = []

    def spawn():
        seen.append(1)
        return subprocess.Popen(
            [sys.executable, str(script)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", bufsize=1)

    settings = dataclasses.replace(_settings(), sense_voice_model_dir=str(model_dir))
    return spawn, seen, settings


def test_local_engine_talks_to_worker_subprocess(tmp_path):
    """本地引擎**不在本进程碰模型**：把 PCM 交给子进程，把段映射回 Segment。"""
    spawn, seen_models, settings = _spawn_fake_worker(tmp_path)
    engine = SenseVoiceEngine(settings, spawn=spawn)
    try:
        segs = engine.transcribe(np.zeros(16000, dtype=np.float32))
        assert len(seen_models) == 1               # 子进程只起一次
        assert [(s.start, s.end, s.text, s.lang) for s in segs] == [
            (0.0, 1.5, "n=16000", "en")]        # PCM 真的过去了（16000 个采样）
        assert engine.transcribe(np.zeros(3200, dtype=np.float32))[0].text == "n=3200"
        assert len(seen_models) == 1              # 子进程常驻复用，不每批重起
    finally:
        engine.close()


def test_local_engine_restarts_after_worker_death(tmp_path):
    """子进程当场死亡（段错误/被杀）只当这一批失败；下一批自动重启，不用人工介入。"""
    spawn, seen_models, settings = _spawn_fake_worker(tmp_path)
    engine = SenseVoiceEngine(settings, spawn=spawn)
    try:
        engine.transcribe(np.zeros(1600, dtype=np.float32))
        with pytest.raises(ASREngineError, match="异常退出"):
            engine.transcribe(np.zeros(1600, dtype=np.float32), sample_rate=8888)
        # 下一批：自动重起子进程，照常出结果
        segs = engine.transcribe(np.zeros(800, dtype=np.float32))
        assert segs[0].text == "n=800"
        assert len(seen_models) == 2
    finally:
        engine.close()


def test_local_engine_wraps_worker_error(tmp_path):
    """子进程报错（ok=false）→ ASREngineError（带原因），不把调用方弄死。"""
    spawn, _, settings = _spawn_fake_worker(tmp_path)
    engine = SenseVoiceEngine(settings, spawn=spawn)
    try:
        with pytest.raises(ASREngineError, match="模型炸了"):
            engine.transcribe(np.zeros(160, dtype=np.float32), sample_rate=9999)
        # 报错不会把子进程带走：下一批照常
        assert engine.transcribe(np.zeros(160, dtype=np.float32))[0].text == "n=160"
    finally:
        engine.close()


def test_local_engine_close_is_idempotent(tmp_path):
    """close() 可重复调（Recorder.stop() 与退出路径都会调），且是终态。"""
    spawn, seen, settings = _spawn_fake_worker(tmp_path)
    engine = SenseVoiceEngine(settings, spawn=spawn)
    engine.transcribe(np.zeros(160, dtype=np.float32))
    engine.close()
    engine.close()                                   # 幂等
    assert engine._proc is None
    # 终态：close 后不再重起子进程（否则 stop() 后晚到的批次会泄一个新的子进程）
    with pytest.raises(ASREngineError, match="已关闭"):
        engine.transcribe(np.zeros(160, dtype=np.float32))
    assert len(seen) == 1, "close() 之后不得再起子进程"


def test_local_engine_close_does_not_wait_for_stuck_worker(tmp_path):
    """识别线程还持着锁（卡在等子进程）：close() 不能无限等 —— 2 秒拿不到锁就强杀。"""
    spawn, _, settings = _spawn_fake_worker(tmp_path)
    engine = SenseVoiceEngine(settings, spawn=spawn)
    engine.transcribe(np.zeros(160, dtype=np.float32))
    engine._lock.acquire()                    # 模拟 transcribe 正在持锁等响应
    try:
        t0 = time.monotonic()
        closer = threading.Thread(target=engine.close, daemon=True)
        closer.start()
        closer.join(timeout=10)
        assert not closer.is_alive(), "close() 被识别线程拖住了"
        assert time.monotonic() - t0 < 8.0
    finally:
        engine._lock.release()
    assert engine._proc is None, "拿不到锁也要把子进程杀掉/丢掉"


def test_worker_serve_handles_bad_lines_and_quit():
    """子进程协议循环：垃圾行/未知操作/quit 都不能把循环搞死。"""
    import io

    from meeting_bot.asr_worker import serve

    class FakeSeg:
        start, end, text = 0.0, 1.25, " Hello world. "

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            assert kwargs["language"] is None, "必须开启自动语种检测"
            assert kwargs["vad_filter"] is True
            return [FakeSeg()], types.SimpleNamespace(language="en")

    pcm = base64.b64encode(np.zeros(1600, dtype="<i2").tobytes()).decode("ascii")
    req = json.dumps({"op": "transcribe", "rate": 16000, "pcm16": pcm})
    lines = ["", "   ", "not json", req, json.dumps({"op": "bogus"}),
             json.dumps({"op": "quit"}), req]
    out = io.StringIO()
    served = {"n": 0}

    def build():
        served["n"] += 1
        return FakeModel()

    serve(build, lines, out)                  # quit 后剩余的行不再处理
    resps = [json.loads(x) for x in out.getvalue().splitlines() if x.strip()]
    assert [r.get("ok") for r in resps] == [True, False]   # 成功一条 + 未知操作一条
    assert resps[0]["segments"] == [{"start": 0.0, "end": 1.25,
                                     "text": "Hello world.", "lang": "en"}]
    assert served["n"] == 1                    # 模型只构建一次（常驻复用）


def test_worker_serve_reports_model_build_failure():
    """模型加载失败：回 ok=false + 原因，下次请求再试（不把子进程打死）。"""
    import io

    from meeting_bot.asr_worker import serve

    pcm = base64.b64encode(np.zeros(160, dtype="<i2").tobytes()).decode("ascii")
    req = json.dumps({"op": "transcribe", "rate": 16000, "pcm16": pcm})
    lines = [req, req]
    out = io.StringIO()
    calls = {"n": 0}

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            return [], types.SimpleNamespace(language="en")

    def build():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("模型下载失败")
        return FakeModel()

    serve(build, lines, out)
    resps = [json.loads(x) for x in out.getvalue().splitlines() if x.strip()]
    assert resps[0]["ok"] is False and "模型下载失败" in resps[0]["error"]
    assert resps[1] == {"ok": True, "segments": []}      # 第二次重试成功
    assert calls["n"] == 2


# ---------------------------------------------------------------------------
# 云端识别（Groq whisper-large-v3-turbo）：全部 mock，不真调接口
# ---------------------------------------------------------------------------
import io
import types
import wave

import httpx
import openai
import pytest

from meeting_bot.asr import (CLOUD_RETRY_BACKOFF, CLOUD_STOP_POLL, CLOUD_TIMEOUT,
                            CloudASREngine, CloudASRError, CloudASRConfigError)
from meeting_bot.config import ConfigError


def _cloud_settings(**overrides):
    """云端模式 Settings（关键字构造：新增字段带默认值，不影响既有位置参数用法）。"""
    from meeting_bot.config import Settings
    base = dict(opencode_base_url="https://x", opencode_api_key="sk-test",
                translate_model="m1", minutes_model="m2",
                output_dir=None, root=None,
                groq_api_key="gsk_test", asr_provider="groq")
    base.update(overrides)
    return Settings(**base)


class FakeTranscriptions:
    """假 audio.transcriptions 资源：记录调用参数，按预设返回或抛错。"""

    def __init__(self, result=None, error: BaseException | None = None):
        self.result = result
        self.error = error
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result


def _install_fake_openai(monkeypatch, transcriptions: FakeTranscriptions) -> list[dict]:
    """把 openai.OpenAI 换成假 client，返回构造参数列表（校验 base_url/timeout 等）。"""
    created: list[dict] = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.audio = types.SimpleNamespace(transcriptions=transcriptions)

    monkeypatch.setattr("meeting_bot.asr.openai.OpenAI", FakeOpenAI)
    return created


def _verbose_json(language="en", segments=None):
    return types.SimpleNamespace(language=language, segments=segments)


def _api_error() -> openai.APIError:
    return openai.APIError("groq down", httpx.Request("POST", "https://api.groq.com"),
                           body=None)


_GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


def _response(status: int) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", _GROQ_URL))


def _status_error(status: int, cls=openai.APIStatusError) -> openai.APIStatusError:
    """构造带 HTTP 状态码的 SDK 异常（真实 SDK 按 status_code 选子类）。"""
    return cls(f"http {status}", response=_response(status), body=None)


def _connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=httpx.Request("POST", _GROQ_URL))


def test_cloud_engine_requires_key(monkeypatch):
    """a. 没有 GROQ_API_KEY（环境变量与 settings 都空）→ ConfigError，不得构造 client。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr.openai.OpenAI",
                        lambda **kw: pytest.fail("缺 key 时不得创建 client"))
    with pytest.raises(ConfigError):
        CloudASREngine(_cloud_settings(groq_api_key=""))


def test_cloud_engine_reads_env_key(monkeypatch):
    """key 可来自环境变量 GROQ_API_KEY（settings 里为空也行）。"""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_from_env")
    created = _install_fake_openai(monkeypatch, FakeTranscriptions(result=_verbose_json()))
    CloudASREngine(_cloud_settings(groq_api_key=""))
    assert created[0]["api_key"] == "gsk_from_env"
    assert created[0]["base_url"] == "https://api.groq.com/openai/v1"
    assert created[0]["max_retries"] == 0
    # 超时必须贴着延迟目标（5-10s）：30s 会让一句卡满半分钟才重试，字幕形同停更
    assert created[0]["timeout"] == CLOUD_TIMEOUT == 10.0


def test_cloud_transcribe_maps_segments(monkeypatch):
    """b. verbose_json → Segment(start/end/text/lang)，空文本过滤。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    tr = FakeTranscriptions(result=_verbose_json("en", [
        # dict 与 attr 两种返回形态都要吃得下（fake client 可能给任一种）
        {"start": 0.0, "end": 1.5, "text": "  Hello world.  "},
        types.SimpleNamespace(start=1.5, end=3.25, text="Second line"),
        {"start": 3.25, "end": 3.5, "text": "   "},          # 空文本 → 过滤
    ]))
    _install_fake_openai(monkeypatch, tr)
    engine = CloudASREngine(_cloud_settings())

    segs = engine.transcribe(np.zeros(32000, dtype=np.float32))

    assert [(s.start, s.end, s.text, s.lang) for s in segs] == [
        (0.0, 1.5, "Hello world.", "en"),
        (1.5, 3.25, "Second line", "en"),
    ]
    assert tr.calls[0]["model"] == "whisper-large-v3"   # 默认模型已换更准的 large-v3
    assert tr.calls[0]["response_format"] == "verbose_json"


def test_cloud_transcribe_retries_then_raises(monkeypatch):
    """c1. APIError 连续 3 次（首次 + 重试 2 次）→ CloudASRError。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr.time.sleep", lambda s: None)   # 不真等退避
    tr = FakeTranscriptions(error=_api_error())
    _install_fake_openai(monkeypatch, tr)
    engine = CloudASREngine(_cloud_settings())

    with pytest.raises(CloudASRError) as ei:
        engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert len(tr.calls) == 3
    assert "云端识别不可用" in str(ei.value)


def test_cloud_transcribe_retries_then_succeeds(monkeypatch):
    """重试机制真的有用：前 2 次失败、第 3 次成功 → 正常返回。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr.time.sleep", lambda s: None)
    tr = FakeTranscriptions(result=_verbose_json("en", [{"start": 0, "end": 1, "text": "ok"}]))
    calls = {"n": 0}
    original = tr.create

    def flaky_create(**kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            tr.calls.append(kwargs)
            raise _api_error()
        return original(**kwargs)

    tr.create = flaky_create
    _install_fake_openai(monkeypatch, tr)
    segs = CloudASREngine(_cloud_settings()).transcribe(np.zeros(16000, dtype=np.float32))
    assert [s.text for s in segs] == ["ok"]
    assert calls["n"] == 3


@pytest.mark.parametrize("bad", [
    types.SimpleNamespace(language="en"),                       # 缺 segments 字段
    _verbose_json("en", None),                                  # segments=None
    _verbose_json("en", []),                                    # 空 segments
    _verbose_json("en", [{"start": "oops", "end": 1, "text": "x"}]),   # 字段类型非法
])
def test_cloud_transcribe_wraps_bad_structure(monkeypatch, bad):
    """c2. 结构异常（缺字段/空 segments/类型非法）也被包装成 CloudASRError。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    tr = FakeTranscriptions(result=bad)
    _install_fake_openai(monkeypatch, tr)
    with pytest.raises(CloudASRError):
        CloudASREngine(_cloud_settings()).transcribe(np.zeros(16000, dtype=np.float32))
    # 结构异常是确定性错误：重试 3 次只是白等 3 秒 + 白耗 3 次配额
    assert len(tr.calls) == 1, tr.calls


def test_cloud_writes_16k_wav(monkeypatch):
    """d. 上传的 file 是 16k 单声道 16bit WAV（wave 解析上传内容）。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    tr = FakeTranscriptions(result=_verbose_json("en", [{"start": 0, "end": 1, "text": "x"}]))
    _install_fake_openai(monkeypatch, tr)
    CloudASREngine(_cloud_settings()).transcribe(np.zeros(3200, dtype=np.float32))

    name, data, mime = tr.calls[0]["file"]
    assert mime == "audio/wav"
    assert name.endswith(".wav")
    with wave.open(io.BytesIO(data), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getnframes() == 3200


def test_encode_wav_clips_out_of_range():
    """超出 [-1,1] 的浮点样本必须削顶（int16 溢出会变成刺耳噪声/负值回绕）。"""
    from meeting_bot.asr import encode_wav
    data = encode_wav(np.array([2.0, -2.0, 0.0], dtype=np.float32))
    with wave.open(io.BytesIO(data), "rb") as wf:
        frames = np.frombuffer(wf.readframes(3), dtype="<i2")
    assert frames.tolist() == [32767, -32767, 0]


def test_cloud_transcribe_real_sdk_shapes(monkeypatch):
    """真实 openai SDK + MockTransport（不联网）：验证请求能被编成 multipart、
    响应 verbose_json 解析出的对象形状与工程里 _field 的取值方式一致。

    这是「不装 key 也能验证 SDK 用法没写错」的护栏：file 三元组形状、response_format、
    端点路径、segments 属性名任何一处写错，本用例都会失败（真调接口才会暴露的错，
    在没有 Groq key 的环境里由它兜住）。
    """
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["content_type"] = request.headers.get("content-type", "")
        captured["body"] = request.read()
        return httpx.Response(200, json={
            "task": "transcribe", "language": "en", "duration": 1.25, "text": " Hello ",
            "segments": [{"id": 0, "seek": 0, "start": 0.0, "end": 1.25, "text": " Hello ",
                          "tokens": [1], "temperature": 0.0, "avg_logprob": -0.1,
                          "compression_ratio": 1.0, "no_speech_prob": 0.01}],
        })

    real_openai = openai.OpenAI
    monkeypatch.setattr("meeting_bot.asr.openai.OpenAI",
                        lambda **kw: real_openai(http_client=httpx.Client(
                            transport=httpx.MockTransport(handler)), **kw))

    segs = CloudASREngine(_cloud_settings()).transcribe(np.zeros(16000, dtype=np.float32))

    assert captured["url"] == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert "multipart/form-data" in captured["content_type"]
    body = captured["body"]
    assert b"verbose_json" in body and b"whisper-large-v3" in body
    assert b"RIFF" in body                     # 上传的确实是 wav
    assert [(s.start, s.end, s.text, s.lang) for s in segs] == [(0.0, 1.25, "Hello", "en")]


def test_cloud_transcribe_auth_error_fails_fast(monkeypatch):
    """M1. key 无效/无权限（401/403）→ CloudASRConfigError，且只请求 1 次。

    原实现对 4xx 也走 3 次退避重试：key 错了重试 3 次既白耗免费配额（20 req/min），
    又把告警推迟 3 秒；且错误被降级成「本批丢弃」的 CloudASRError，用户看不出
    根因是配置。现在升格为 CloudASRConfigError（ConfigError 子类）→ Recorder 据此
    一次性切到本地识别并只告警一次（不再整场没有字幕）。
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr.time.sleep", lambda s: None)
    tr = FakeTranscriptions(error=openai.AuthenticationError(
        "invalid api key", response=_response(401), body=None))
    _install_fake_openai(monkeypatch, tr)

    with pytest.raises(CloudASRConfigError) as ei:
        CloudASREngine(_cloud_settings()).transcribe(np.zeros(16000, dtype=np.float32))

    assert len(tr.calls) == 1, tr.calls
    assert "GROQ_API_KEY" in str(ei.value) and "401" in str(ei.value)


def test_cloud_transcribe_permission_denied_fails_fast(monkeypatch):
    """403（key 无权限）与 401 同处置：ConfigurationError 而非重试。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr.time.sleep", lambda s: None)
    tr = FakeTranscriptions(error=_status_error(403, openai.PermissionDeniedError))
    _install_fake_openai(monkeypatch, tr)

    with pytest.raises(CloudASRConfigError):
        CloudASREngine(_cloud_settings()).transcribe(np.zeros(16000, dtype=np.float32))
    assert len(tr.calls) == 1, tr.calls


@pytest.mark.parametrize("status", [400, 404, 413, 422])
def test_cloud_transcribe_client_errors_fail_fast(monkeypatch, status):
    """M1. 其余确定性 4xx（参数错/模型不存在/音频过大/不可处理）不重试。

    这批错误是「请求本身有问题」，重试 3 次必然同样失败：白耗 3 次配额 + 3 秒。
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr.time.sleep", lambda s: None)
    tr = FakeTranscriptions(error=_status_error(status))
    _install_fake_openai(monkeypatch, tr)

    with pytest.raises(CloudASRError) as ei:
        CloudASREngine(_cloud_settings()).transcribe(np.zeros(16000, dtype=np.float32))

    assert len(tr.calls) == 1, tr.calls
    assert not isinstance(ei.value, ConfigError), "4xx 非 key 类错误不应升格为配置错误"
    assert f"（HTTP {status}）" in str(ei.value)


@pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503])
def test_cloud_transcribe_retryable_status_retries(monkeypatch, status):
    """限速/冲突/请求超时/5xx 仍然退避重试（不能被 M1 的快速失败误伤）。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr.time.sleep", lambda s: None)
    tr = FakeTranscriptions(error=_status_error(status))
    _install_fake_openai(monkeypatch, tr)

    with pytest.raises(CloudASRError) as ei:
        CloudASREngine(_cloud_settings()).transcribe(np.zeros(16000, dtype=np.float32))
    assert len(tr.calls) == 3, tr.calls
    assert "云端识别不可用" in str(ei.value)


def test_cloud_transcribe_retries_connection_errors(monkeypatch):
    """连接失败/超时必须继续重试（M2 重新排序 except 分支后的回归护栏）。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr.time.sleep", lambda s: None)
    tr = FakeTranscriptions(error=_connection_error())
    _install_fake_openai(monkeypatch, tr)

    with pytest.raises(CloudASRError):
        CloudASREngine(_cloud_settings()).transcribe(np.zeros(16000, dtype=np.float32))
    assert len(tr.calls) == 3, tr.calls


def test_cloud_transcribe_backoff_interruptible(monkeypatch):
    """M2. 退避睡眠可被 should_stop 打断：停止后立刻放弃重试，不再空转等 1s+2s。

    变异自查：_sleep_backoff 改回裸 time.sleep(backoff) → 本用例会真的睡满
    CLOUD_RETRY_BACKOFF[0] 秒并安静返回 3 次调用（calls==1 断言失败）。
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    slept: list[float] = []
    monkeypatch.setattr("meeting_bot.asr.time.sleep", lambda s: slept.append(s))
    tr = FakeTranscriptions(error=_api_error())
    _install_fake_openai(monkeypatch, tr)

    with pytest.raises(CloudASRError) as ei:
        CloudASREngine(_cloud_settings()).transcribe(
            np.zeros(16000, dtype=np.float32), should_stop=lambda: True)

    assert "识别被停止" in str(ei.value)
    assert len(tr.calls) == 1, "停止后不得再发请求"
    assert slept == [], "停止信号在首轮轮询就该生效，不应真的睡"
    assert CLOUD_RETRY_BACKOFF[0] > 0


def test_cloud_transcribe_backoff_not_interrupted_when_running(monkeypatch):
    """没有停止信号时退避照旧，且总时长仍是 1s + 2s（切片轮询不改变总等待）。

    用假 time 模块驱动虚拟时钟：既不真睡（秒级测试），又能验证轮询确实按
    deadline 退出（真死循环会由 MAX_SLICES 守卫变成可读失败而不是挂住）。
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    clock = {"t": 0.0}
    slept: list[float] = []
    MAX_SLICES = 100

    def fake_sleep(s):
        assert len(slept) < MAX_SLICES, f"退避轮询未按 deadline 退出：{slept[:5]}…"
        slept.append(s)
        clock["t"] += s

    fake_time = types.SimpleNamespace(sleep=fake_sleep,
                                      monotonic=lambda: clock["t"],
                                      time=lambda: clock["t"])
    monkeypatch.setattr("meeting_bot.asr.time", fake_time)
    tr = FakeTranscriptions(error=_api_error())
    _install_fake_openai(monkeypatch, tr)

    with pytest.raises(CloudASRError):
        CloudASREngine(_cloud_settings()).transcribe(
            np.zeros(16000, dtype=np.float32), should_stop=lambda: False)

    assert len(tr.calls) == 3
    planned = sum(CLOUD_RETRY_BACKOFF)
    # 总等待不短于计划（不偷工减料），且最多超出一个轮询切片（浮点累积 + 跨界那一片）
    assert planned <= sum(slept) <= planned + CLOUD_STOP_POLL + 1e-9, slept
    # 每片都不超过轮询粒度：否则停止信号最多要等一整个 backoff（3s）才生效
    assert max(slept) <= CLOUD_STOP_POLL + 1e-9


def test_normalize_lang_full_names():
    from meeting_bot.asr import _normalize_lang
    assert _normalize_lang("Chinese") == "zh"
    assert _normalize_lang("English") == "en"
    assert _normalize_lang("Spanish") == "es"
    assert _normalize_lang("") == ""


def test_cloud_engine_uses_configurable_model_language_prompt(monkeypatch):
    """模型/语言/领域提示词来自 Settings（large-v3 更准；language/prompt 提升短句与专名准确率）。"""
    from meeting_bot.asr import CloudASREngine
    from meeting_bot.config import Settings as S

    captured = {}

    class _FakeCreate:
        def create(self, **kwargs):
            captured.update(kwargs)
            return {"language": "English",
                    "segments": [{"start": 0.0, "end": 1.0, "text": "hello"}]}

    class _FakeClient:
        def __init__(self, **kw):
            self.audio = type("A", (), {"transcriptions": _FakeCreate()})()

    monkeypatch.setattr("meeting_bot.asr.openai.OpenAI", lambda **kw: _FakeClient(**kw))
    s = S("https://x", "sk-test", "m1", "m2", None, None,
          groq_api_key="gsk_test", asr_provider="groq",
          groq_asr_model="whisper-large-v3", asr_language="en",
          asr_prompt="allergy clinic, immunotherapy")
    eng = CloudASREngine(s)
    eng.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert captured["model"] == "whisper-large-v3"
    assert captured["language"] == "en"
    assert captured["prompt"] == "allergy clinic, immunotherapy"
    assert captured["temperature"] == 0.0


def test_mixed_language_segments_use_cjk_detection():
    """中英混说：英文句不能被标成 zh（否则会跳过翻译），中文句标 zh。"""
    from meeting_bot.asr import _segments_from_response
    resp = {"language": "Chinese", "segments": [
        {"start": 0, "end": 2, "text": "我们先看一下本季度的数据"},
        {"start": 2, "end": 4, "text": "The Saudi market is growing at 7 percent annually"},
        {"start": 4, "end": 6, "text": "Distribution partner confirmed the shipment"},
    ]}
    segs = _segments_from_response(resp)
    assert segs[0].lang == "zh"
    assert segs[1].lang != "zh", "英文句被误判为中文，会跳过翻译"
    assert segs[2].lang != "zh"


# ---------------------------------------------------------------------------
# 配额护栏（Groq 免费层按天限额，余量在响应头 x-ratelimit-*）
# ---------------------------------------------------------------------------
def _install_raw_client(monkeypatch, headers_seq, result=None):
    """假 client：走真实 SDK 的 with_raw_response 路径（头里能读到限速信息）。

    返回 (calls, 构造参数列表)。headers_seq 逐次取（最后一次之后一直沿用末项）。
    """
    import types

    result = result or _verbose_json("en", [{"start": 0, "end": 1, "text": "ok"}])
    calls: list[dict] = []

    def raw_create(**kwargs):
        calls.append(kwargs)
        headers = headers_seq[min(len(calls) - 1, len(headers_seq) - 1)]
        return types.SimpleNamespace(headers=headers, parse=lambda: result)

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.audio = types.SimpleNamespace(transcriptions=types.SimpleNamespace(
                with_raw_response=types.SimpleNamespace(create=raw_create)))

    monkeypatch.setattr("meeting_bot.asr.openai.OpenAI", FakeOpenAI)
    return calls


def _quota_headers(remaining: int, limit: int = 100, reset: str = "24h0m0s") -> dict:
    return {"x-ratelimit-remaining-requests": str(remaining),
            "x-ratelimit-limit-requests": str(limit),
            "x-ratelimit-reset-requests": reset}


def test_cloud_quota_reads_headers_and_warns_once(monkeypatch):
    """余量低于阈值 → 提示**一次**（状态栏），不逐句刷屏；连续调用不再重复提示。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    seq = [_quota_headers(8), _quota_headers(7), _quota_headers(6)]
    _install_raw_client(monkeypatch, seq)
    notices: list[str] = []
    engine = CloudASREngine(_cloud_settings(groq_quota_warn=10), on_notice=notices.append)

    for _ in range(3):
        engine.transcribe(np.zeros(16000, dtype=np.float32))

    assert engine.remaining_requests == 6
    assert engine.request_limit == 100
    assert len(notices) == 1, notices
    assert "仅剩 8 次" in notices[0] and "100" in notices[0]
    assert engine._quota_exhausted is False


def test_cloud_quota_no_warning_when_plenty(monkeypatch):
    """余量充足（> 阈值）→ 不打扰用户；阈值填 0 等于关掉提示。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    _install_raw_client(monkeypatch, [_quota_headers(80)])
    notices: list[str] = []
    engine = CloudASREngine(_cloud_settings(groq_quota_warn=10), on_notice=notices.append)
    engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert notices == []
    assert engine.remaining_requests == 80

    _install_raw_client(monkeypatch, [_quota_headers(1)])
    notices.clear()
    engine = CloudASREngine(_cloud_settings(groq_quota_warn=0), on_notice=notices.append)
    engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert notices == [], "GROQ_QUOTA_WARN=0 应当等于关掉提示"


def test_cloud_quota_exhausted_skips_further_requests(monkeypatch):
    """余量读到 0 → 下一批直接报错（不再白跑 3 次请求 + 3 秒退避），由调用方走回退。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr.time.sleep", lambda s: None)
    calls = _install_raw_client(monkeypatch, [_quota_headers(0)])
    engine = CloudASREngine(_cloud_settings())

    segs = engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert [s.text for s in segs] == ["ok"]        # 这一批本身识别成功了
    assert engine._quota_exhausted is True
    assert len(calls) == 1

    with pytest.raises(CloudASRError, match="额度已用尽"):
        engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert len(calls) == 1, "额度用尽后不得再发请求"


def test_cloud_429_with_zero_remaining_marks_exhausted(monkeypatch):
    """429 响应头里的 remaining=0 也要认：本次就不重试了（省 2 次请求 + 3s 退避）。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr.time.sleep", lambda s: None)
    resp = httpx.Response(429, headers=_quota_headers(0),
                          request=httpx.Request("POST", _GROQ_URL))
    err = openai.APIStatusError("rate limit", response=resp, body=None)
    tr = FakeTranscriptions(error=err)
    _install_fake_openai(monkeypatch, tr)
    engine = CloudASREngine(_cloud_settings())

    with pytest.raises(CloudASRError, match="额度已用尽"):
        engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert len(tr.calls) == 1, "头里已说 remaining=0，再重试 2 次只是白等 3 秒"
    assert engine._quota_exhausted is True
    assert engine.remaining_requests == 0
    with pytest.raises(CloudASRError, match="额度已用尽"):
        engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert len(tr.calls) == 1, "下一批不得再发请求"


def test_cloud_429_without_quota_headers_still_retries(monkeypatch):
    """429 但头里读不到 remaining（服务端没给/假 client）→ 保持老行为：照旧重试 3 次。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr.time.sleep", lambda s: None)
    tr = FakeTranscriptions(error=_status_error(429))
    _install_fake_openai(monkeypatch, tr)
    with pytest.raises(CloudASRError):
        CloudASREngine(_cloud_settings()).transcribe(np.zeros(16000, dtype=np.float32))
    assert len(tr.calls) == 3


def test_cloud_quota_re_enables_after_reset_time(monkeypatch):
    """额度窗口可能是短的（实测 reset 头有 14m24s 这种）：到点要清位重试，不能永久判死。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr.time.sleep", lambda s: None)
    calls = _install_raw_client(monkeypatch, [
        _quota_headers(0, reset="7.66s"),      # 第一次：余量 0，7.66 秒后重置
        _quota_headers(50, reset="23h59m59s"),  # 重置后：又有额度
    ])
    engine = CloudASREngine(_cloud_settings())
    engine.transcribe(np.zeros(16000, dtype=np.float32))    # 这一批成功，但余量归零
    assert engine._quota_exhausted is True
    assert engine._quota_reset_at is not None

    with pytest.raises(CloudASRError, match="额度已用尽"):
        engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert len(calls) == 1

    engine._quota_reset_at = time.monotonic() - 1          # 把时钟拨到重置之后（不真等 7.66 秒）
    segs = engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert [s.text for s in segs] == ["ok"]
    assert len(calls) == 2 and engine._quota_exhausted is False


@pytest.mark.parametrize("text,expected", [
    ("7.66s", 7.66),
    ("14m24s", 14 * 60 + 24),
    ("24h0m0s", 24 * 3600),
    ("1h2m3s", 3600 + 120 + 3),
    ("", None), (None, None), ("问号", None), ("0s", None),
])
def test_parse_reset_seconds(text, expected):
    """解析 x-ratelimit-reset-requests（Groq 的几种写法）；怪值 → None（不崩）。"""
    from meeting_bot.asr import _parse_reset_seconds
    got = _parse_reset_seconds(text)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected)


def test_cloud_quota_headers_missing_is_harmless(monkeypatch):
    """响应头里没有限速字段（假 client / 服务端没给）→ 当未知，不影响识别。"""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    _install_raw_client(monkeypatch, [{}])
    engine = CloudASREngine(_cloud_settings())
    segs = engine.transcribe(np.zeros(16000, dtype=np.float32))
    assert [s.text for s in segs] == ["ok"]
    assert engine.remaining_requests is None
    assert engine._quota_exhausted is False


# ---------------------------------------------------------------------------
# SenseVoice 本地引擎（sherpa-onnx，中英日韩粤，无配额）+ 子进程参数
# ---------------------------------------------------------------------------
import dataclasses as _dc


def test_sense_voice_engine_missing_model_raises(tmp_path):
    """模型文件不在 → 构造就报 ASREngineError（回退链能据此跳过它）。"""
    from meeting_bot.asr import SenseVoiceEngine
    s = _dc.replace(_settings(), sense_voice_model_dir=str(tmp_path / "nope"))
    with pytest.raises(ASREngineError, match="SenseVoice 模型缺失"):
        SenseVoiceEngine(s)


def test_sense_voice_engine_available_after_download(tmp_path):
    from meeting_bot.asr import sense_voice_available
    s = _dc.replace(_settings(), sense_voice_model_dir=str(tmp_path))
    assert sense_voice_available(s) is False
    (tmp_path / "model.int8.onnx").write_bytes(b"x")
    assert sense_voice_available(s) is False, "还缺 tokens.txt"
    (tmp_path / "tokens.txt").write_text("a\n", encoding="utf-8")
    assert sense_voice_available(s) is True


def test_sense_voice_engine_talks_to_worker(tmp_path):
    """SenseVoiceEngine 复用同一套子进程协议（spawn 无参可调用）。"""
    import subprocess as _sp

    from meeting_bot.asr import SenseVoiceEngine

    (tmp_path / "model.int8.onnx").write_bytes(b"x")
    (tmp_path / "tokens.txt").write_text("a\n", encoding="utf-8")
    script = tmp_path / "fake_asr_worker.py"
    script.write_text(_FAKE_WORKER, encoding="utf-8")
    spawns: list[int] = []

    def spawn():
        spawns.append(1)
        return _sp.Popen([sys.executable, str(script)], stdin=_sp.PIPE,
                         stdout=_sp.PIPE, stderr=_sp.DEVNULL, text=True,
                         encoding="utf-8", bufsize=1)

    engine = SenseVoiceEngine(_dc.replace(_settings(), sense_voice_model_dir=str(tmp_path)),
                              spawn=spawn)
    try:
        segs = engine.transcribe(np.zeros(800, dtype=np.float32))
        assert [s.text for s in segs] == ["n=800"]
        assert len(spawns) == 1
    finally:
        engine.close()
    assert engine._proc is None


def test_spawn_worker_passes_engine_args(monkeypatch):
    """_spawn_asr_worker 把 --engine/模型参数原样传给 python -m meeting_bot.asr_worker。"""
    import subprocess as _sp

    from meeting_bot.asr import _spawn_asr_worker

    captured: dict = {}

    class _Popen:
        pid = 4242

        def __init__(self, cmd, **kw):
            captured["cmd"] = cmd
            captured["kw"] = kw

    monkeypatch.setattr("meeting_bot.asr.subprocess.Popen", _Popen)
    monkeypatch.setattr("meeting_bot.asr._worker_stderr_target",
                        lambda: _sp.DEVNULL)
    _spawn_asr_worker("--engine", "sensevoice", "--sense-voice-dir", "D:/m",
                      "--threads", "4", "--language", "auto")
    cmd = captured["cmd"]
    assert cmd[:3] == [sys.executable, "-m", "meeting_bot.asr_worker"]
    assert cmd[3:] == ["--engine", "sensevoice", "--sense-voice-dir", "D:/m",
                       "--threads", "4", "--language", "auto"]


# ---------------------------------------------------------------------------
# SenseVoice 语种标签归一化（中文句必须拿到 zh，否则每句多打一次翻译）
# ---------------------------------------------------------------------------
def test_worker_sense_voice_adapter_normalizes_lang():
    import types as _t

    from meeting_bot.asr_worker import _normalize_lang_tag, _SenseVoiceAdapter

    assert _normalize_lang_tag("<|zh|>") == "zh"
    assert _normalize_lang_tag("<|en|>") == "en"
    assert _normalize_lang_tag("<|yue|>") == "yue"
    assert _normalize_lang_tag("Chinese") == "zh"
    assert _normalize_lang_tag("") == ""
    assert _normalize_lang_tag("<|NEUTRAL|>") == ""       # 非语种标签
    assert _normalize_lang_tag(None) == ""

    class _Res:
        def __init__(self, text, lang):
            self.text, self.lang = text, lang

    class _Stream:
        def __init__(self, text, lang):
            self.result = _Res(text, lang)

        def accept_waveform(self, rate, audio):
            self.accepted = (rate, len(audio))

    class _Rec:
        def __init__(self, text, lang):
            self._text, self._lang = text, lang
            self._s = None

        def create_stream(self):
            self._s = _Stream(self._text, self._lang)
            return self._s

        def decode_stream(self, s):
            pass

    segs, info = _SenseVoiceAdapter(_Rec("好的", "<|zh|>")).transcribe(
        np.zeros(1600, dtype=np.float32))
    assert info.language == "zh"                      # <|zh|> → zh
    assert segs[0].text == "好的" and abs(segs[0].end - 0.1) < 1e-6

    # 标签缺失（或非语种标签）→ 按中文占比兜底判 zh
    _, info2 = _SenseVoiceAdapter(_Rec("今天开会讨论产品", "")).transcribe(
        np.zeros(1600, dtype=np.float32))
    assert info2.language == "zh"
    # 纯英文又没标签 → 未知（交给翻译，绝不乱标 zh）
    _, info3 = _SenseVoiceAdapter(_Rec("hello everyone", "")).transcribe(
        np.zeros(1600, dtype=np.float32))
    assert info3.language == ""
