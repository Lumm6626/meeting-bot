# -*- coding: utf-8 -*-
"""Deepgram 云端识别 adapter（全部 mock，不真调接口）。

对照行为契约：
- 免费 $200 一次性额度、按分钟计费 → 逐句上传不再受请求数配额限制；
- 响应优先取 utterances（Deepgram 自带的停顿切句），没有就退回 channel 替代文本；
- 每句语种：中文为主标 zh（跳过翻译），其余用检测语种；
- 失败分类：401/403 → CloudASRConfigError（改配置）；429/5xx/网络 → 重试一次；
  其余 4xx 是确定性错误 → 不重试直接 CloudASRError；缺 key → ConfigError。
"""
import json

import httpx
import pytest

from meeting_bot.asr import CloudASRConfigError, CloudASRError
from meeting_bot.asr_deepgram import DeepgramASREngine
from meeting_bot.config import ConfigError
import numpy as np


def _settings(**over):
    from meeting_bot.config import Settings
    base = dict(opencode_base_url="https://x", opencode_api_key="sk-test",
                translate_model="m1", minutes_model="m2", whisper_model="medium",
                hf_token="", output_dir=None, root=None, deepgram_api_key="dg_test")
    base.update(over)
    return Settings(**base)


class _Handler:
    """httpx.MockTransport 处理器：记录请求，按序回响应（最后一个重复使用）。"""

    def __init__(self, responses=None, error=None):
        self.requests = []
        self.responses = list(responses or [])
        self.error = error

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        if len(self.responses) > 1:
            return self.responses.pop(0)
        return self.responses[0]


def _engine(handler, **over):
    client = httpx.Client(base_url="https://api.deepgram.com",
                          transport=httpx.MockTransport(handler), timeout=5)
    return DeepgramASREngine(_settings(**over), client=client)


def _body(utterances=None, transcript="Hello world.", detected="en"):
    alt = {"transcript": transcript,
           "words": [{"word": "Hello", "start": 0.1, "end": 0.5},
                     {"word": "world.", "start": 0.6, "end": 1.0}]}
    body = {"results": {"channels": [{"detected_language": detected,
                                      "alternatives": [alt]}]}}
    if utterances is not None:
        body["results"]["utterances"] = utterances
    return body


def _json(body, status=200):
    return httpx.Response(status, content=json.dumps(body).encode("utf-8"),
                          headers={"content-type": "application/json"})


def test_missing_key_raises_config_error(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="DEEPGRAM_API_KEY"):
        DeepgramASREngine(_settings(deepgram_api_key=""))


def test_transcribe_maps_utterances_and_sends_auth(monkeypatch):
    """成功路径：utterances → Segment（带时间与语种），请求带 Token 头与关键参数。"""
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    body = _body(utterances=[
        {"start": 0.0, "end": 2.2, "transcript": " We need to check the pricing. "},
        {"start": 2.5, "end": 4.0, "transcript": "我们在看沙特市场"},
    ])
    h = _Handler([_json(body)])
    eng = _engine(h)
    segs = eng.transcribe(np.zeros(16000 * 4, dtype=np.float32))

    assert [(s.start, s.end, s.text, s.lang) for s in segs] == [
        (0.0, 2.2, "We need to check the pricing.", "en"),
        (2.5, 4.0, "我们在看沙特市场", "zh"),          # 中文为主 → zh（跳过翻译）
    ]
    req = h.requests[0]
    assert req.method == "POST" and str(req.url).startswith("https://api.deepgram.com/v1/listen")
    assert req.headers["authorization"] == "Token dg_test"
    assert req.headers["content-type"] == "audio/wav"
    params = dict(req.url.params)
    assert params["model"] == "nova-3"
    assert params["language"] == "en"
    assert params["smart_format"] == "true"
    assert params["utterances"] == "true"


def test_transcribe_falls_back_to_channel_alternative(monkeypatch):
    """没有 utterances（或为空）→ 回到 channel.alternatives 文本 + words 时间轴。"""
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    h = _Handler([_json(_body(utterances=[], transcript="Only a line.", detected="en"))])
    segs = _engine(h).transcribe(np.zeros(16000, dtype=np.float32))
    assert [(s.start, s.end, s.text) for s in segs] == [(0.1, 1.0, "Only a line.")]


def test_transcribe_empty_transcript_returns_empty(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    h = _Handler([_json(_body(utterances=[], transcript="   "))])
    assert _engine(h).transcribe(np.zeros(16000, dtype=np.float32)) == []


def test_bad_structure_raises_cloud_error(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    h = _Handler([_json({"noresults": True})])
    with pytest.raises(CloudASRError, match="results"):
        _engine(h).transcribe(np.zeros(16000, dtype=np.float32))


def test_401_raises_config_error_without_retry(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    h = _Handler([httpx.Response(401, text="bad key")])
    with pytest.raises(CloudASRConfigError, match="DEEPGRAM_API_KEY"):
        _engine(h).transcribe(np.zeros(16000, dtype=np.float32))
    assert len(h.requests) == 1


def test_400_is_deterministic_no_retry(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    h = _Handler([httpx.Response(400, text="bad param")])
    with pytest.raises(CloudASRError, match="HTTP 400"):
        _engine(h).transcribe(np.zeros(16000, dtype=np.float32))
    assert len(h.requests) == 1


def test_429_retries_then_succeeds(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr_deepgram.time.sleep", lambda s: None)
    h = _Handler([httpx.Response(429, text="rate limited"),
                  _json(_body(utterances=[{"start": 0.0, "end": 1.0, "transcript": "ok"}]))])
    segs = _engine(h).transcribe(np.zeros(16000, dtype=np.float32))
    assert [s.text for s in segs] == ["ok"]
    assert len(h.requests) == 2


def test_connection_error_retries_then_raises(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setattr("meeting_bot.asr_deepgram.time.sleep", lambda s: None)
    h = _Handler(error=httpx.ConnectError("boom"))
    with pytest.raises(CloudASRError, match="云端识别不可用"):
        _engine(h).transcribe(np.zeros(16000, dtype=np.float32))
    assert len(h.requests) == 2


def test_should_stop_breaks_backoff(monkeypatch):
    """停止信号只打断**退避**，不能在首轮就拒发（否则收尾批永远发不出去）。

    回归点：Recorder 收尾时先置 _stop 再 flush 尾部语句 → 收尾批必然带
    should_stop()==True 进来。若 attempt 0 就当成「已停止」直接报错，每场会
    丢最后一句、还会误触发回退链降级。
    """
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    h = _Handler([httpx.Response(429, text="limited")])
    eng = _engine(h)
    with pytest.raises(CloudASRError, match="停止"):
        eng.transcribe(np.zeros(16000, dtype=np.float32), should_stop=lambda: True)
    assert len(h.requests) == 1, "首轮必须照发请求；停止信号只拦住重试"


def test_should_stop_ignored_on_first_attempt(monkeypatch):
    """收尾批（should_stop 恒 True）：照样发请求并返回结果。"""
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    h = _Handler([_json(_body(utterances=[{"start": 0.0, "end": 1.0,
                                           "transcript": "tail line"}]))])
    segs = _engine(h).transcribe(np.zeros(16000, dtype=np.float32),
                                 should_stop=lambda: True)
    assert [s.text for s in segs] == ["tail line"]
    assert len(h.requests) == 1


def test_detected_language_multi_is_treated_as_unknown(monkeypatch):
    """detected_language='multi' 不是语种（别把字幕前缀弄成 mu）；utterance 自带 language 优先。"""
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    body = _body(utterances=[
        {"start": 0.0, "end": 1.0, "transcript": "Hello there"},
        {"start": 1.0, "end": 2.0, "transcript": "Hola amigos", "language": "es"},
        {"start": 2.0, "end": 3.0, "transcript": "今天开会"},
    ], detected="multi")
    segs = _engine(_Handler([_json(body)])).transcribe(np.zeros(16000 * 3, dtype=np.float32))
    assert [s.lang for s in segs] == ["", "es", "zh"]


class _LangBody:
    def __init__(self, text):
        self.text = text


def _lang_handler(seq):
    """按序回响应：每项是 (是否为空, 文本)。用 request 的 language 记下每次请求语种。"""
    langs: list[str] = []
    queue = list(seq)

    def handler(request: httpx.Request) -> httpx.Response:
        langs.append(dict(request.url.params).get("language", ""))
        empty, text = queue.pop(0) if len(queue) > 1 else queue[0]
        if empty:
            return _json(_body(utterances=[], transcript="   "))
        return _json(_body(utterances=[{"start": 0.0, "end": 1.0, "transcript": text}]))

    return handler, langs


def _engine_from_handler(handler, **over):
    client = httpx.Client(base_url="https://api.deepgram.com",
                          transport=httpx.MockTransport(handler), timeout=5)
    return DeepgramASREngine(_settings(**over), client=client)


def test_language_adapts_to_zh_when_primary_en_is_empty(monkeypatch):
    """中文会议：最近 5 句里 3 句只有 zh 能出字 → 本场主语种切成 zh（之后不再双倍请求）。"""
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    handler, langs = _lang_handler([
        (True, ""), (False, "在考虑的产品"),        # 第 1 句：en 空 → zh 出字（alt 1）
        (False, "Kind of"),                       # 第 2 句：英文插话（primary 1，不清零）
        (True, ""), (False, "因为那些比较个别的"),    # 第 3 句：alt 2
        (True, ""), (False, "我们不需要开新的人"),     # 第 4 句：alt 3 → 切 zh
        (False, "好")                             # 第 5 句：直接 zh（单请求）
    ])
    eng = _engine_from_handler(handler, deepgram_language="en")
    audio = np.zeros(16000, dtype=np.float32)

    assert [s.text for s in eng.transcribe(audio)] == ["在考虑的产品"]
    assert [s.text for s in eng.transcribe(audio)] == ["Kind of"]
    assert [s.text for s in eng.transcribe(audio)] == ["因为那些比较个别的"]
    assert eng._language == "en", "窗口里才 2 句 alt，还没到阈值"
    assert [s.text for s in eng.transcribe(audio)] == ["我们不需要开新的人"]
    assert eng._language == "zh", "窗口里 3 句 alt → 本场主语种切成 zh"
    assert [s.text for s in eng.transcribe(audio)] == ["好"]
    assert langs == ["en", "zh", "en", "en", "zh", "en", "zh", "zh"], f"切过去后不该再双倍请求：{langs}"


def test_language_adaptation_not_triggered_by_occasional_chinese(monkeypatch):
    """英文会议偶尔夹一两句中文：窗口里 alt 到不了阈值 3 → 不会误把整场切成 zh。"""
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    handler, langs = _lang_handler([
        (True, ""), (False, "中文一句"),        # alt 1
        (False, "english line"),              # primary
        (True, ""), (False, "中文一句"),        # alt 2
        (False, "english again"),             # primary
        (False, "more english"),              # primary
        (True, ""), (False, "中文一句"),        # alt 3 → 窗口含前 4 句 + 本句（alt）
    ])
    eng = _engine_from_handler(handler, deepgram_language="en")
    a = np.zeros(16000, dtype=np.float32)
    assert [s.text for s in eng.transcribe(a)] == ["中文一句"]
    assert [s.text for s in eng.transcribe(a)] == ["english line"]
    assert [s.text for s in eng.transcribe(a)] == ["中文一句"]
    assert [s.text for s in eng.transcribe(a)] == ["english again"]
    assert [s.text for s in eng.transcribe(a)] == ["more english"]
    assert eng._language == "en", "窗口里 alt 不足 3 句，不该切换主语种"
    assert langs == ["en", "zh", "en", "en", "zh", "en", "en"]


def test_language_adaptation_disabled_for_explicit_other_language(monkeypatch):
    """配置成 multi 之类时不做 en↔zh 猜测（不熟悉的语种不乱换）。"""
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    handler, langs = _lang_handler([(True, "")])
    eng = _engine_from_handler(handler, deepgram_language="multi")
    assert eng.transcribe(np.zeros(16000, dtype=np.float32)) == []
    assert langs == ["multi"], "只按配置的语种试一次"
