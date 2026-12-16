# -*- coding: utf-8 -*-
import types

import openai
import pytest

from meeting_bot.translator import (ActionItem, MinutesResult, TranslationError,
                                    Translator, parse_minutes, session_headers)


def _settings():
    from meeting_bot.config import Settings
    return Settings(
        opencode_base_url="https://opencode.ai/zen/go/v1",
        opencode_api_key="sk-test",
        translate_model="deepseek-v4-flash",
        minutes_model="deepseek-v4-pro",
        whisper_model="medium",
        hf_token="",
        output_dir=None,
        root=None,
    )


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeResponse:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


def test_translate_returns_text(monkeypatch):
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        return FakeResponse("  大家好，欢迎参加今天的会议。  ")

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    assert t.translate("Hello everyone.", "en") == "大家好，欢迎参加今天的会议。"
    assert calls[0]["max_tokens"] == 512


def test_translate_retries_then_raises(monkeypatch):
    def fake_create(self, **kwargs):
        raise openai.APIError("boom", request=None, body=None)

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    with pytest.raises(TranslationError):
        t.translate("hello", "en")


def test_thinking_disable_falls_back_on_400(monkeypatch):
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        if "extra_body" in kwargs:
            raise openai.APIError("unsupported", request=None, body=None)
        return FakeResponse("ok")

    # APIError 没有 status_code 属性时按 400 处理走降级路径
    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    t._thinking_disabled_ok = None
    assert t.translate("hi", "en") == "ok"
    assert len(calls) == 2
    assert "extra_body" not in calls[1]


# ---------------------------------------------------------------------------
# 流式翻译（translate_stream）
# ---------------------------------------------------------------------------

class FakeDelta:
    """流式 delta：content 与 reasoning_content 是两条独立通道。"""

    def __init__(self, content=None, reasoning=None):
        self.content = content
        if reasoning is not None:
            self.reasoning_content = reasoning


class FakeStreamChoice:
    def __init__(self, delta):
        self.delta = delta


class FakeStreamChunk:
    def __init__(self, delta):
        self.choices = [FakeStreamChoice(delta)]


def _content_chunk(text):
    return FakeStreamChunk(FakeDelta(content=text))


def _reasoning_chunk(text):
    """thinking 未禁用时接口先流的 reasoning 块（实测 144 块）。"""
    return FakeStreamChunk(FakeDelta(content=None, reasoning=text))


def test_translate_stream_accumulates(monkeypatch):
    """每次 yield 的是**累积**译文（不是增量）→ 面板可以拿它原地替换同一句。"""
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        return [_content_chunk("沙特"), _content_chunk("阿拉伯"), _content_chunk("市场")]

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    t._thinking_disabled_ok = None
    assert list(t.translate_stream("Saudi Arabia market", "en")) == [
        "沙特", "沙特阿拉伯", "沙特阿拉伯市场"]
    # 流式请求必须显式 stream=True，且首次就带 thinking 禁用（否则白等 144 块推理）
    assert calls[0]["stream"] is True
    assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert calls[0]["max_tokens"] == 512


def test_translate_stream_skips_reasoning(monkeypatch):
    """delta.reasoning_content 一律跳过：思考过程绝不能混进译文。"""

    def fake_create(self, **kwargs):
        return [_reasoning_chunk("让我先想想"),
                _reasoning_chunk("地名要保持原文"),
                _content_chunk("沙特"),
                _content_chunk("市场")]

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    t._thinking_disabled_ok = None
    parts = list(t.translate_stream("Saudi market", "en"))
    assert parts == ["沙特", "沙特市场"]          # 只有 content 触发了 yield
    assert "想想" not in "".join(parts)
    assert "地名" not in "".join(parts)


def test_translate_stream_empty_raises(monkeypatch):
    """流正常结束但 content 全空（只有 reasoning / 空串）→ TranslationError。"""

    def fake_create(self, **kwargs):
        return [_reasoning_chunk("只有思考没有答案"), _content_chunk(""), _content_chunk(None)]

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    t._thinking_disabled_ok = None
    with pytest.raises(TranslationError) as excinfo:
        list(t.translate_stream("hello", "en"))
    assert "空内容" in str(excinfo.value)


def test_translate_stream_connection_error_retries(monkeypatch):
    """create 调用抛 APIError（接口不认 thinking）→ 降级重试一次并成功。"""
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        if "extra_body" in kwargs:
            raise openai.APIError("unsupported parameter", request=None, body=None)
        return [_content_chunk("沙特"), _content_chunk("市场")]

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    t._thinking_disabled_ok = None
    assert list(t.translate_stream("Saudi market", "en")) == ["沙特", "沙特市场"]
    assert len(calls) == 2
    assert "extra_body" not in calls[1]          # 第二次降级为普通请求
    assert calls[1]["stream"] is True
    assert t._thinking_disabled_ok is False      # 状态位复用：后续请求不再带 thinking


def test_translate_stream_midstream_error_no_retry(monkeypatch):
    """流中途断开不重试（半句已上屏，重试会重放前缀）→ 抛 TranslationError。"""
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)

        def _broken_stream():
            yield _content_chunk("沙特")
            raise openai.APIError("connection reset", request=None, body=None)

        return _broken_stream()

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    t._thinking_disabled_ok = False              # 跳过降级路径，只看流中断语义
    got = []
    with pytest.raises(TranslationError) as excinfo:
        for part in t.translate_stream("Saudi market", "en"):
            got.append(part)
    assert got == ["沙特"]                        # 已产出的部分由调用方决定去留
    assert len(calls) == 1                        # 未重试
    assert "流中断" in str(excinfo.value)


def test_translate_stream_with_context(monkeypatch):
    """带会议上下文：user 消息用【上文参考】/【待翻译】分节，且上下文原样可见。

    分节标记是两个需求的落点：
    * 上文参考给模型做术语 / 人名统一 + 口音错字的上下文纠错；
    * 【待翻译】把待译文本明确隔开，避免模型把上文一起翻出来。
    """
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        if kwargs.get("stream"):
            return [_content_chunk("沙特"), _content_chunk("市场")]
        return FakeResponse("沙特市场")

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    t._thinking_disabled_ok = None
    ctx = "原文：We met in Riad last week\n译文：上周我们在利雅得见过"

    assert list(t.translate_stream("Saudi market", "en", context=ctx)) == ["沙特", "沙特市场"]
    user = calls[0]["messages"][1]["content"]
    assert "【上文参考" in user
    assert "【待翻译】" in user
    assert ctx in user                       # 上下文原样传入（不截断/不改写）
    assert user.endswith("Saudi market")      # 待译文本在最后，紧贴【待翻译】
    # 系统提示词第 9 条：统一术语/人名 + 按上下文纠口音错字
    system = calls[0]["messages"][0]["content"]
    assert "口音" in system and "术语" in system

    # 非流式同一条构造路径（stop() 补译也用 context）
    assert t.translate("Saudi market", "en", context=ctx) == "沙特市场"
    plain_user = calls[1]["messages"][1]["content"]
    assert ctx in plain_user and "【待翻译】" in plain_user

    # 不传 context：与旧版完全一致（不带分节标记，也不留空壳标题）
    t.translate("Saudi market", "en")
    no_ctx = calls[2]["messages"][1]["content"]
    assert "【上文参考" not in no_ctx and "【待翻译】" not in no_ctx
    assert no_ctx.endswith("Saudi market")


def test_system_translate_prompt_covers_meeting_context(monkeypatch):
    """提示词：会议语境 + 识别错字/医学术语/数字/产品名等核心要求必须在（精简版也要有）。

    背景：旧版 176 token/次，一场 16 分钟的会单是重发它就 2.8 万 token（占全部
    翻译 token 的 85%）→ 精简到 ~70 token；用字可改，但这几条要求不得丢。
    """
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        return FakeResponse("ok")

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    t.translate("hello", "en")
    system = calls[0]["messages"][0]["content"]
    assert "只输出译文" in system                 # 核心要求不得退化
    for keyword in ("医疗", "识别错字", "医学术语", "数字", "产品名", "地名"):
        assert keyword in system, keyword
    assert len(system) <= 220, f"系统提示词不得再胀：现 {len(system)} 字"



def test_parse_minutes_valid_json():
    raw = ('{"title": "周会", "summary": "讨论了产品发布", "key_points": ["定价"],'
    '"decisions": ["下月发布"], "action_items": [{"task": "写方案", "owner": "张三", "due": "10/20"}],'
    '"open_questions": ["渠道确认"]}')
    m = parse_minutes(raw)
    assert isinstance(m, MinutesResult)
    assert m.title == "周会"
    assert m.action_items[0] == ActionItem(task="写方案", owner="张三", due="10/20")


def test_parse_minutes_falls_back_on_bad_json():
    m = parse_minutes("这不是 JSON，是纯文本纪要。")
    assert m.title == "会议纪要"
    assert m.summary == "这不是 JSON，是纯文本纪要。"


def test_translate_empty_choices_raises_translation_error(monkeypatch):
    """响应结构异常（choices 为空）必须降级为 TranslationError，不泄漏 IndexError。"""

    class EmptyChoicesResponse:
        choices = []

    def fake_create(self, **kwargs):
        return EmptyChoicesResponse()

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    with pytest.raises(TranslationError) as excinfo:
        t.translate("hello", "en")
    # 保留 from e 因果链
    assert isinstance(excinfo.value.__cause__, IndexError)


def test_translate_none_choices_raises_translation_error(monkeypatch):
    """choices=None 必须降级为 TranslationError，不得泄漏 TypeError（Critical-1 的一半）。

    接口字段缺失时 ``resp.choices[0]`` 抛
    TypeError("'NoneType' object is not subscriptable")。修复前 translator 的异常包裹
    元组不含 TypeError → 异常直穿 stop() 的 ``except TranslationError`` →
    export_all 整段被跳过（整场会议零产物）。本用例锁死该包裹。
    """

    class NoneChoicesResponse:
        choices = None

    def fake_create(self, **kwargs):
        return NoneChoicesResponse()

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    with pytest.raises(TranslationError) as excinfo:
        t.translate("hello", "en")
    assert isinstance(excinfo.value.__cause__, TypeError)   # 保留 from e 因果链


def test_translator_sets_opencode_session_header(monkeypatch):
    """OpenCode Go 缺 x-opencode-session 头会直接 400（MissingSessionID），客户端必须带上。"""
    monkeypatch.delenv("OPENCODE_SESSION_ID", raising=False)
    t = Translator(_settings())
    headers = {k.lower(): v for k, v in t._client.default_headers.items()}
    assert headers.get("x-opencode-session")


def test_session_id_can_be_overridden_by_env(monkeypatch):
    monkeypatch.setenv("OPENCODE_SESSION_ID", "fixed-session-123")
    assert session_headers() == {"x-opencode-session": "fixed-session-123"}


def test_session_headers_ignores_blank_env(monkeypatch):
    monkeypatch.setenv("OPENCODE_SESSION_ID", "   ")
    assert session_headers()["x-opencode-session"].startswith("meeting-bot-")


def test_minutes_embeds_transcript_without_format_crash(monkeypatch):
    """回归：模板含 JSON 花括号，用 str.format 会抛 KeyError('"title"')，纪要曾全线不可用。"""
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        return FakeResponse('{"title": "周会", "summary": "讨论了定价", "key_points": [],'
                            '"decisions": [], "action_items": [], "open_questions": []}')

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    m = t.minutes("# 会议逐字稿：周会\n原文：hello\n译文：你好")
    assert m.title == "周会"
    prompt = calls[0]["messages"][1]["content"]
    assert "{transcript}" not in prompt
    assert "原文：hello" in prompt
    assert '"key_points"' in prompt      # JSON 示例模板原样保留
    assert calls[0]["model"] == "deepseek-v4-pro"


def test_minutes_truncates_long_transcript(monkeypatch):
    """超长逐字稿只取尾部 18 万字符，避免请求体过大。"""
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        return FakeResponse('{"title": "t", "summary": "s"}')

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    t.minutes("A" * 200000 + "TAIL")
    prompt = calls[0]["messages"][1]["content"]
    assert len(prompt) < 200000
    assert prompt.endswith("TAIL")


# ---------------------------------------------------------------------------
# 纪要模板：standard / action_first / bilingual 三套 prompt
# ---------------------------------------------------------------------------

def _minutes_prompt(monkeypatch, template: str) -> str:
    """跑一次 minutes(template=…)，返回发给模型的 user prompt。"""
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        return FakeResponse('{"title": "t", "summary": "s"}')

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    Translator(_settings()).minutes("# 会议逐字稿：周会\n原文：hello", template=template)
    return calls[0]["messages"][1]["content"]


def test_minutes_default_template_is_standard(monkeypatch):
    """不传 template → 与旧 prompt 逐字节一致（零行为变化）。"""
    from meeting_bot.translator import MINUTES_PROMPT
    prompt = _minutes_prompt(monkeypatch, "standard")
    assert prompt == MINUTES_PROMPT.replace("{transcript}", "# 会议逐字稿：周会\n原文：hello")


def test_minutes_action_first_prompt_puts_actions_first(monkeypatch):
    """action_first：明确要求先输出行动项，且字段顺序把 action_items 提前。"""
    prompt = _minutes_prompt(monkeypatch, "action_first")
    assert "先输出行动项" in prompt
    assert prompt.index('"action_items"') < prompt.index('"summary"'), "字段顺序没提前"
    assert '"open_questions"' in prompt            # JSON 结构不变，parse_minutes 照样能解析
    assert "双语" not in prompt


def test_minutes_bilingual_prompt_asks_for_two_languages(monkeypatch):
    """bilingual：要求每个字段「中文 / English」并列。"""
    prompt = _minutes_prompt(monkeypatch, "bilingual")
    assert "双语" in prompt and "English" in prompt
    assert " / " in prompt                          # 双语分隔符示例
    assert "先输出行动项" not in prompt


def test_minutes_standard_prompt_has_no_other_template_keywords(monkeypatch):
    """standard 不得混入另两套模板的指令（模板之间必须互相排斥）。"""
    prompt = _minutes_prompt(monkeypatch, "standard")
    assert "先输出行动项" not in prompt
    assert "双语" not in prompt
    assert "English" not in prompt


def test_minutes_unknown_template_falls_back_to_standard(monkeypatch):
    """未知模板名（配置被绕过/替身传 None）回落标准，不炸、不静默变成双语。"""
    from meeting_bot.translator import MINUTES_PROMPT
    for bad in ("", None, "Action-Items", "english"):
        prompt = _minutes_prompt(monkeypatch, bad)
        assert prompt == MINUTES_PROMPT.replace("{transcript}", "# 会议逐字稿：周会\n原文：hello")


def test_polish_uses_polish_prompt_and_returns_text(monkeypatch):
    """中文润色走独立 system prompt（纠错字/补标点），不是翻译 prompt。"""
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        return FakeResponse("要走流程，这个不能跳过。")

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    out = t.polish("要走流程,这个不能跳过", context="原文：先审批\n译文：先审批")
    assert "要走流程" in out
    system = calls[0]["messages"][0]["content"]
    assert "整理" in system and "标点" in system
    assert "翻译" not in system.split("整理器")[0] or "整理器" in system


# ---------------------------------------------------------------------------
# token 用量统计（接口回报 usage 才计入；省 token 的度量手段）
# ---------------------------------------------------------------------------
class _Usage:
    def __init__(self, prompt=100, completion=20):
        self.prompt_tokens = prompt
        self.completion_tokens = completion


class _UsageChunk:
    """流末尾的 usage 块：choices 为空、只带 usage（OpenAI 兼容流式约定）。"""

    def __init__(self, usage):
        self.choices = []
        self.usage = usage


def test_chat_records_usage_tokens(monkeypatch):
    """非流式（translate / polish / 纪要）从响应 usage 累计 token。"""
    def fake_create(self, **kwargs):
        resp = FakeResponse("ok")
        resp.usage = _Usage(120, 30)
        return resp

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    assert t.translate("hello", "en") == "ok"
    assert t.polish("你好") == "ok"
    u = t.usage_summary()
    assert (u["requests"], u["prompt_tokens"], u["completion_tokens"]) == (2, 240, 60)
    assert u["total_tokens"] == 300


def test_usage_missing_or_broken_is_harmless(monkeypatch):
    """接口没回 usage（或结构怪）：统计跳过，翻译照常——统计不能反噬主流程。"""
    def fake_create(self, **kwargs):
        resp = FakeResponse("ok")
        resp.usage = types.SimpleNamespace(prompt_tokens="oops", completion_tokens=None)
        return resp

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    assert t.translate("hi", "en") == "ok"
    u = t.usage_summary()
    assert u["requests"] == 1 and u["prompt_tokens"] == 0 and u["total_tokens"] == 0


def test_stream_usage_collected_from_final_chunk(monkeypatch):
    """流式翻译：请求带 stream_options(include_usage)，从末块 usage 累计。"""
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        return [_content_chunk("沙特"), _content_chunk("市场"),
                _UsageChunk(_Usage(90, 15))]

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    t._thinking_disabled_ok = False
    assert list(t.translate_stream("Saudi market", "en")) == ["沙特", "沙特市场"]
    assert calls[0]["stream_options"] == {"include_usage": True}
    u = t.usage_summary()
    assert (u["requests"], u["prompt_tokens"], u["completion_tokens"]) == (1, 90, 15)


def test_stream_options_unsupported_degrades(monkeypatch):
    """接口不认 stream_options（400 类）→ 去掉它重试并记住（之后不再白撞）。"""
    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        if "stream_options" in kwargs:
            raise openai.APIError("stream_options unsupported", request=None, body=None)
        return [_content_chunk("ok")]

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    t = Translator(_settings())
    t._thinking_disabled_ok = False
    assert list(t.translate_stream("x", "en")) == ["ok"]
    assert len(calls) == 2 and "stream_options" not in calls[1]
    assert t._stream_usage_ok is False
    list(t.translate_stream("y", "en"))           # 后续请求不再带 stream_options
    assert len(calls) == 3 and "stream_options" not in calls[2]


def test_transient_rate_limit_does_not_disable_thinking_or_usage(monkeypatch):
    """429 限速是瞬时错：走退避重试，**不能**把 thinking 禁用/usage 统计当成参数问题永久关掉。"""
    import httpx

    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            resp = httpx.Response(429, request=httpx.Request("POST", "https://x"))
            raise openai.RateLimitError("rate limited", response=resp, body=None)
        return [_content_chunk("ok")]

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    monkeypatch.setattr("meeting_bot.translator.time.sleep", lambda s: None)
    t = Translator(_settings())
    t._thinking_disabled_ok = None
    assert list(t.translate_stream("x", "en")) == ["ok"]

    assert len(calls) == 2
    assert calls[1]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert calls[1]["stream_options"] == {"include_usage": True}
    assert t._thinking_disabled_ok is True
    assert t._stream_usage_ok is True


def test_param_error_degrade_only_when_unknown(monkeypatch):
    """已确认支持过的参数（flag=True）不再因一次报错被翻成 False。"""
    import httpx

    calls = []

    def fake_create(self, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            resp = httpx.Response(400, request=httpx.Request("POST", "https://x"))
            raise openai.BadRequestError("bad request", response=resp, body=None)
        return [_content_chunk("ok")]

    monkeypatch.setattr("openai.resources.chat.completions.Completions.create", fake_create)
    monkeypatch.setattr("meeting_bot.translator.time.sleep", lambda s: None)
    t = Translator(_settings())
    t._thinking_disabled_ok = True        # 已知支持
    t._stream_usage_ok = True             # 已知支持
    assert list(t.translate_stream("x", "en")) == ["ok"]
    assert len(calls) == 2
    # 两个参数都保留（不降级），且仍带 thinking / stream_options
    assert calls[1]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert calls[1]["stream_options"] == {"include_usage": True}
    assert t._thinking_disabled_ok is True and t._stream_usage_ok is True
