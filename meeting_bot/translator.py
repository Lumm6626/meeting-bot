# -*- coding: utf-8 -*-
"""翻译与纪要生成：调用 OpenCode Go（OpenAI 兼容接口）。"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Iterator

import openai

from .config import Settings


class TranslationError(Exception):
    """翻译接口不可用（重试后仍失败）。"""


def session_headers() -> dict[str, str]:
    """OpenCode Go 路由所需请求头。

    接口对缺少 ``x-opencode-session`` 的请求直接返回 400
    （``MissingSessionID``：「cannot be routed efficiently」），
    翻译/纪要会全线不可用。会话 ID 仅用于服务端路由，取进程级随机值即可；
    需要固定值（例如复现问题）时可用环境变量 ``OPENCODE_SESSION_ID`` 覆盖。
    """
    sid = (os.getenv("OPENCODE_SESSION_ID") or "").strip()
    return {"x-opencode-session": sid or f"meeting-bot-{uuid.uuid4().hex[:8]}"}


@dataclass
class ActionItem:
    task: str
    owner: str = ""
    due: str = ""


@dataclass
class MinutesResult:
    title: str
    summary: str
    key_points: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    action_items: list[ActionItem] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)


SYSTEM_POLISH = (
    "你是中文会议转写整理器。输入是语音识别的中文口语文本，可能有同音错别字、"
    "缺标点、重复和口头禅。任务：整理成通顺、带标点的简体中文。"
    "要求：1) 只输出整理后的正文，不要解释；2) 修正明显的同音/近音错别字"
    "（结合上文语境），不确定的保持原样；3) 补全标点、去掉无意义重复与语气词；"
    "4) 不得增删事实、数字、人名、产品名；5) 中英夹杂的英文术语保留原文。"
)

# 精简版系统提示（2026-12 实测：旧版 176 token/次，一场 16 分钟的会光是重发它就要
# 2.8 万 token ≈ 全部翻译 token 的 85% → 压到 ~70 token，效果等价）
SYSTEM_TRANSLATE = (
    "你是会议实时翻译：把发言（医疗/商务会议）译成简体中文，只输出译文，不要解释或前缀。"
    "人名/产品名/数字/金额日期照原样，医学术语译准（不确定则保留原文），"
    "地名公司名用通行中文名，口语译自然，中文输入原样输出；"
    "可参考上文统一术语并纠正口音/识别错字。"
)

CONTEXT_HEADER = "【上文参考（用于统一术语/人名并修正识别错字）】"
TARGET_HEADER = "【待翻译】"


def build_user_message(text: str, lang: str = "", context: str = "") -> str:
    """构造 user 消息：有会议上文参考时用分节标记把「参考」与「待译」隔开。

    标记不是装饰：同一条消息里混两段文本时，模型很容易把上文参考当成待译内容
    一起译出来（译文开头冒出上一句）。显式的【上文参考】/【待翻译】抬头把两者
    划开，口音重的句子能稳定复用上文的术语 / 人名，并按上下文纠正识别错字。

    无 context 时与旧版完全一致（``（原文语种：xx）`` + 待译文本），保证不传
    context 的调用方零行为变化。
    """
    src = f"（原文语种：{lang}）" if lang and lang != "zh" else ""
    ctx = (context or "").strip()
    if not ctx:
        return f"{src}\n{text}"
    # 带上文参考时不再叠「原文语种」前缀：参考里的原文本身就是语种线索，
    # 多一行前缀只会把待译文本推远、增加首 token 延迟。
    return f"{CONTEXT_HEADER}\n{ctx}\n{TARGET_HEADER}\n{text}"


MINUTES_PROMPT = """你是资深会议记录助理。根据下面的会议逐字稿，生成会议纪要。
严格输出 JSON，不要输出其他内容，格式：
{"title": "会议主题", "summary": "3-5句概要",
 "key_points": ["讨论要点1"],
 "decisions": ["结论1"],
 "action_items": [{"task": "任务", "owner": "责任人", "due": "截止时间（无则留空）"}],
 "open_questions": ["待跟进问题1"]}

逐字稿：
{transcript}"""


# action_first：JSON 字段与 standard 完全相同，只调「顺序 + 侧重」——先输出行动项，
# 且行动项必须写成可执行动作（谁 + 做什么 + 何时），避免被讨论要点吞掉。
MINUTES_ACTION_FIRST_PROMPT = """你是资深会议记录助理。根据下面的会议逐字稿，生成会议纪要。
严格输出 JSON，不要输出其他内容，格式（注意字段顺序：先输出行动项）：
{"title": "会议主题",
 "action_items": [{"task": "任务", "owner": "责任人", "due": "截止时间（无则留空）"}],
 "summary": "3-5句概要",
 "key_points": ["讨论要点1"],
 "decisions": ["结论1"],
 "open_questions": ["待跟进问题1"]}

要求：
1) 先输出行动项（action_items），逐条写清做什么、谁负责（owner，逐字稿没提到的留空）、
   截止时间（due，没提到的留空）；
2) 行动项只写具体的可执行动作（谁做什么、何时要），不要把讨论要点或结论写进行动项；
3) summary 只概括结论与影响，不重复行动项；
4) 逐字稿没有行动项时输出空数组 []，不要编造。

逐字稿：
{transcript}"""


# bilingual：JSON 结构与 standard 相同（parse_minutes 不感知模板），但每个字段的
# 文本本身是「中文 / English」双语，方便外方参会人直接读纪要。
MINUTES_BILINGUAL_PROMPT = """你是资深会议记录助理。根据下面的会议逐字稿，生成中英双语（中文 / English）的会议纪要。
严格输出 JSON，不要输出其他内容，格式：
{"title": "会议主题 / Meeting topic",
 "summary": "3-5句概要 / 3-5 sentence summary",
 "key_points": ["讨论要点1 / Key point 1"],
 "decisions": ["结论1 / Decision 1"],
 "action_items": [{"task": "任务 / Task", "owner": "责任人", "due": "截止时间（无则留空）"}],
 "open_questions": ["待跟进问题1 / Open question 1"]}

要求：
1) 每个字段的内容都输出双语文本：先中文，再英文（English），用 " / " 分隔（例：
   "已确认下周发货 / Shipment confirmed for next week"）；
2) title 同样双语，标题里的分隔符也用 " / "；
3) action_items 的 task 用双语，owner 与 due 保持原语言（人名、日期不翻译）；
4) 中英文必须一一对应：英文是逐条对应的英文表达，不增删信息、不改写原意；
5) 英文用简洁自然的商务英语，专有名词保留原文写法。

逐字稿：
{transcript}"""


# 模板名 → prompt。未知模板回落 standard（配置层已校验，这里只做防御）。
MINUTES_PROMPTS = {
    "standard": MINUTES_PROMPT,
    "action_first": MINUTES_ACTION_FIRST_PROMPT,
    "bilingual": MINUTES_BILINGUAL_PROMPT,
}


class Translator:
    def __init__(self, settings: Settings):
        self._settings = settings
        # token 用量统计（尽力而为：接口回报 usage 就累加，不回报就跳过；不参与任何逻辑）
        self._usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._usage_lock = threading.Lock()
        self._stream_usage_ok: bool | None = None    # 接口是否支持 stream_options
        self._client = openai.OpenAI(
            base_url=settings.opencode_base_url,
            api_key=settings.opencode_api_key,
            timeout=30.0,
            max_retries=0,
            default_headers=session_headers(),
        )
        self._thinking_disabled_ok: bool | None = None
        # 字幕（实时流式）专用模型：TRANSLATE_MODEL_FAST 为空时与 translate_model 相同。
        # 想再快一点可在 .env 设 deepseek-v4-flash（首 token 略快、质量略降）；
        # 收尾补译与纪要仍用 translate_model / minutes_model，不受影响。
        self._live_model = (getattr(settings, "translate_model_fast", "") or "").strip()             or settings.translate_model

    # ------------------------------------------------------------------ token 用量
    def _record_usage(self, usage) -> None:
        """累加接口回报的 token 用量（usage 缺失/结构异常一律忽略，不能反噬翻译）。"""
        if usage is None:
            return
        prompt = _usage_int(usage, "prompt_tokens")
        completion = _usage_int(usage, "completion_tokens")
        with self._usage_lock:
            self._usage["requests"] += 1
            self._usage["prompt_tokens"] += prompt
            self._usage["completion_tokens"] += completion

    def usage_summary(self) -> dict:
        """本会话累计的 token 用量（供日志/排查：调用方拿它看省了多少）。"""
        with self._usage_lock:
            out = dict(self._usage)
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
        return out

    def _chat(self, messages: list[dict], max_tokens: int = 512, model: str | None = None) -> str:
        extra = {"thinking": {"type": "disabled"}} if self._thinking_disabled_ok is not False else None
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                kwargs = dict(model=model or self._settings.translate_model,
                              messages=messages, max_tokens=max_tokens, temperature=0.0)
                if extra is not None:
                    kwargs["extra_body"] = extra
                resp = self._client.chat.completions.create(**kwargs)
                if extra is not None:
                    self._thinking_disabled_ok = True
                self._record_usage(getattr(resp, "usage", None))
                content = (resp.choices[0].message.content or "").strip()
                if not content:
                    raise TranslationError("接口返回空内容")
                return content
            except TranslationError:
                raise
            except openai.APIError as e:
                # 只有「接口不认这个参数」类确定性错误才降级参数（且只限未知态：
                # 已经成功过的不翻 False —— 一次 429/超时不能把 thinking 禁用锁死）
                if (extra is not None and _is_param_error(e)
                        and self._thinking_disabled_ok is not True):
                    extra = None
                    self._thinking_disabled_ok = False
                    continue
                last_error = e
                if attempt == 2:
                    raise TranslationError(f"翻译接口不可用：{e}") from e
                time.sleep(2 ** attempt)
            except (IndexError, AttributeError, ValueError, TypeError) as e:
                # 响应结构异常（choices 为空 / message 缺失 / 字段类型不合法）：
                # 非 APIError，不重试，直接降级为 TranslationError 交调用方处理。
                # TypeError 必须在内（最终审查 Critical-1）：choices=None 时
                # resp.choices[0] 抛 TypeError("'NoneType' object is not subscriptable")，
                # 漏掉它会穿透 stop()/worker 的 TranslationError 处理链。
                raise TranslationError(f"接口响应结构异常：{e}") from e
        raise TranslationError(f"翻译接口不可用：{last_error}")

    def translate(self, text: str, lang: str = "", context: str = "") -> str:
        """非流式翻译（stop() 收尾补译走这里）。

        ``context``：会议上文参考（前几句的原文/译文），见 :func:`build_user_message`。
        不传则与旧版完全一致。
        """
        messages = [
            {"role": "system", "content": SYSTEM_TRANSLATE},
            {"role": "user", "content": build_user_message(text, lang, context)},
        ]
        return self._chat(messages, max_tokens=512)

    def polish(self, text: str, context: str = "") -> str:
        """中文润色：修正识别错字、补标点、去重复（用于中文发言的字幕整理）。

        走与翻译相同的接口；失败由调用方回退成原始识别文本。
        """
        messages = [
            {"role": "system", "content": SYSTEM_POLISH},
            {"role": "user", "content": build_user_message(text, "zh", context)},
        ]
        return self._chat(messages, max_tokens=512)

    def translate_stream(self, text: str, lang: str = "",
                         context: str = "") -> Iterator[str]:
        """流式翻译：每次 yield **累积**译文（不是增量），供字幕逐字上屏。

        控制器实测（本机真 API，deepseek-v4-pro）：首 token 1.99s、全文 2.28s，
        非流式 4.2s —— 逐字上屏把「等整句」变成「听到一半就在看」。

        与 :meth:`_chat` 一致的两件状态机：
        * ``extra_body={"thinking": {"type": "disabled"}}`` 首次即带（不带则会先流
          144 块 reasoning_content，首字延迟翻倍）；接口不认该参数（400）时降级
          重试一次，并把结果记进 ``_thinking_disabled_ok`` 供后续请求复用。
        * 连接建立失败（create 抛错）沿用既有退避重试；**流中途断开不重试**——
          半句已在屏上，重试会重放前缀，由调用方把译文清空退回原文。

        ``context``（可选）：前几句的原文/译文参考，让模型统一术语/人名并按上下文
        纠正口音识别错字；不传时 prompt 与旧版逐字节一致。

        生成器语义：调用时不发请求（首次 next() 才发）。流正常结束但 content
        全空 → 抛 :class:`TranslationError`。
        """
        messages = [
            {"role": "system", "content": SYSTEM_TRANSLATE},
            {"role": "user", "content": build_user_message(text, lang, context)},
        ]
        extra = ({"thinking": {"type": "disabled"}}
                 if self._thinking_disabled_ok is not False else None)
        use_usage = self._stream_usage_ok is not False      # 末尾 usage 块（统计用）
        stream = None
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                kwargs = dict(model=self._live_model,
                              messages=messages, max_tokens=512, temperature=0.0,
                              stream=True)
                if extra is not None:
                    kwargs["extra_body"] = extra
                if use_usage:
                    kwargs["stream_options"] = {"include_usage": True}
                stream = self._client.chat.completions.create(**kwargs)
                if extra is not None:
                    self._thinking_disabled_ok = True
                if use_usage:
                    self._stream_usage_ok = True
                break
            except openai.APIError as e:
                # 只有「参数不被支持」类确定性错误才降级（thinking / stream_options）：
                # 429/超时是瞬时故障 → 走退避重试；否则一次限速就把两个功能永久锁死
                # （thinking 解禁 → 每句先流 144 块推理；usage 统计关掉 → 度量失效）。
                if _is_param_error(e):
                    if (extra is not None
                            and self._thinking_disabled_ok is not True):
                        extra = None
                        self._thinking_disabled_ok = False
                        continue
                    if use_usage and self._stream_usage_ok is not True:
                        use_usage = False
                        self._stream_usage_ok = False
                        continue
                last_error = e
                if attempt == 2:
                    raise TranslationError(f"翻译接口不可用：{e}") from e
                time.sleep(2 ** attempt)
            except (IndexError, AttributeError, ValueError, TypeError) as e:
                raise TranslationError(f"接口响应结构异常：{e}") from e
        if stream is None:
            raise TranslationError(f"翻译接口不可用：{last_error}")

        parts: list[str] = []
        try:
            for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    self._record_usage(usage)       # 流末尾的 usage 块（choices 为空）
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue          # 心跳/空块：跳过，不打断累积
                delta = getattr(choices[0], "delta", None)
                if delta is None:
                    continue
                # thinking 未被禁用时接口先流 reasoning_content（实测 144 块）：
                # 那是模型的思考过程，绝不能混进译文（否则字幕先冒出半页推理）
                if getattr(delta, "reasoning_content", None):
                    continue
                piece = getattr(delta, "content", None)
                if not piece:
                    continue
                parts.append(piece)
                yield "".join(parts)
        except openai.APIError as e:
            # 流中途断开：已显示部分保留在调用方，不重试（重试会重放前缀）
            raise TranslationError(f"翻译流中断：{e}") from e
        except (IndexError, AttributeError, ValueError, TypeError) as e:
            raise TranslationError(f"接口响应结构异常：{e}") from e
        except Exception as e:
            # 其它边界异常（SDK 内部错误等）同样降级为 TranslationError：
            # recorder 只对 TranslationError 做「清空译文 + 告警」的确定性处理。
            raise TranslationError(f"翻译流中断：{e}") from e
        if not "".join(parts).strip():
            raise TranslationError("接口返回空内容")

    def minutes(self, transcript_md: str, template: str = "standard") -> MinutesResult:
        """生成纪要。``template`` 取 standard / action_first / bilingual（见 .env 的
        MINUTES_TEMPLATE）；未知值回落 standard。三种模板共用同一套 JSON 结构，
        parse_minutes 无需区分。
        """
        # 不能用 str.format：模板内的 JSON 字面量（{"title": …}）会被当成占位符，
        # 直接抛 KeyError: '"title"'，纪要功能全线不可用。用 replace 注入逐字稿。
        prompt = MINUTES_PROMPTS.get((template or "standard").strip().lower(),
                                     MINUTES_PROMPT)
        messages = [
            {"role": "system", "content": "你是资深会议记录助理，输出严格 JSON。"},
            {"role": "user", "content": prompt.replace("{transcript}",
                                                       transcript_md[-180000:])},
        ]
        raw = self._chat(messages, max_tokens=8000, model=self._settings.minutes_model)
        return parse_minutes(raw)


def _is_param_error(exc: BaseException) -> bool:
    """是否「请求参数不被支持」类确定性错误 —— 只有这种才值得降级参数重试。

    429 限速 / 超时 / 连接失败 / 5xx / 鉴权 都是瞬时或环境错误：把它们当参数问题
    处理会（1）吃掉本该用于退避的重试槽，（2）把 thinking 禁用、usage 统计永久锁成关。
    """
    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError,
                        openai.RateLimitError, openai.InternalServerError,
                        openai.AuthenticationError, openai.PermissionDeniedError)):
        return False
    status = getattr(exc, "status_code", None)
    if status is None:
        return True          # SDK 裸 APIError（无状态码）：沿用旧行为，按参数问题降级
    try:
        code = int(status)
    except (TypeError, ValueError):
        return False
    return 400 <= code < 500 and code not in (408, 409, 429)


def _usage_int(usage, name: str) -> int:
    """从 usage 对象/字典里取一个 token 计数（缺失/非法 → 0）。"""
    if isinstance(usage, dict):
        value = usage.get(name, 0)
    else:
        value = getattr(usage, name, 0)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def parse_minutes(raw: str) -> MinutesResult:
    """解析纪要 JSON；失败降级为纯文本纪要。"""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        data = json.loads(text)
        return MinutesResult(
            title=str(data.get("title") or "会议纪要"),
            summary=str(data.get("summary") or ""),
            key_points=[str(x) for x in data.get("key_points") or []],
            decisions=[str(x) for x in data.get("decisions") or []],
            action_items=[
                ActionItem(task=str(x.get("task", "")), owner=str(x.get("owner", "")),
                           due=str(x.get("due", "")))
                for x in data.get("action_items") or []
            ],
            open_questions=[str(x) for x in data.get("open_questions") or []],
        )
    except (json.JSONDecodeError, AttributeError):
        return MinutesResult(title="会议纪要", summary=raw)
