# -*- coding: utf-8 -*-
"""配置加载：读取 Windows 凭据管理器 / .env，校验必填项。

密钥优先级：**Windows 凭据管理器（keyring）> 环境变量 / .env**。
keyring 在 Windows 上的后端是 Credential Locker，无需额外服务；导入/后端
不可用（Linux 无 SecretService、被策略禁用等）时一律静默降级为 .env，
绝不因为凭据管理器异常而让程序起不来。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

try:                      # keyring 缺失（老安装 / 精简环境）时按「无凭据管理器」处理
    import keyring
except Exception:         # pragma: no cover - 依赖异常一律降级，不让配置加载失败
    keyring = None        # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- 凭据管理器
KEYRING_SERVICE = "meeting-bot"
# 条目名 ↔ .env 变量名（顺序即 secrets_source 的探测顺序）
SECRET_ITEMS = (
    ("opencode_api_key", "OPENCODE_API_KEY"),
    ("groq_api_key", "GROQ_API_KEY"),
    ("deepgram_api_key", "DEEPGRAM_API_KEY"),
    ("hf_token", "HF_TOKEN"),
)

# 识别引擎：
#   local      本地 faster-whisper（子进程，批处理；本机 CPU 每次调用有 ~10 秒固定开销）
#   sensevoice 本地 sherpa-onnx SenseVoice-Small（子进程，无配额，RTF≈0.12 → 秒级字幕）
#   groq       Groq 云端 whisper（低延迟；实测免费层 100 次请求/天，逐句很快用光）
#   deepgram   Deepgram 云端 Nova（低延迟；免费 $200 一次性额度、按分钟计费不限请求数）
ASR_PROVIDERS = ("local", "groq", "deepgram", "sensevoice")
# 纪要模板：standard 标准（现有顺序）| action_first 行动项优先 | bilingual 中英双语
MINUTES_TEMPLATES = ("standard", "action_first", "bilingual")
# 字幕显示模式：bilingual 中英对照（默认）| zh_only 只显示中文译文
SUBTITLE_MODES = ("bilingual", "zh_only")


class ConfigError(Exception):
    """配置缺失或不合法。"""


@dataclass(frozen=True)
class Settings:
    opencode_base_url: str
    opencode_api_key: str
    translate_model: str
    minutes_model: str
    whisper_model: str
    hf_token: str
    output_dir: Path
    root: Path
    # 以下两项带默认值，必须排在最后：既有代码用位置参数构造 Settings
    groq_api_key: str = ""
    asr_provider: str = "local"      # local（本地 faster-whisper）| groq（云端，低延迟）
    # 音频源：both（默认，扬声器+麦克风混合）| speaker | mic；非法值由 capture 报错
    audio_source: str = "both"
    # 本地模式攒批阈值：None = 用 recorder.py 里的模块默认值（30.0 / 35.0）
    asr_batch_seconds: float | None = None
    asr_batch_max_wait: float | None = None
    # 实时说话人标注（录制期间每 60 秒跑一轮）：本机 CPU 慢于实时 1.3~1.8 倍，
    # 标签会迟到数分钟且全程占用 CPU，故 .env.example 里默认 **关闭**
    # （DIARIZE_ENABLED=false）。能力保留：置 true 即恢复实时标注。
    diarize_enabled: bool = True
    # 延迟调优：VAD 断句静音阈值（毫秒）/ 翻译上文参考条数 / 字幕专用快速模型
    vad_silence_ms: int = 480
    # 上文参考条数：每句都要把参考原文+译文塞进 prompt，是逐句翻译的 token 大头之一；
    # 实测 1 句已能统一术语/人名，默认从 2 降到 1 省 ~15% 翻译 token，想更强可调回 2-4
    translate_context_segments: int = 1
    translate_model_fast: str = ""
    # 中文发言润色：修正同音错字、补标点（开启后中文段每句额外一次 LLM 请求，约 1~2 秒后
    # 原地替换为整理版）。每句一次完整请求 = 中文会议 token 翻倍，默认关闭，需要再开
    polish_zh: bool = False
    # 识别自动学习：会后从逐字稿挖掘术语注入识别提示词（全自动，本地存储）
    auto_terms: bool = True
    # 云端识别（Groq）：模型 / 语言提示（空=自动检测）/ 领域词表提示
    groq_asr_model: str = "whisper-large-v3"
    asr_language: str = ""
    asr_prompt: str = ""
    # 配额护栏：Groq 免费层有请求限速（实测 whisper-large-v3 约 100 次/天），余量从限速
    # 响应头读（x-ratelimit-*）。剩到这个次数以下时在状态栏提示一次（0 = 不提示）。
    groq_quota_warn: int = 10
    # 纪要模板（见 MINUTES_TEMPLATES）：决定 minutes() 用哪套 prompt
    minutes_template: str = "standard"
    # 字幕显示模式（见 SUBTITLE_MODES）：bilingual 中英对照 | zh_only 只中文
    subtitle_mode: str = "bilingual"
    # 关闭窗口的语义（CLOSE_TO_TRAY）：true（默认）= 收进托盘，录音 / 会后整理 /
    # 说话人标注继续在后台跑，真正退出只在托盘菜单；false = 旧行为（关闭即退出，
    # 录制中先确认并保存产物）
    close_to_tray: bool = True
    # 结束后转入后台（BACKGROUND_AFTER_STOP）：点「结束并生成纪要」后立刻收起字幕浮窗
    # （录制结束就没有新字幕了，留着只是挡屏幕），并把主窗口收进托盘，整理逐字稿 /
    # 纪要全在后台静默进行；完成时只用托盘气泡提示，不弹模态框抢焦点。false = 老行为
    # （窗口留在桌面上，完成时弹「完成」对话框）。
    background_after_stop: bool = True
    # 录制落盘音频（SAVE_AUDIO）：整场 16kHz 单声道 wav 写进 <output_dir>/.recording/，
    # 约 115MB/小时。会后离线标注说话人要用它；关掉则只能拿实时标注（更慢、更迟）。
    save_audio: bool = True
    # 会后离线说话人标注（OFFLINE_DIARIZE）：录制结束、初版产物导出后，再对整场音频
    # 跑一遍 pyannote 并把「谁说的」补进逐字稿/纪要（耗时约 0.5~1.5 倍会议时长）。
    offline_diarize: bool = True
    # 会后**快速**认人（FAST_DIARIZE，默认开）：导出产物之前先用发言回合的声纹向量
    # 聚类 + 认熟人（1~3 分钟），这样逐字稿和纪要一次成型就带人名，不必等全量 pyannote
    # 跑完再重导（重导还要再调一次 LLM）。关掉则退回「先导出无名字 → 后台全量标注」。
    fast_diarize: bool = True
    # 改名/复核后是否重新调 LLM 生成纪要（REEXPORT_MINUTES_LLM，默认 false）：
    # 默认只本地重写逐字稿 + 把纪要里的人名就地换掉 —— 零 token、秒出。
    # 想让纪要按新名字整篇重写（会花几千 token、内容也可能变）才打开它。
    reexport_minutes_llm: bool = False
    # 声纹库（VOICEPRINT_ENABLED / VOICEPRINT_THRESHOLD）：会后算声纹向量记住「谁的声音」，
    # 下次自动认人；用户在表格里改名即入库学习。库是本机 声纹库.json（已 git 忽略）。
    voiceprint_enabled: bool = True
    # 余弦相似度阈值：越高越保守（宁可认不出，不可认错人）。0.78 = 2026-12-24 拿
    # 复核过的全部向量留一验证：0.75 会把 Andy Liu 认成 Ciel Wang（0.77），0.78 起 0 认错
    voiceprint_threshold: float = 0.78
    # Deepgram 云端识别（ASR_PROVIDER=deepgram）：key / 模型 / 语种。
    # 语种默认 en（nova-3 对英文最准）；中文会议不用手动改——adapter 见主语种识别为空
    # 会自动换另一语种（en↔zh）并把整场主语种切过去（见 asr_deepgram.py）。
    deepgram_api_key: str = ""
    deepgram_asr_model: str = "nova-3"
    deepgram_language: str = "en"
    # 云端识别失败/额度用尽后的回退链（ASR_FALLBACK）：逗号分隔的 provider 名，
    # 如 "groq,sensevoice"。留空 = 默认链（deepgram → groq,sensevoice；groq → local）
    asr_fallback: str = ""
    # 本地 SenseVoice 引擎（ASR_PROVIDER=sensevoice / 回退用）：模型目录（空=默认
    # <项目根>/models/sense-voice）、线程数、语种（auto = 自动判断中英日韩粤）
    sense_voice_model_dir: str = ""
    sense_voice_num_threads: int = 4
    sense_voice_language: str = "auto"


def _clean_hf_token(raw: str) -> str:
    """清洗 HF token：占位符（含中文/非 ASCII）一律视为未配置。

    原因：faster-whisper 会把 os.getenv("HF_TOKEN") 直接塞进 HTTP
    Authorization 头，非 ASCII 值会导致 UnicodeEncodeError 崩溃。
    """
    token = raw.strip()
    if not token:
        return ""
    try:
        token.encode("ascii")
    except UnicodeEncodeError:
        return ""
    return token


def _float_env(name: str) -> float | None:
    """读正数浮点环境变量：未配置 → None（由调用方回落到默认值）。"""
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as e:
        raise ConfigError(f"{name}={raw} 不是合法数字：{e}") from e
    if value <= 0:
        raise ConfigError(f"{name}={raw} 必须大于 0")
    return value


def _int_env(name: str, default: int) -> int:
    """读整数环境变量：未配置 / 非法 → default（容错：不为一个提示阀值把启动搞挂）。"""
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _bool_env(name: str, default: bool = True) -> bool:
    """读布尔环境变量：未配置 → default；false/0/no/off（大小写不限）→ False。"""
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    return raw not in ("false", "0", "no", "off")


def _float_env_or(name: str, default: float, *, low: float = 0.0,
                  high: float = 1.0) -> float:
    """读浮点环境变量：未配置 / 非法 / 越界一律回退 default（不抛异常）。

    与 ``_float_env`` 的区别：声纹阈值是「调参」而不是「必需配置」，手滑写成
    ``0.75x`` 或 ``abc`` 不该让程序起不来 —— 回退默认值继续能用，用户只会发现
    识别严了一点/松了一点。
    """
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    # NaN / inf 也走这里：`low < nan` 恒为 False，自然回退
    if not (low < value <= high):
        return default
    return value


def _keyring_get(name: str) -> str:
    """从 Windows 凭据管理器读一项（读不到 / 后端不可用 → ""，绝不抛异常）。

    ``name`` 用条目名（``opencode_api_key`` 等，见 ``SECRET_ITEMS``），
    服务名固定 ``KEYRING_SERVICE``。
    """
    try:
        mod = keyring
        if mod is None:
            return ""
        return (mod.get_password(KEYRING_SERVICE, name) or "").strip()
    except Exception:      # 无后端 / 被禁用 / 条目损坏：一律当作「没配」
        return ""


def save_secret(name: str, value: str) -> bool:
    """把密钥写进 Windows 凭据管理器；写不进去返回 False（调用方回退 .env）。

    值为空串时删除该条目（清空配置 = 移除凭据，不留空密码占位）。
    """
    value = (value or "").strip()
    try:
        mod = keyring
        if mod is None:
            return False
        if value:
            mod.set_password(KEYRING_SERVICE, name, value)
        else:
            try:
                mod.delete_password(KEYRING_SERVICE, name)
            except Exception:   # 本来就没有该条目：删除失败不影响「空值」语义
                pass
        return True
    except Exception:
        return False


def secrets_source(env_path: Path | None = None) -> str:
    """密钥来源：``"keyring"`` / ``".env"`` / ``"none"``（供 UI 提示用）。

    三项密钥只要有一项来自凭据管理器就算 ``keyring``（迁移完成）；否则只要
    .env / 环境变量里有非空值就算 ``.env``（明文，给用户一条轻提示）。
    """
    env_path = env_path or PROJECT_ROOT / ".env"
    for item, _var in SECRET_ITEMS:
        if _keyring_get(item):
            return "keyring"
    load_dotenv(env_path)
    for _item, var in SECRET_ITEMS:
        if (os.getenv(var) or "").strip():
            return ".env"
    return "none"


def load_settings(env_path: Path | None = None) -> Settings:
    env_path = env_path or PROJECT_ROOT / ".env"
    load_dotenv(env_path)

    # 凭据管理器优先，其次 .env / 环境变量（三类密钥一致）
    key = _keyring_get("opencode_api_key") or (os.getenv("OPENCODE_API_KEY") or "").strip()
    if not key:
        raise ConfigError("缺少 OPENCODE_API_KEY：请复制 .env.example 为 .env 并填入 API key")
    # 前缀不做强校验：OpenCode Go 已出现过 sk- / oc_sk_ 两种格式，硬编码前缀会把
    # 换 key 变成"配置错误"。这里只拦住明显异常（含空白/非 ASCII）的值。
    if any(c.isspace() for c in key) or not key.isascii():
        raise ConfigError("OPENCODE_API_KEY 格式异常（含空白或非 ASCII 字符）")

    provider = (os.getenv("ASR_PROVIDER") or "local").strip().lower()
    if provider not in ASR_PROVIDERS:
        raise ConfigError(f"ASR_PROVIDER={provider} 不合法：可选值 {'|'.join(ASR_PROVIDERS)}")

    fallback_raw = (os.getenv("ASR_FALLBACK") or "").strip().lower()
    for item in [x.strip() for x in fallback_raw.split(",") if x.strip()]:
        if item not in ASR_PROVIDERS:
            raise ConfigError(f"ASR_FALLBACK 里的 {item!r} 不合法："
                              f"可选值 {'|'.join(ASR_PROVIDERS)}")

    template = (os.getenv("MINUTES_TEMPLATE") or "standard").strip().lower()
    if template not in MINUTES_TEMPLATES:
        raise ConfigError(f"MINUTES_TEMPLATE={template} 不合法："
                          f"可选值 {'|'.join(MINUTES_TEMPLATES)}")

    subtitle_mode = (os.getenv("SUBTITLE_MODE") or "bilingual").strip().lower()
    if subtitle_mode not in SUBTITLE_MODES:
        raise ConfigError(f"SUBTITLE_MODE={subtitle_mode} 不合法："
                          f"可选值 {'|'.join(SUBTITLE_MODES)}")

    output_dir = os.getenv("OUTPUT_DIR") or "会议记录"
    if not Path(output_dir).is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    return Settings(
        opencode_base_url=(os.getenv("OPENCODE_BASE_URL") or "https://opencode.ai/zen/go/v1").rstrip("/"),
        opencode_api_key=key,
        translate_model=os.getenv("TRANSLATE_MODEL") or "deepseek-v4.1-flash",
        minutes_model=os.getenv("MINUTES_MODEL") or "deepseek-v4-pro",
        whisper_model=os.getenv("WHISPER_MODEL") or "small",
        hf_token=_clean_hf_token(
            _keyring_get("hf_token") or (os.getenv("HF_TOKEN") or "")),
        output_dir=Path(output_dir),
        root=PROJECT_ROOT,
        groq_api_key=_keyring_get("groq_api_key")
        or (os.getenv("GROQ_API_KEY") or "").strip(),
        deepgram_api_key=_keyring_get("deepgram_api_key")
        or (os.getenv("DEEPGRAM_API_KEY") or "").strip(),
        deepgram_asr_model=(os.getenv("DEEPGRAM_ASR_MODEL") or "nova-3").strip(),
        deepgram_language=(os.getenv("DEEPGRAM_LANGUAGE") or "en").strip(),
        asr_fallback=(os.getenv("ASR_FALLBACK") or "").strip(),
        sense_voice_model_dir=(os.getenv("SENSEVOICE_MODEL_DIR") or "").strip(),
        sense_voice_num_threads=_int_env("SENSEVOICE_NUM_THREADS", 4),
        sense_voice_language=(os.getenv("SENSEVOICE_LANGUAGE") or "auto").strip(),
        asr_provider=provider,
        audio_source=(os.getenv("AUDIO_SOURCE") or "both").strip().lower(),
        asr_batch_seconds=_float_env("ASR_BATCH_SECONDS"),
        asr_batch_max_wait=_float_env("ASR_BATCH_MAX_WAIT"),
        diarize_enabled=(os.getenv("DIARIZE_ENABLED") or "true").strip().lower() not in ("false", "0", "no", "off"),
        vad_silence_ms=int(os.getenv("VAD_SILENCE_MS") or 480),
        translate_context_segments=int(os.getenv("TRANSLATE_CONTEXT_SEGMENTS") or 1),
        translate_model_fast=(os.getenv("TRANSLATE_MODEL_FAST") or "").strip(),
        polish_zh=(os.getenv("POLISH_ZH") or "false").strip().lower() not in ("false", "0", "no", "off"),
        auto_terms=(os.getenv("AUTO_TERMS") or "true").strip().lower() not in ("false", "0", "no", "off"),
        groq_asr_model=(os.getenv("GROQ_ASR_MODEL") or "whisper-large-v3").strip(),
        asr_language=(os.getenv("ASR_LANGUAGE") or "").strip(),
        asr_prompt=(os.getenv("ASR_PROMPT") or "").strip(),
        groq_quota_warn=_int_env("GROQ_QUOTA_WARN", 10),
        minutes_template=template,
        subtitle_mode=subtitle_mode,
        close_to_tray=_bool_env("CLOSE_TO_TRAY", True),
        background_after_stop=_bool_env("BACKGROUND_AFTER_STOP", True),
        save_audio=_bool_env("SAVE_AUDIO", True),
        offline_diarize=_bool_env("OFFLINE_DIARIZE", True),
        fast_diarize=_bool_env("FAST_DIARIZE", True),
        reexport_minutes_llm=_bool_env("REEXPORT_MINUTES_LLM", False),
        voiceprint_enabled=_bool_env("VOICEPRINT_ENABLED", True),
        voiceprint_threshold=_float_env_or("VOICEPRINT_THRESHOLD", 0.78),
    )
