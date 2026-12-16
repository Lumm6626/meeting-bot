# -*- coding: utf-8 -*-
"""语音识别：本地 faster-whisper（默认，跑在子进程）+ Groq 云端 whisper（低延迟模式）。

本地模式攒批识别（ASR_BATCH_SECONDS/ASR_BATCH_MAX_WAIT），字幕成批出现；
云端模式（ASR_PROVIDER=groq）每条语句到达即识别，字幕延迟约 5~10 秒，
代价是音频会上传 Groq 云端，且免费额度有限速（按天 RPD 上限，实测 100 次/天）；
单次请求超时 10s，失败按 1s/2s 退避重试（可被停止信号打断）。

本地引擎（ASREngine）**不在本进程加载模型**：在创建过 QApplication 的进程里构造
CTranslate2 模型会段错误（进程静默消失），所以模型由常驻子进程 asr_worker 持有，
这里只做管道客户端（见 asr_worker.py 开头的说明）。
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np
import openai

from .config import PROJECT_ROOT, ConfigError, Settings
from .transcript import Segment

logger = logging.getLogger(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "whisper-large-v3-turbo"
CLOUD_TIMEOUT = 10.0                    # 单次请求超时（秒）：目标字幕延迟 5~10s
CLOUD_MAX_ATTEMPTS = 3                  # 首次 + 2 次重试
CLOUD_RETRY_BACKOFF = (1.0, 2.0)        # 第 n 次失败后等几秒再试
CLOUD_RETRYABLE_STATUS = (408, 409, 429)  # 超时/冲突/限速：4xx 里唯三值得重试的
CLOUD_STOP_POLL = 0.1                   # 可中断退避的轮询粒度（秒）

# 本地识别子进程
ASR_WORKER_MODULE = "meeting_bot.asr_worker"
ASR_WORKER_TIMEOUT = 300.0             # 单批识别上限（秒）：30s 批 CPU 再慢也就 1~2 分钟，
                                       # 5 分钟不回 = 子进程卡死，杀掉重来比整场无字幕好
ASR_WORKER_SLOW_WARN = 60.0            # 等这么久还没回 → 日志提醒一次（卡在下载？机器很忙？）
ASR_WORKER_POLL = 0.5                 # 等待切片（秒）：顺便能立刻响应 close()
ASR_WORKER_EXIT_TIMEOUT = 3.0          # close() 等子进程优雅退出的上限（秒）


class CloudASRError(Exception):
    """云端识别不可用（重试后仍失败）或响应结构异常。"""


class CloudASRConfigError(ConfigError):
    """云端识别的配置错误（key 无效/无权限）：重试无益，需用户改配置。

    继承 ConfigError：Recorder 侧对「配置类错误」已有「只告警一次」的处理路径
    （缺 key 与本类错误的处置完全相同），无需再分叉。
    """


class ASREngineError(RuntimeError):
    """本地识别子进程不可用（起不来 / 崩了 / 超时 / 单批报错）。"""


def _worker_stderr_target():
    """子进程的 stderr 落到哪：<日志目录>/asr-worker.log（建不出来就丢弃）。

    子进程 import 失败 / 模型加载报错这些原始信息只会出现在 stderr —— 丢掉它，
    「查不到为什么」的老问题就又回来了。父进程不读它，只留给人看。
    """
    try:
        from .logging_setup import log_dir
        directory = Path(log_dir())
        directory.mkdir(parents=True, exist_ok=True)
        return open(directory / "asr-worker.log", "a", encoding="utf-8")
    except Exception:
        return subprocess.DEVNULL


def _spawn_asr_worker(*worker_args: str) -> subprocess.Popen:
    """起一个本地识别子进程（无控制台窗口；模型由子进程自己加载）。

    ``worker_args`` 原样透传给 ``python -m meeting_bot.asr_worker``（--engine/--model/…）。
    """
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    err_target = _worker_stderr_target()
    kwargs: dict[str, Any] = dict(
        cwd=str(PROJECT_ROOT), env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_target,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        return subprocess.Popen([sys.executable, "-m", ASR_WORKER_MODULE, *worker_args],
                                **kwargs)
    finally:
        # 子进程已接管句柄；父进程这份得关（否则每次重启子进程都泄一个 fd）
        if err_target is not subprocess.DEVNULL:
            try:
                err_target.close()
            except Exception:
                pass


def sense_voice_dir(settings: Settings) -> Path:
    """SenseVoice 模型目录：SENSEVOICE_MODEL_DIR，或默认 <项目根>/models/sense-voice。"""
    raw = (getattr(settings, "sense_voice_model_dir", "") or "").strip()
    if raw:
        path = Path(raw)
        return path if path.is_absolute() else (PROJECT_ROOT / path)
    return Path(PROJECT_ROOT) / "models" / "sense-voice"


def sense_voice_available(settings: Settings) -> bool:
    """SenseVoice 模型文件是否就位（model.int8.onnx + tokens.txt）。"""
    directory = sense_voice_dir(settings)
    return ((directory / "model.int8.onnx").is_file()
            and (directory / "tokens.txt").is_file())


def _pump_worker_lines(proc: subprocess.Popen, lines: "queue.Queue[dict | None]") -> None:
    """后台读子进程 stdout：每行解析成 dict 投进队列；读到 EOF 投 None（子进程死了）。"""
    try:
        for raw in proc.stdout or ():
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except ValueError:
                # 协议通道里冒出非 JSON（库的 print / C 层写 fd1）→ 记一笔，否则一旦
                # 和响应行粘在一起，父进程会一直等到超时，现场还什么也没留下
                logger.warning("本地识别子进程输出了非协议行（已忽略）：%.200s", raw)
                continue
            if isinstance(obj, dict):
                lines.put(obj)
    except Exception:
        pass
    finally:
        lines.put(None)


class _WorkerClient:
    """常驻识别子进程的管道客户端（ASREngine = whisper、SenseVoiceEngine 共用）。

    为什么要子进程：实测在创建过 QApplication 的进程里构造 CTranslate2 模型会段错误
    （整个进程静默消失 —— 用户看到的就是「用着用着自动关闭了」），所以本地引擎一律
    住子进程（asr_worker），这里只做管道客户端：一次会话一个子进程，模型加载一次
    常驻复用；子进程崩了只丢这一批，下一批自动重启。

    ``spawn``：无参可调用，返回已启动的 Popen（协议见 asr_worker.py）。
    """

    def __init__(self, spawn: Callable[[], subprocess.Popen], label: str = "本地识别子进程"):
        self._spawn = spawn
        self._label = label
        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._lines: "queue.Queue[dict | None]" = queue.Queue()
        self._lock = threading.Lock()
        self._closing = False             # close() 已调：终态（不再起子进程、不再等）

    # ---------------------------------------------------------------- 子进程
    def _alive(self) -> bool:
        proc = self._proc
        return (proc is not None and proc.poll() is None
                and self._reader is not None and self._reader.is_alive())

    def _ensure_proc(self) -> subprocess.Popen:
        """确保子进程活着（调用方持 self._lock）。死了就重起一个。"""
        if self._closing:
            raise ASREngineError("本地识别子进程已关闭（不再重启）")
        if self._alive():
            return self._proc                      # type: ignore[return-value]
        self._discard_proc()
        try:
            proc = self._spawn()
        except Exception as e:                     # 句柄耗尽 / 解释器路径异常 / cwd 不存在
            raise ASREngineError(f"{self._label}启动失败：{e}") from e
        lines: "queue.Queue[dict | None]" = queue.Queue()
        reader = threading.Thread(target=_pump_worker_lines, args=(proc, lines),
                                  name="asr-worker-reader", daemon=True)
        try:
            reader.start()
        except Exception as e:                     # 建不出线程：别把刚起的子进程漏了
            try:
                proc.kill()
            except Exception:
                pass
            raise ASREngineError(f"{self._label}读线程启动失败：{e}") from e
        self._proc, self._reader, self._lines = proc, reader, lines
        logger.info("%s已启动（pid=%s）", self._label, getattr(proc, "pid", "?"))
        return proc

    def _discard_proc(self) -> None:
        """丢掉当前子进程（杀干净并关管道）；幂等。"""
        proc, self._proc = self._proc, None
        self._reader = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()
        except Exception:
            pass
        for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    # ---------------------------------------------------------------- 对外
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> list[Segment]:
        """识别一批音频，返回不含 speaker/translation 的 Segment 列表。

        失败一律抛 ASREngineError（子进程起不来 / 崩了 / 超时 / 报了错）：调用方
        （Recorder._transcribe_batch）按「丢这一批 + 告警」处理，不让识别线程死掉。
        """
        pcm = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
        pcm16 = (pcm * 32767.0).astype("<i2")
        req = {"op": "transcribe", "rate": int(sample_rate),
               "pcm16": base64.b64encode(pcm16.tobytes()).decode("ascii")}
        with self._lock:
            proc = self._ensure_proc()
            try:
                proc.stdin.write(json.dumps(req) + "\n")      # type: ignore[union-attr]
                proc.stdin.flush()                            # type: ignore[union-attr]
            except Exception as e:
                self._discard_proc()
                raise ASREngineError(f"本地识别子进程不可写（已重启）：{e}") from e
            started = time.monotonic()
            slow_noted = False
            resp = None
            while True:
                if self._closing:
                    # close() 在等这把锁：立刻退出，别让收尾被一个卡死的子进程拖住
                    self._discard_proc()
                    raise ASREngineError("本地识别子进程正在关闭")
                try:
                    resp = self._lines.get(timeout=ASR_WORKER_POLL)
                    break
                except queue.Empty:
                    waited = time.monotonic() - started
                    if not slow_noted and waited >= ASR_WORKER_SLOW_WARN:
                        slow_noted = True
                        logger.warning("本地识别子进程 %.0f 秒无响应（模型加载中？机器很忙？）",
                                       waited)
                    if waited >= ASR_WORKER_TIMEOUT:
                        self._discard_proc()
                        raise ASREngineError(
                            f"本地识别子进程 {ASR_WORKER_TIMEOUT:.0f} 秒无响应（已重启）") from None
            if resp is None:                # EOF：子进程死了（段错误 / 被杀 / 模型加载把内存撑爆）
                code = proc.poll()
                self._discard_proc()
                raise ASREngineError(f"本地识别子进程异常退出（exit={code}），下一批会自动重启")
        if not resp.get("ok"):
            detail = str(resp.get("error") or "本地识别失败")
            logger.warning("本地识别子进程报错：%s", detail)
            raise ASREngineError(detail)
        try:
            return [Segment(start=float(s["start"]), end=float(s["end"]),
                            text=str(s.get("text") or ""), lang=str(s.get("lang") or ""))
                    for s in (resp.get("segments") or [])]
        except (KeyError, TypeError, ValueError) as e:
            raise ASREngineError(f"本地识别子进程响应结构异常：{e}") from e

    def close(self) -> None:
        """收掉子进程（整场结束 / 退出时调用，幂等）。

        **终态**：close() 后不再重启子进程（再 transcribe 直接报错）。
        不等锁：识别线程如果正卡在等子进程（模型卡死），close() 置位 _closing 后
        那边最多 ASR_WORKER_POLL 就自己退出来；若还真拿不到锁（比如线程卡在写管道）
        就直接强杀子进程（管道 EOF 会把它唤醒）—— 无论如何不能把 stop() 拖住。
        """
        self._closing = True
        if not self._lock.acquire(timeout=2.0):
            logger.warning("关闭本地识别子进程：识别线程仍忙，直接强杀子进程")
            self._force_kill()
            return
        try:
            proc = self._proc
            if proc is None:
                return
            try:
                if proc.stdin is not None and proc.poll() is None:
                    proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                    proc.stdin.flush()
                proc.wait(timeout=ASR_WORKER_EXIT_TIMEOUT)
            except Exception:
                pass
            self._discard_proc()
            logger.info("%s已关闭", self._label)
        finally:
            self._lock.release()

    def _force_kill(self) -> None:
        """不拿锁直接杀掉子进程（close() 拿不到锁时的兜底）。"""
        proc, self._proc = self._proc, None
        self._reader = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass


class ASREngine(_WorkerClient):
    """本地 faster-whisper 识别（子进程承载，本进程不碰 CTranslate2）。

    接口与 CloudASREngine 对齐：``transcribe(audio, sample_rate=16000) -> list[Segment]``；
    另有 ``close()`` 收掉子进程（Recorder.stop() 调用）。

    本机实测：small int8 每次调用有 ~10 秒固定开销（批处理可用，逐句太慢）；
    需要低延迟的本地场景用 SenseVoiceEngine。
    """

    def __init__(self, settings: Settings, *, model_name: str | None = None,
                 spawn: Callable[[str], subprocess.Popen] | None = None):
        self._settings = settings
        name = (model_name
                or getattr(settings, "whisper_model", "small") or "small")
        self._model_name = name
        if spawn is not None:
            runner = lambda: spawn(name)          # 测试注入：spawn(model_name)
        else:
            runner = lambda: _spawn_asr_worker("--engine", "whisper", "--model", str(name))
        super().__init__(runner, label=f"本地识别子进程（whisper:{name}）")


class SenseVoiceEngine(_WorkerClient):
    """本地 sherpa-onnx SenseVoice-Small（中英日韩粤，onnx int8，无配额）。

    本机实测 RTF ≈ 0.12（2 秒音频 0.2 秒、5 秒 0.7 秒），配 Recorder 的「逐句即发」
    批处理策略就是秒级字幕；模型缺失时构造即报 ASREngineError（调用方好回退）。
    """

    def __init__(self, settings: Settings,
                 spawn: Callable[[], subprocess.Popen] | None = None):
        self._settings = settings
        directory = sense_voice_dir(settings)
        if not sense_voice_available(settings):
            raise ASREngineError(
                f"SenseVoice 模型缺失：{directory}（需 model.int8.onnx + tokens.txt）")
        threads = _int_or(getattr(settings, "sense_voice_num_threads", 4), 4)
        language = (getattr(settings, "sense_voice_language", "") or "auto").strip() or "auto"
        runner = spawn or (lambda: _spawn_asr_worker(
            "--engine", "sensevoice", "--sense-voice-dir", str(directory),
            "--threads", str(threads), "--language", language))
        super().__init__(runner, label="本地识别子进程（sensevoice）")

def encode_wav(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    """float32 [-1,1] 单声道音频 → 16-bit PCM WAV 字节流。

    Groq 的 transcriptions 只接受文件上传，故这里自己打包。采样率沿用入参
    （Recorder 恒传 16000），不做重采样以免在实时链路上再添一段延迟。
    """
    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    with io.BytesIO() as buf:
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)       # 单声道
            wf.setsampwidth(2)       # 16 bit
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()


def _int_or(value, default: int) -> int:
    """宽松取整数：非法 / None → default（配置项容错，不让一个怪值把识别弄挂）。"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


_RESET_PART = re.compile(r"([0-9]*\.?[0-9]+)\s*([hms])")


def _parse_reset_seconds(text: str | None) -> float | None:
    """解析 x-ratelimit-reset-requests（Groq 形如「7.66s」/「14m24s」/「24h0m0s」）→ 秒。

    解析不出来（空 / 怪格式）→ None，调用方当作「重置时间未知」处理。
    """
    if not text:
        return None
    parts = _RESET_PART.findall(str(text))
    if not parts:
        return None
    scale = {"h": 3600.0, "m": 60.0, "s": 1.0}
    try:
        seconds = sum(float(value) * scale[unit] for value, unit in parts)
    except ValueError:
        return None
    return seconds if seconds > 0 else None


def _header_get(headers, name: str) -> str | None:
    """从 httpx.Headers / 普通 dict / None 里取一个响应头（大小写不敏感）。"""
    if not headers:
        return None
    try:
        value = headers.get(name)
    except Exception:
        value = None
    if value is None:
        try:
            lowered = {str(k).lower(): v for k, v in dict(headers).items()}
            value = lowered.get(name.lower())
        except Exception:
            value = None
    return None if value is None else str(value)


def _header_int(headers, name: str) -> int | None:
    """取一个整数响应头：拿不到 / 不是数字 → None。"""
    raw = _header_get(headers, name)
    if raw is None or not raw.strip():
        return None
    try:
        return int(float(raw.strip()))
    except ValueError:
        return None


def _field(obj, name: str, default=None):
    """从 pydantic 对象或 dict 里取字段（兼容 fake client 的两种返回形态）。"""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _normalize_lang(lang: str) -> str:
    """Groq 返回全称（English/Spanish/Chinese），统一为 ISO 码。

    下游用 ``lang == "zh"`` 跳过中文翻译，不一致会导致中文白多走一次翻译请求。
    """
    table = {"chinese": "zh", "english": "en", "spanish": "es",
             "french": "fr", "german": "de", "japanese": "ja",
             "korean": "ko", "russian": "ru", "portuguese": "pt",
             "italian": "it", "arabic": "ar"}
    return table.get(str(lang).strip().lower(), str(lang).strip()[:2].lower() or "")


def _is_mostly_cjk(text: str) -> bool:
    """判断文本是否以中文为主（用于语种混说时决定跳过翻译）。

    Groq 的 verbose_json 只给一个文件级 language：中英混说的会议里英文句会被
    标成 zh 而跳过翻译。这里按字符占比逐句判定，避免中文会议里的英文不被翻译。
    """
    letters = [c for c in text if not c.isspace() and (c.isalpha() or "一" <= c <= "鿿")]
    if not letters:
        return False
    cjk = sum(1 for c in letters if "一" <= c <= "鿿")
    return cjk / len(letters) >= 0.5


def _segments_from_response(resp) -> list[Segment]:
    """verbose_json 响应 → Segment 列表；结构异常一律 CloudASRError。"""
    lang = _normalize_lang(_field(resp, "language", "") or "")
    raw = _field(resp, "segments", None)
    if not raw:
        # 没有 segments 就无从生成字幕：视为接口异常（重试无益，由调用方丢弃该批）
        raise CloudASRError("云端识别响应缺少 segments（接口格式异常）")
    result: list[Segment] = []
    for s in raw:
        text = str(_field(s, "text", "") or "").strip()
        if not text:
            continue                       # 空文本过滤（静音段/呼吸声）
        start = float(_field(s, "start", 0.0) or 0.0)
        end = float(_field(s, "end", start) or start)
        # 中文句标 zh（跳过翻译）；非中文句不能沿用文件级 zh 标签（否则会漏翻），
        # 标成空串让下游按"未知语种"处理（照常翻译、不显示语种前缀）
        if _is_mostly_cjk(text):
            seg_lang = "zh"
        elif str(lang) == "zh":
            seg_lang = ""
        else:
            seg_lang = str(lang)
        result.append(Segment(start=start, end=max(start, end), text=text, lang=seg_lang))
    return result


class CloudASREngine:
    """Groq whisper 云端识别：与 ASREngine 同接口，换取低延迟（5-10s 字幕）。

    另兼顾「配额护栏」：Groq 免费层有限速（响应头 x-ratelimit-* 给出余量 / 上限 /
    重置倒计时，实测 whisper-large-v3 约 100 次/天，而一场 16 分钟的会就能用完）。
    每批请求后读一次余量：快用完时通过 on_notice 提示用户（只提一次）；读到
    remaining=0 则本次/下批直接报错交给调用方走本地回退，不再白跑 3 次重试 + 退避。
    """

    def __init__(self, settings: Settings,
                 on_notice: Callable[[str], None] | None = None):
        key = ((os.getenv("GROQ_API_KEY") or "").strip()
               or (getattr(settings, "groq_api_key", "") or "").strip())
        if not key:
            raise ConfigError("缺少 GROQ_API_KEY：请到 https://console.groq.com 免费注册"
                              "取 key，填入 .env 的 GROQ_API_KEY")
        self._client = openai.OpenAI(base_url=GROQ_BASE_URL, api_key=key,
                                     timeout=CLOUD_TIMEOUT, max_retries=0)
        # 模型/语言/领域提示词都可配：large-v3 比 turbo 更准且实测不更慢；
        # 指定 language 能避免两三秒短句被误判成其它语种；prompt 喂领域词表提升专名准确率
        self._model = (getattr(settings, "groq_asr_model", "") or GROQ_MODEL).strip()
        self._language = (getattr(settings, "asr_language", "") or "").strip()
        self._prompt = (getattr(settings, "asr_prompt", "") or "").strip()
        # 配额（余量从响应头读；读不到就当未知，不影响识别本身）
        self._on_notice = on_notice
        self._quota_warn_at = _int_or(getattr(settings, "groq_quota_warn", 10), 10)
        self._quota_warned = False
        self._quota_exhausted = False
        self._quota_reset_text = ""        # 响应头原样（如 14m24s / 24h0m0s）
        self._quota_reset_at: float | None = None   # monotonic 到期时刻（解析不出来则 None）
        self.remaining_requests: int | None = None
        self.request_limit: int | None = None

    # ------------------------------------------------------------ 请求 / 配额
    def _create(self, kwargs: dict) -> tuple[object, object]:
        """发一次识别请求，返回 (解析后的响应, 响应头)。

        真实 SDK 走 ``with_raw_response`` 才拿得到 Groq 的限速头；拿不到（假 client /
        老 SDK）就退回普通 ``create()`` —— 配额提示只是增强，不能因为读不到头
        而影响识别本身。
        """
        resource = self._client.audio.transcriptions
        raw = getattr(resource, "with_raw_response", None)
        if raw is not None:
            r = raw.create(**kwargs)
            headers = getattr(r, "headers", None)
            parse = getattr(r, "parse", None)
            return (parse() if callable(parse) else r), headers
        return resource.create(**kwargs), None

    def _notice(self, msg: str) -> None:
        """给 Recorder 的状态栏回调投一条提示（没接回调就只进日志）。"""
        logger.warning("云端识别提示：%s", msg)
        cb = self._on_notice
        if cb is not None:
            try:
                cb(msg)
            except Exception:
                pass                 # 提示投不出去绝不能反噬识别

    def _note_quota(self, headers) -> None:
        """读 Groq 限速头（x-ratelimit-*）→ 记余量，快用完时提示一次。

        头里没有这些字段（假 client / 服务端没给）→ 当未知，什么都不做。
        """
        remaining = _header_int(headers, "x-ratelimit-remaining-requests")
        if remaining is None:
            return
        limit = _header_int(headers, "x-ratelimit-limit-requests")
        reset = _header_get(headers, "x-ratelimit-reset-requests") or "?"
        if limit is not None:
            self.request_limit = limit
        self.remaining_requests = remaining
        if remaining <= 0:
            # 余量归零：记下重置时刻，本次/下一批直接报错走本地回退（省 3 次重试 + 3s 退避）。
            # 不能永久判死：窗口可能是分钟级（实测 reset 头有 14m24s、24h0m0s 两种），
            # 到点会清位重试。
            self._quota_exhausted = True
            self._quota_reset_text = reset
            secs = _parse_reset_seconds(reset if reset != "?" else None)
            self._quota_reset_at = (time.monotonic() + secs) if secs else None
        # 余量充足时不逐句写日志（一场会几百行没意义）：只在接近阈值时才上 INFO
        level = (logging.INFO if remaining <= max(self._quota_warn_at * 3, 10)
                 else logging.DEBUG)
        logger.log(level, "Groq 配额：剩余 %s / %s（重置 %s）",
                   remaining, self.request_limit if self.request_limit is not None else "?",
                   reset)
        warn_at = self._quota_warn_at
        if warn_at > 0 and not self._quota_warned and remaining <= warn_at:
            self._quota_warned = True
            when = f"{reset} 后重置" if reset and reset != "?" else "稍后重置"
            self._notice(
                f"[提示] 云端识别额度仅剩 {remaining} 次（上限 {self.request_limit or '?'}，{when}）："
                "用完后会自动改用本地识别（字幕延迟会变大，但不会丢句）")

    def _quota_error(self) -> CloudASRError:
        """额度已用尽的报错（带重置倒计时；文案不擅自说「今日」——窗口长短以头为准）。"""
        reset = self._quota_reset_text
        when = f"{reset} 后重置" if reset and reset != "?" else "重置时间未知"
        return CloudASRError(
            f"云端识别额度已用尽（上限 {self.request_limit or '?'} 次，{when}）")

    def _refresh_quota(self) -> None:
        """到重置时刻就清掉「已用尽」（否则短窗口一次打满会误伤整场录制）。"""
        if not self._quota_exhausted:
            return
        if self._quota_reset_at is not None and time.monotonic() >= self._quota_reset_at:
            logger.info("云端识别额度重置时间已到，重新尝试云端识别")
            self._quota_exhausted = False
            self._quota_warned = False
            self._quota_reset_text = ""
            self._quota_reset_at = None
            self.remaining_requests = None

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000,
                   should_stop: Callable[[], bool] | None = None) -> list[Segment]:
        """音频 → Segment 列表（语种自动检测、带时间戳）。

        重试 2 次后仍失败则抛 CloudASRError（Recorder 侧丢弃该批并告警）。
        确定性错误不重试：key 无效/无权限 → CloudASRConfigError（一次性告警），
        其余 4xx（400/404/413/422…）→ CloudASRError（重试只会白耗配额与延迟）。
        should_stop 给出时，退避睡眠切片轮询，停止信号能立刻打断重试。
        """
        if self._quota_exhausted:
            self._refresh_quota()
        if self._quota_exhausted:
            # 上一次请求已明确告知额度为 0：直接报错让调用方走本地回退，
            # 不再白跑 3 次请求 + 1s/2s 退避（那只会让字幕晚 3 秒才开始变慢）。
            raise self._quota_error()
        wav = encode_wav(audio, sample_rate)
        last_error: Exception | None = None
        for attempt in range(CLOUD_MAX_ATTEMPTS):
            try:
                kwargs: dict = dict(
                    model=self._model,
                    file=("utterance.wav", wav, "audio/wav"),
                    response_format="verbose_json",   # 只有 verbose_json 带 segments/language
                    temperature=0.0,                  # 减少幻觉式改写
                )
                if self._language:
                    kwargs["language"] = self._language
                if self._prompt:
                    kwargs["prompt"] = self._prompt
                resp, headers = self._create(kwargs)
                self._note_quota(headers)
            except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
                # 401/403：key 无效或无权限。确定性错误，重试 3 次只是白耗配额
                # 与 3 倍延迟，用户必须改配置才能恢复 → 交给 ConfigError 路径一次性告警。
                raise CloudASRConfigError(
                    f"GROQ_API_KEY 无效或无权限（HTTP {e.status_code}）：请到 "
                    "https://console.groq.com 重新生成 key 并更新 .env"
                ) from e
            except openai.APIStatusError as e:
                # 429/5xx 的响应头里也带限速信息（关键是 remaining=0 那一刻）：
                # 记下来，本次就不再重试了 —— 额度已经没了，再试 2 次只是白等 3 秒。
                self._note_quota(getattr(getattr(e, "response", None), "headers", None))
                if self._quota_exhausted:
                    raise self._quota_error() from e
                # 限速/请求超时/冲突值得退避；其余 4xx（400 参数错、404 模型不存在、
                # 413 音频过大、422 不可处理）都是确定性错误，重试 3 次纯属浪费。
                if e.status_code not in CLOUD_RETRYABLE_STATUS and e.status_code < 500:
                    raise CloudASRError(
                        f"云端识别请求被拒绝（HTTP {e.status_code}）：{e}"
                    ) from e
                last_error = e
                if attempt + 1 < CLOUD_MAX_ATTEMPTS:
                    self._sleep_backoff(attempt, should_stop)
                continue
            except openai.APIConnectionError as e:
                # 连接失败/超时（APITimeoutError 是它的子类）→ 瞬时故障，退避重试
                last_error = e
                if attempt + 1 < CLOUD_MAX_ATTEMPTS:
                    self._sleep_backoff(attempt, should_stop)
                continue
            except openai.APIError as e:
                # 兜底：无法分类的 APIError（如响应校验失败）按瞬时故障处理
                last_error = e
                if attempt + 1 < CLOUD_MAX_ATTEMPTS:
                    self._sleep_backoff(attempt, should_stop)
                continue
            except Exception as e:
                # 非 APIError（SDK 边界异常：参数/编码/连接池）→ 不重试，直接包装。
                # 若让它直穿，识别线程会当场死掉，整场再无字幕。
                raise CloudASRError(f"云端识别请求异常：{e}") from e
            try:
                return _segments_from_response(resp)
            except CloudASRError:
                raise
            except Exception as e:
                # 结构异常（segments 元素缺字段/类型不对）：确定性错误，重试无益
                raise CloudASRError(f"云端识别响应结构异常：{e}") from e
        raise CloudASRError(
            f"云端识别不可用（重试 {CLOUD_MAX_ATTEMPTS - 1} 次仍失败）：{last_error}"
        ) from last_error

    @staticmethod
    def _sleep_backoff(attempt: int, should_stop: Callable[[], bool] | None = None) -> None:
        """退避睡眠；给了 should_stop 就切片轮询，停止信号可立刻打断。

        原实现 time.sleep(1) + time.sleep(2) 无法打断：录制结束时识别线程卡在退避里，
        stop() 只能干等 join，用户感知是「停不下来」。切成 0.1s 一轮后最多多等 0.1s。
        """
        backoff = CLOUD_RETRY_BACKOFF[min(attempt, len(CLOUD_RETRY_BACKOFF) - 1)]
        if should_stop is None:
            time.sleep(backoff)
            return
        deadline = time.monotonic() + backoff
        while time.monotonic() < deadline:
            if should_stop():
                raise CloudASRError("识别被停止")
            time.sleep(CLOUD_STOP_POLL)
