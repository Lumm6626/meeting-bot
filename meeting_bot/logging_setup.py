# -*- coding: utf-8 -*-
"""运行日志：把「用着用着就自动关闭」变成能查的记录。

为什么要有这个：桌面快捷方式用 pythonw 启动 —— 没有控制台、没有 stderr，程序也
从来没配过 logging。进程被段错误打死时不留下任何痕迹，只能靠翻录音文件、比 mtime
反推（2026-12-15 实测就是这么查的，花了不少时间）。

这里做四件事：

1. 事件日志写 ``logs/meeting-YYYYMMDD.log``（按天切，逐行 flush —— 段错误时缓冲里
   的日志也会丢，所以必须每条即写）；
2. ``faulthandler`` 接上同一个文件（all_threads=True）：段错误 / 访问冲突会把崩溃
   线程的调用栈直接写进去，那就是「它自己关了」的现场；
3. ``sys.excepthook`` / ``threading.excepthook`` 接管：未捕获异常（含 Qt 槽里冒出来
   的）全部落盘；pythonw 下 ``sys.stderr`` 是 None，一并接成写日志的流；
4. 正常退出时由调用方记一行「退出」—— 日志里缺这一行，就说明进程是被硬打断的。

只记事件与错误，不记会议内容（隐私），也不记密钥。
"""
from __future__ import annotations

import faulthandler
import io
import logging
import sys
import tempfile
import threading
import traceback
import warnings
from datetime import datetime
from pathlib import Path

from .config import PROJECT_ROOT

LOGGER_NAME = "meeting_bot"
_LINE_FORMAT = "%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_log_path: Path | None = None
_initialized = False            # setup_logging 已跑过（即使没日志文件可写）
_crash_stream = None            # 必须持有引用：被 GC 关掉 faulthandler 就没处写了


def log_dir() -> Path:
    """日志目录：<项目根>/logs（跟产物目录无关，产物可能被改到别处）。"""
    return Path(PROJECT_ROOT) / "logs"


class _NoiseFilter(logging.Filter):
    """丢掉已知无害的刷屏噪音。

    soundcard 的采集抖动警告在真实会议里会刷成百上千行（它也拦不住 warnings 过滤
    器），而它已经有 dropped_chunks 汇总进状态栏 → 这里从日志里滤掉。
    """

    _NOISE = ("SoundcardRuntimeWarning: data discontinuity in recording",)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        return not any(n in msg for n in self._NOISE)


class _LogStream:
    """把写向 sys.stderr 的文本（pythonw 下本来是 None）转成日志行。"""

    encoding = "utf-8"
    errors = "replace"
    closed = False

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger
        self._buf = ""
        self._busy = False

    def fileno(self) -> int:
        """没有真实 fd：按 io 约定抛 UnsupportedOperation（让调用方走兼容分支，
        而不是抛 AttributeError）。"""
        raise io.UnsupportedOperation("fileno not supported")

    def write(self, text: str) -> int:
        if not text:
            return 0
        if self._busy:                 # 重入（如 handler 报错 → traceback 又写回 stderr）：吐掉
            return len(str(text))
        self._busy = True
        try:
            self._buf += str(text)
            for sep in ("\n", "\r"):
                while sep in self._buf:
                    line, self._buf = self._buf.split(sep, 1)
                    line = line.strip()
                    if line:
                        self._logger.info("stderr: %s", line)
            if len(self._buf) > 4096:          # 怪东西一直不换行：别把内存吃掉
                self._buf = self._buf[-512:]
        finally:
            self._busy = False
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True


def _install_excepthooks(logger: logging.Logger) -> None:
    """未捕获异常落盘（pythonw 下原本直接丢进虚空，什么也看不到）。"""

    def _hook(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            logger.info("用户中断（Ctrl+C）")
            return
        logger.error("未捕获异常：\n%s",
                     "".join(traceback.format_exception(exc_type, exc, tb)))

    def _thread_hook(args) -> None:
        if args.exc_type is SystemExit:
            return
        name = getattr(args.thread, "name", "?")
        logger.error("线程 %s 未捕获异常：\n%s", name,
                     "".join(traceback.format_exception(
                         args.exc_type, args.exc_value, args.exc_traceback)))

    sys.excepthook = _hook
    threading.excepthook = _thread_hook


def _open_log_file(directory: str | Path | None) -> tuple[Path | None, logging.Handler | None]:
    """找个能写的目录把日志文件打开（写不出去就返回 (None, None)，绝不抛）。

    依次试：指定目录 / <项目根>/logs → 系统临时目录。日志自己起不来不能反过来把
    程序弄死在启动阶段（那正好就是我们要灭的症状），甚至写不了也能跑。
    """
    candidates: list[Path] = []
    if directory is not None:
        candidates.append(Path(directory))
    else:
        candidates.append(log_dir())
    candidates.append(Path(tempfile.gettempdir()) / "meeting-bot-logs")
    for target in candidates:
        try:
            target.mkdir(parents=True, exist_ok=True)
            path = target / f"meeting-{datetime.now():%Y%m%d}.log"
            handler = logging.FileHandler(path, encoding="utf-8")
        except Exception:
            continue
        return path, handler
    return None, None


def setup_logging(directory: str | Path | None = None,
                  level: int = logging.INFO) -> Path | None:
    """初始化日志（幂等：重复调用返回同一路径，不会重复挂 handler）。

    返回日志文件路径；一个可写的目录都找不到时返回 None（只装 excepthook，不写文件）
    —— **绝不抛异常**，日志不能成为新的「启动即退出」原因。
    应尽量早调用（在创建 QApplication 之前）：越早接管，越不会错过启动阶段的崩溃。
    """
    global _log_path, _crash_stream, _initialized
    if _initialized:
        return _log_path
    _initialized = True

    path, handler = _open_log_file(directory)
    logger = logging.getLogger(LOGGER_NAME)
    if handler is not None and path is not None:
        handler.setFormatter(logging.Formatter(_LINE_FORMAT, datefmt=_DATE_FORMAT))
        handler.addFilter(_NoiseFilter())
        handler._meeting_bot_log = True       # type: ignore[attr-defined]
        root = logging.getLogger()
        root.setLevel(level)
        # 摘掉旧的日志 handler（正常跑只会有 0 个；测试里反复初始化时避免两份 handler
        # 抢同一个文件，也别把陈旧的已关闭 handler 留在 root 上把新日志全吞了）
        for stale in [h for h in list(root.handlers)
                      if getattr(h, "_meeting_bot_log", False)]:
            try:
                stale.close()
            except Exception:
                pass
            root.removeHandler(stale)
        root.addHandler(handler)
        logger.setLevel(level)
        logger.info("---- 日志已接上：%s ----", path)

        # 第三方库 warnings 也进日志（warnings.warn → logging）；但 soundcard 的采集抖动
        # 告警会把日志淹掉（实测 20 秒 25 条），它已有 dropped_chunks 汇总，这里静音。
        logging.captureWarnings(True)
        warnings.filterwarnings("ignore", message="data discontinuity in recording")
        # 第三方库的逐请求 INFO 太吵（一场会几百行 httpx 请求日志）→ 只留告警以上
        for noisy in ("httpx", "httpcore", "urllib3", "openai"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        # 崩溃现场：段错误 / 访问冲突时 faulthandler 把各线程栈直接写进同一个文件
        try:
            _crash_stream = open(path, "a", encoding="utf-8", buffering=1)
            faulthandler.enable(file=_crash_stream, all_threads=True)
        except Exception:
            _crash_stream = None

    _install_excepthooks(logger)
    if sys.stderr is None:                # pythonw 启动：没有 stderr，接成日志流
        sys.stderr = _LogStream(logger)   # type: ignore[assignment]
    _log_path = path
    return path


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    """取一个挂在 meeting_bot 名下的 logger（供各模块统一调用）。"""
    return logging.getLogger(name)
