# -*- coding: utf-8 -*-
"""运行日志（logging_setup）：事件日志 + 崩溃现场 + 未捕获异常。

这些测试会真的把 faulthandler 接上、真的改 sys.excepthook —— 都指向 tmp_path 下的
临时日志文件，不会污染项目 logs/；每个用例前后把全局状态存回。
"""
from __future__ import annotations

import faulthandler
import io
import logging
import os
import subprocess
import sys
import threading
import types
from datetime import datetime
from pathlib import Path

import pytest

from meeting_bot import logging_setup


@pytest.fixture(autouse=True)
def _fresh_logging_state():
    """每个用例都从干净状态起（setup_logging 自身是幂等全局单例）。

    它改全局（root handler / excepthook / faulthandler），退出时必须恢复，
    否则后面的测试会继承我们指向 tmp_path 的临时日志。
    """
    root = logging.getLogger()
    saved = (logging_setup._log_path, logging_setup._crash_stream,
             logging_setup._initialized, sys.excepthook, threading.excepthook)
    saved_handlers = list(root.handlers)
    logging_setup._log_path = None
    logging_setup._crash_stream = None
    logging_setup._initialized = False
    yield
    for h in list(root.handlers):
        if getattr(h, "_meeting_bot_log", False):
            try:
                h.close()
            except Exception:
                pass
            root.removeHandler(h)
    for h in saved_handlers:                    # 被我们摘掉的旧 handler 放回去
        if getattr(h, "_meeting_bot_log", False) and h not in root.handlers:
            root.addHandler(h)
    (logging_setup._log_path, logging_setup._crash_stream,
     logging_setup._initialized, sys.excepthook, threading.excepthook) = saved


def _read(path: Path) -> str:
    for h in logging.getLogger().handlers:      # 冲掉 handler 缓冲再读文件
        try:
            h.flush()
        except Exception:
            pass
    return path.read_text(encoding="utf-8", errors="replace")


def test_setup_logging_writes_events_to_daily_file(tmp_path):
    """日志写到 logs/meeting-YYYYMMDD.log，事件（带时间/级别/线程名）落盘。"""
    path = logging_setup.setup_logging(tmp_path)
    assert path.parent == tmp_path
    assert path.name == f"meeting-{datetime.now():%Y%m%d}.log"

    logging.getLogger("meeting_bot.test").info("hello 日志 %s", 42)
    logging.getLogger("meeting_bot.test").warning("警告一行")

    text = _read(path)
    assert "hello 日志 42" in text
    assert "警告一行" in text
    assert "WARNING" in text and "INFO" in text
    assert "[MainThread]" in text            # 线程名进日志：多线程崩溃时才有用


def test_setup_logging_is_idempotent(tmp_path):
    """重复调用返回同一路径、不重复挂 handler（否则一行日志会写多遍）。"""
    first = logging_setup.setup_logging(tmp_path)
    before = len(logging.getLogger().handlers)
    second = logging_setup.setup_logging(tmp_path / "should-not-be-used")
    assert first == second
    assert len(logging.getLogger().handlers) == before

    logger = logging.getLogger("meeting_bot.test")
    logger.info("只出现一次")
    assert _read(first).count("只出现一次") == 1


def test_setup_logging_enables_faulthandler(tmp_path, monkeypatch):
    """faulthandler 必须接到**我们的日志文件**上，且 all_threads=True。

    不能用 faulthandler.is_enabled() 断言 —— pytest 自己的 faulthandler 插件已经
    开了，那个断言永远为真（假测试）。要断言的是「接的是哪个 file」。
    """
    calls: list[dict] = []
    real_enable = faulthandler.enable

    def spy_enable(*args, **kwargs):
        calls.append(dict(kwargs))
        return real_enable(*args, **kwargs)

    monkeypatch.setattr(logging_setup.faulthandler, "enable", spy_enable)
    logging_setup.setup_logging(tmp_path)

    assert len(calls) == 1, calls
    assert calls[0].get("all_threads") is True
    assert calls[0].get("file") is logging_setup._crash_stream
    assert logging_setup._crash_stream is not None
    assert logging_setup._crash_stream.name.endswith(".log")
    assert logging_setup._crash_stream.closed is False


def test_uncaught_exception_is_logged(tmp_path):
    """未捕获异常（pythonw 下本来直接丢进虚空）→ 连栈写进日志。"""
    path = logging_setup.setup_logging(tmp_path)
    try:
        raise ValueError("炸了-主线程")
    except ValueError:
        sys.excepthook(*sys.exc_info())

    text = _read(path)
    assert "未捕获异常" in text
    assert "ValueError: 炸了-主线程" in text
    assert "Traceback" in text


def test_thread_exception_is_logged(tmp_path):
    """后台线程的未捕获异常也要落盘，并带上线程名。"""
    path = logging_setup.setup_logging(tmp_path)
    try:
        raise RuntimeError("炸了-子线程")
    except RuntimeError:
        exc_type, exc, tb = sys.exc_info()
        threading.excepthook(types.SimpleNamespace(
            exc_type=exc_type, exc_value=exc, exc_traceback=tb,
            thread=types.SimpleNamespace(name="asr-worker-1")))

    text = _read(path)
    assert "asr-worker-1" in text
    assert "RuntimeError: 炸了-子线程" in text


def test_log_stream_splits_stderr_text():
    """pythonw 下 sys.stderr 是 None：接成写日志的流，逐行转成日志（不吞真异常文本）。"""
    records: list[str] = []

    class _Cap(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = logging.getLogger("meeting_bot.test.stderr")
    logger.setLevel(logging.INFO)
    logger.handlers.append(_Cap())
    stream = logging_setup._LogStream(logger)
    try:
        stream.write("第一行\n第二")
        stream.write("行\r第三行\n")
    finally:
        logger.handlers.clear()

    assert any("第一行" in r for r in records)
    assert any("第二行" in r for r in records)      # 跨 write 调用的半行拼起来
    assert any("第三行" in r for r in records)      # \r 也算换行（进度条之类）
    assert stream.isatty() is False
    assert stream.errors == "replace"
    with pytest.raises(io.UnsupportedOperation):     # 没真实 fd：按 io 约定抛
        stream.fileno()


def test_log_stream_write_is_reentrant_safe(monkeypatch):
    """handler 报错 → traceback 又写回 sys.stderr（就是这个流）时不能无限递归。"""

    class _Boom(logging.Handler):
        """像 FileHandler 那样：emit 报错 → handleError 把 traceback 打到 sys.stderr。"""

        def emit(self, record):
            try:
                raise RuntimeError("磁盘满了")
            except Exception:
                self.handleError(record)

    logger = logging.getLogger("meeting_bot.test.reentrant")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(_Boom())
    stream = logging_setup._LogStream(logger)
    monkeypatch.setattr(sys, "stderr", stream)      # 模拟 pythonw：stderr 就是我们的流
    try:
        # 外层写 → 进 logger → handler 报错 → 把 traceback 写回 stream（重入）→ 被吐掉
        assert stream.write("外层\n") == len("外层\n")
    finally:
        logger.handlers.clear()
        logger.propagate = True


def test_setup_logging_never_raises_when_no_writable_dir(tmp_path, monkeypatch):
    """一个可写目录都找不到：返回 None、不抛，仍装好 excepthook（日志不能变成新的退出原因）。"""
    monkeypatch.setattr(logging_setup, "_open_log_file", lambda d: (None, None))
    before_hook = sys.excepthook
    assert logging_setup.setup_logging(tmp_path) is None
    assert sys.excepthook is not before_hook, "即使不写文件，excepthook 也要装上"
    assert logging_setup.setup_logging(tmp_path) is None    # 幂等，不再重试


def test_setup_logging_falls_back_when_dir_unusable(tmp_path):
    """指定目录不可用（同名文件占位 → mkdir 失败）→ 退到临时目录，别把程序弄死。"""
    blocked = tmp_path / "blocked"
    blocked.write_text("我是文件，不是目录", encoding="utf-8")
    path = logging_setup.setup_logging(blocked)
    assert path is not None
    assert path.exists()
    assert path.parent != blocked


def test_setup_logging_rewrites_stale_handler(tmp_path):
    """别的用例/别处留下过指向旧文件的 handler 时：摘掉旧的，别让新日志写进旧文件。"""
    first = logging_setup.setup_logging(tmp_path / "a")
    logging.getLogger("meeting_bot.test").info("A 文件里的")
    assert "A 文件里的" in _read(first)

    # 模拟「重新初始化到另一个目录」
    logging_setup._initialized = False
    logging_setup._log_path = None
    second = logging_setup.setup_logging(tmp_path / "b")
    logging.getLogger("meeting_bot.test").info("B 文件里的")

    assert "B 文件里的" in _read(second)
    assert "B 文件里的" not in _read(first)


_CRASH_SCRIPT = r"""
import faulthandler, sys
from meeting_bot.logging_setup import setup_logging

setup_logging(sys.argv[1])
faulthandler._sigsegv()        # 模拟段错误：日志里必须留下崩溃现场
"""


def test_real_segfault_leaves_crash_dump_in_log(tmp_path):
    """真的段错误 → 日志文件里有崩溃栈（这就是「它自己关了」的现场）。"""
    root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([sys.executable, "-c", _CRASH_SCRIPT, str(tmp_path)],
                          cwd=str(root), env=env, capture_output=True, timeout=120)
    assert proc.returncode != 0, "子进程应当因段错误而异常退出"

    logs = list(tmp_path.glob("meeting-*.log"))
    assert logs, "日志文件都没建出来"
    text = logs[0].read_text(encoding="utf-8", errors="replace")
    lowered = text.lower()
    assert ("segmentation fault" in lowered or "fatal exception" in lowered
            or "access violation" in lowered), text[-2000:]
    assert "Current thread" in text, text[-2000:]
