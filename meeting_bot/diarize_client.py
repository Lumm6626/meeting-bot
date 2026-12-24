# -*- coding: utf-8 -*-
"""快速分人的常驻子进程客户端：模型只加载一次，之后只算向量。

为什么要有它：复核发言人时用户等不起。老路子是每次点「复核发言人」都现起一个子进程
跑全量 pyannote —— 先花 20+ 秒把模型读进内存，再按「0.5~1.5 倍会议时长」跑完
（16 分钟的会要 8~24 分钟）。现在改成：

- ``diarize_worker --serve`` 常驻：模型加载一次（20+ 秒）后一直活着，下次请求
  只算向量（毫秒级/段，批量前向）；
- 回合级声纹分人（``fast_identify``）：一个发言回合一条向量，几百段 ≈ 半分钟；
- 子进程崩了（段错误 / 内存爆）只丢这一次请求，下一次自动重启。

协议见 ``diarize_worker.py`` 文件头。本模块不 import torch / pyannote（纯管道客户端，
主进程安全）。
"""
from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

WORKER_MODULE = "meeting_bot.diarize_worker"
# 进度行最多多久刷一次（界面状态栏刷新太频繁只是抖）
PROGRESS_MIN_INTERVAL = 0.4
# 单次请求超时：正常几百段向量 < 2 分钟；模型加载 + 首段前向要 20~40 秒
REQUEST_TIMEOUT = 900.0
POLL_SECONDS = 0.2


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _stderr_target():
    """子进程 stderr 落到 logs/diarize-worker.log（不留 DEVNULL，出问题要能查）。"""
    try:
        directory = _project_root() / "logs"
        directory.mkdir(parents=True, exist_ok=True)
        return open(directory / "diarize-worker.log", "a", encoding="utf-8")
    except Exception:
        return subprocess.DEVNULL


def spawn_worker(token: str = "") -> subprocess.Popen:
    """起一个常驻分人子进程（无控制台窗口；模型由子进程自己加载）。

    ``token``：HF token。**必须显式传进环境变量**（不要只靠 os.environ / 缓存）——
    密钥可能只存在 Windows 凭据管理器（keyring）里，父进程 settings 里有、环境变量
    里没有；子进程拿不到 token 就加载不了声纹模型（PyTorch 权重要从 HF 取），
    于是每次快速分人都失败回落 —— 提速整个落空。
    PYTHONIOENCODING 也要强制写 utf-8：用户的 gbk 会把协议通道的 UTF-8 JSON 解坏。
    """
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    if str(token or "").strip():
        env["HF_TOKEN"] = str(token).strip()
    err = _stderr_target()
    kwargs: dict[str, Any] = dict(
        cwd=str(_project_root()), env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
        text=True, encoding="utf-8", errors="replace", bufsize=1)
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        return subprocess.Popen([sys.executable, "-m", WORKER_MODULE, "--serve"], **kwargs)
    finally:
        if err is not subprocess.DEVNULL:
            try:
                err.close()
            except Exception:
                pass


def _pump(proc: subprocess.Popen, lines: "queue.Queue[dict | None]") -> None:
    """后台读子进程 stdout：每行解析成 dict 投队列；EOF 投 None（子进程退出了）。"""
    try:
        for raw in proc.stdout or ():
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except ValueError:
                logger.warning("分人子进程输出了非协议行（已忽略）：%.200s", raw)
                continue
            if isinstance(obj, dict):
                lines.put(obj)
    except Exception:
        pass
    finally:
        lines.put(None)


class FastDiarizer:
    """常驻「快速分人」客户端。

    用法::

        client = FastDiarizer()
        result = client.fast_diarize(wav, turns, num_speakers=0,
                                     first_index=0,
                                     library=voiceprints.export_people(),
                                     on_progress=lambda done, total: ...)
        client.close()

    ``result``：``{"spans": [[s, e, label], ...], "names": {label: 姓名},
    "scores": {...}, "counts": {...}, "embeddings": {label: [float]}, "elapsed": s}``；
    失败抛 :class:`DiarizeWorkerError`（调用方降级，不要把复核流程弄死）。
    """

    def __init__(self, spawn: Callable[[], subprocess.Popen] | None = None,
                 timeout: float = REQUEST_TIMEOUT, token: str = "") -> None:
        self._spawn = spawn or (lambda: spawn_worker(token))
        self._timeout = float(timeout)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._lines: "queue.Queue[dict | None]" = queue.Queue()
        self._closed = False
        self._next_id = 0

    # ------------------------------------------------------------ 子进程
    def _alive(self) -> bool:
        proc = self._proc
        return (proc is not None and proc.poll() is None
                and self._reader is not None and self._reader.is_alive())

    def _ensure_proc(self) -> subprocess.Popen:
        if self._closed:
            raise DiarizeWorkerError("分人子进程已关闭（不再重启）")
        if self._alive():
            return self._proc                        # type: ignore[return-value]
        self._discard_proc()
        try:
            proc = self._spawn()
        except Exception as e:
            raise DiarizeWorkerError(f"分人子进程启动失败：{e}") from e
        lines: "queue.Queue[dict | None]" = queue.Queue()
        reader = threading.Thread(target=_pump, args=(proc, lines),
                                  name="diarize-worker-reader", daemon=True)
        try:
            reader.start()
        except Exception as e:
            try:
                proc.kill()
            except Exception:
                pass
            raise DiarizeWorkerError(f"分人子进程读线程启动失败：{e}") from e
        self._proc, self._reader, self._lines = proc, reader, lines
        logger.info("分人子进程已启动（pid=%s）", getattr(proc, "pid", "?"))
        return proc

    def _discard_proc(self) -> None:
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
                    try:
                        proc.wait(timeout=1.0)     # 收殳（不然 POSIX 下留僵尸）
                    except Exception:
                        pass
        except Exception:
            pass
        for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    # ------------------------------------------------------------ 对外
    def _request(self, request: dict,
                 on_progress: Callable[[int, int], None] | None = None) -> dict:
        """发一条请求并等它的响应（按 id 匹配；进度行回调；超时/崩溃抛错）。"""
        with self._lock:
            self._next_id += 1
            request_id = self._next_id
            request = dict(request)
            request["id"] = request_id
            proc = self._ensure_proc()
            try:
                proc.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
                proc.stdin.flush()
            except Exception as e:
                self._discard_proc()
                raise DiarizeWorkerError(f"分人子进程不可写（已重启）：{e}") from e
            started = time.monotonic()
            last_progress = 0.0
            while True:
                try:
                    resp = self._lines.get(timeout=POLL_SECONDS)
                except queue.Empty:
                    if self._closed:
                        self._discard_proc()
                        raise DiarizeWorkerError("分人子进程正在关闭")
                    if time.monotonic() - started >= self._timeout:
                        self._discard_proc()
                        raise DiarizeWorkerError(
                            f"分人子进程 {self._timeout:.0f} 秒无响应（已重启）")
                    continue
                if resp is None:                 # EOF：子进程死了
                    code = proc.poll()
                    self._discard_proc()
                    raise DiarizeWorkerError(
                        f"分人子进程异常退出（exit={code}），下次会自动重启")
                if resp.get("id") != request_id:
                    continue                      # 上一次请求的残行 / 无 id 的噪声
                if "progress" in resp:
                    now = time.monotonic()
                    if on_progress is not None and (now - last_progress) >= PROGRESS_MIN_INTERVAL:
                        last_progress = now
                        try:
                            done, total = resp["progress"]
                            on_progress(int(done), int(total))
                        except Exception:
                            pass
                    continue
                if "stage" in resp:
                    continue                      # 只是「开始加载模型」之类的阶段行
                break
        if not resp.get("ok"):
            detail = str(resp.get("error") or "分人子进程报错")
            logger.warning("分人子进程报错：%s", detail)
            raise DiarizeWorkerError(detail)
        return resp

    def fast_diarize(self, wav: str | Path, turns,
                     num_speakers: int = 0, first_index: int = 0,
                     library: dict | None = None,
                     on_progress: Callable[[int, int], None] | None = None,
                     threshold: float = 0.0, tracks: dict | None = None) -> dict:
        """回合级声纹分人（一个发言回合一条向量，几百段 ≈ 半分钟）。

        阻塞直到出结果；``on_progress(done, total)`` 随批次回调（同线程）。
        """
        request = {"op": "fast", "wav": str(wav),
                   "turns": [[float(a), float(b)] for a, b in turns],
                   "num_speakers": int(num_speakers or 0),
                   "first_index": int(first_index or 0),
                   "threshold": float(threshold or 0.0)}
        if library:
            request["library"] = library
        if tracks:
            # 分轨（系统声音 / 麦克风）：让子进程每个窗口挑最响的那一路，
            # 避免混音里的回声和别人说话的声音污染声纹
            request["tracks"] = {str(k): str(v) for k, v in dict(tracks).items() if v}
        return self._request(request, on_progress=on_progress)

    def embed_spans(self, wav: str | Path, spans,
                    tracks: dict | None = None) -> list[float]:
        """给一组时间区间，算它们的**平均声纹向量**（复核过但日志里没向量的场次补学用）。

        返回 L2 归一化后的向量（list[float]）；算不出来返回空列表。
        """
        request = {"op": "embed", "wav": str(wav),
                   "spans": [[float(a), float(b)] for a, b in spans]}
        if tracks:
            request["tracks"] = {str(k): str(v) for k, v in dict(tracks).items() if v}
        resp = self._request(request)
        try:
            return [float(x) for x in (resp.get("vector") or [])]
        except (TypeError, ValueError):
            return []

    def close(self) -> None:
        """收掉子进程（退程序时调用，幂等；终态不再重启）。"""
        self._closed = True
        if not self._lock.acquire(timeout=1.0):
            proc, self._proc = self._proc, None
            self._reader = None
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
            return
        try:
            proc = self._proc
            if proc is None:
                return
            try:
                if proc.stdin is not None and proc.poll() is None:
                    proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
                    proc.stdin.flush()
                proc.wait(timeout=1.5)
            except Exception:
                pass
            self._discard_proc()
            logger.info("分人子进程已关闭")
        finally:
            self._lock.release()


class DiarizeWorkerError(RuntimeError):
    """分人子进程不可用 / 报错 / 超时（调用方降级处理，不要弄死复核流程）。"""
