# -*- coding: utf-8 -*-
"""说话人标注子进程：在独立进程里跑 pyannote / 声纹模型（不加载 Qt）。

为什么要独立进程：实测在创建过 QApplication 的进程里加载 pyannote 模型会
**段错误崩溃**（Qt 与 torch 的 OpenMP/DLL 冲突），而同样代码在纯脚本里正常。
把重活放到子进程后：
- 主程序不会因为标注崩溃（子进程崩了只表现为一条失败告警）；
- 也顺带绕开 torch 抢 GIL 拖慢界面。

两种模式（一次性命令，跑完就退）：
- 全量（默认）：pyannote 聚类全段音频，精确但慢（0.5~1.5 倍会议时长）；
- 快速（``--fast``）：只对「发言回合」算声纹向量再做聚类（秒级~1 分钟），
  用于会议结束后**立刻**出带人名的纪要（见 ``fast_identify``）。

第三种模式「常驻」（2026-12-23 加，交互复核用）：
- ``--serve``：模型只加载一次（冷启动 20+ 秒），之后每个请求只算向量，按行 JSON
  收发（stdin 请求 / stdout 响应 / 进度行）。批量前向 + 按长度分桶，16 分钟的会
  实测 90 段向量 ≈ 12 秒（逐条要 52 秒）。

用法（由 app.py 调用）：
    python -m meeting_bot.diarize_worker --wav <录音.wav> [--num-speakers N] --out <结果.json>
    python -m meeting_bot.diarize_worker --wav <录音.wav> --fast --spans <回合.json> --out <结果.json>
    python -m meeting_bot.diarize_worker --serve
输出 JSON：
    {"ok": true, "spans": [[start, end, "SPEAKER_00"], ...],
     "embeddings": {"SPEAKER_00": [0.1, ...]}, "error": null}
    快速模式额外带 "names": {"SPEAKER_00": "Peter Ren"} 与 "scores"。

常驻模式协议（行分隔 JSON；响应是纯 ASCII JSON）：
    请求 {"id": 1, "op": "fast", "wav": "<路径>", "turns": [[start, end], ...],
          "num_speakers": 0, "first_index": 0,
          "library": {"张总": [[向量...], ...]}}      # library 可省略
    进度 {"progress": [done, total], "id": 1}
    响应 {"id": 1, "ok": true, "spans": [...], "names": {...}, "scores": {...},
          "counts": {...}, "embeddings": {...}, "elapsed": 12.3}
         {"id": 1, "ok": false, "error": "..."}
    {"op": "quit"} 或 stdin 关闭 → 退出
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

# 声纹窗口按「长度桶」统一：只剪不补（补零会把向量带偏，实测余弦只剩 0.22）。
# 桶 = 从长到短，取第一个 ≤ 窗口长度的桶；比最短桶还短的就丢掉（留给 classify 的
# 时间邻近兜底）。
EMBED_BUCKETS = (3.0, 2.5, 2.0, 1.5)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="会议说话人标注（独立进程）")
    parser.add_argument("--wav", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--num-speakers", type=int, default=0)
    parser.add_argument("--fast", action="store_true",
                        help="快速模式：按发言回合算声纹向量再聚类（1~2 分钟）")
    parser.add_argument("--spans", default="",
                        help="快速模式的发言回合 JSON：[[start, end], ...]")
    parser.add_argument("--first-index", type=int, default=0,
                        help="新建声纹标签的起始编号（避免与已有 SPEAKER_xx 撞车）")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="快速模式：单段认人的余弦阈值（0=用默认）")
    parser.add_argument("--serve", action="store_true",
                        help="常驻模式：模型加载一次，按行 JSON 接 fast 请求（见文件头）")
    args = parser.parse_args(argv)

    if args.serve:
        return _serve()

    if not args.wav or not args.out:
        parser.error("一次性模式需要 --wav 与 --out（或用 --serve）")
    out_path = Path(args.out)
    result: dict = {"ok": False, "spans": [], "embeddings": {}, "error": None}
    try:
        if args.fast:
            result = _run_fast(args, result)
        else:
            result = _run_full(args, result)
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()[-2000:]
    try:
        out_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return 0 if result.get("ok") else 1


def _read_wav(path: str):
    import numpy as np
    import soundfile as sf

    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) > 1:
        audio = np.asarray(audio)[:, 0]
    return np.asarray(audio, dtype=np.float32), int(sample_rate)


def _run_full(args, result: dict) -> dict:
    from meeting_bot.config import load_settings
    from meeting_bot.diarization import Diarizer
    from meeting_bot.voiceprints import compute_speaker_embeddings

    import numpy as np

    settings = load_settings()
    audio, sample_rate = _read_wav(args.wav)
    diarizer = Diarizer(settings)
    spans = diarizer.label(audio, sample_rate,
                           num_speakers=(args.num_speakers or None))
    result["spans"] = [[float(s), float(e), str(lbl)] for s, e, lbl in spans]
    try:
        embs = compute_speaker_embeddings(
            audio, sample_rate, spans, token=settings.hf_token)
        result["embeddings"] = {
            str(k): [float(x) for x in np.asarray(v).ravel()]
            for k, v in (embs or {}).items()}
    except Exception as e:       # 声纹是增强项：算不出来不影响标注结果
        result["embedding_error"] = f"{type(e).__name__}: {e}"
    result["ok"] = True
    return result


def _embed_windows(audio, sample_rate: int, windows, embed_batch,
                   progress=None) -> list:
    """对 ``windows`` 逐段算声纹向量（按长度分桶 + 批量前向）。返回与 windows 等长的列表。

    **只剪不补**：先把窗口裁到 ``[0, 音频时长]``，再取第一个 ≤ 窗口长度的桶，只取
    ``[start, start+桶长]`` 这一段真实音频 —— 不补零（实测 2 秒补到 3 秒后向量余弦
    只剩 0.22），也不把起点往左挪（那会算到窗口之外的另一个人）。
    窗口完全超出音频 / 裁完比最短桶还短 → 该位置留 ``None``（classify 有时间邻近兜底）。
    整桶批量失败（尺寸/内存异常）→ 退回逐条，别让整场白算。
    """
    import numpy as np

    out: list = [None] * len(windows)
    if not windows:
        return out
    # ``audio`` 可以是单条数组（混音），也可以是 {轨道名: 数组}（分轨 + 混音）——
    # 分轨时每个窗口挑**最响的那一路**：混音里麦克风把扬声器里放的远端声音又录了
    # 一遍（回声），现场多人时还混着别人；分轨里这些是分开的。
    if isinstance(audio, dict):
        arrays = {}
        for key, value in audio.items():
            if value is None:
                continue
            arr = np.asarray(value, dtype=np.float32).ravel()
            if arr.size:
                arrays[str(key)] = arr
    else:
        arr = np.asarray(audio, dtype=np.float32).ravel()
        arrays = {"mix": arr} if arr.size else {}
    if not arrays or int(sample_rate) <= 0:
        return out
    audio_size = min(int(a.size) for a in arrays.values())
    if audio_size <= 0:
        return out
    duration = audio_size / float(sample_rate)
    grouped: dict[float, tuple[list, list]] = {}
    for pos, (_idx, start, end) in enumerate(windows):
        try:
            lo = max(0.0, float(start))
            hi = min(duration, float(end))
        except (TypeError, ValueError):
            continue
        span = hi - lo
        if not (span > 0.0):
            continue
        bucket = next((b for b in EMBED_BUCKETS if span >= b), None)
        if bucket is None:
            continue                      # 比最短桶还短：不值得算
        width = int(round(bucket * sample_rate))
        first = int(round(lo * sample_rate))
        last = first + width
        if width <= 0 or last > audio_size:
            continue                      # 越界（理论上被上面的裁剪挡掉了）：跳过
        best_piece, best_rms = None, -1.0
        for arr in arrays.values():
            piece = np.asarray(arr[first:last], dtype=np.float32)
            if piece.size != width:
                continue
            rms = float(np.sqrt(float((piece * piece).mean())))
            if rms > best_rms:
                best_piece, best_rms = piece, rms
        if best_piece is None:
            continue
        entry = grouped.setdefault(bucket, ([], []))
        entry[0].append(best_piece)
        entry[1].append(pos)
    total = sum(len(v[0]) for v in grouped.values())
    done = 0
    for _bucket, (chunks, positions) in sorted(grouped.items(), reverse=True):
        if progress is not None:
            progress(done, total)
        try:
            vectors = list(embed_batch(chunks, sample_rate))
            if len(vectors) != len(chunks):
                raise RuntimeError(f"批量返回数量不对（{len(vectors)} != {len(chunks)}）")
        except Exception:                 # 整桶失败：退回逐条，别让整场白算
            vectors = []
            for chunk in chunks:
                try:
                    one = list(embed_batch([chunk], sample_rate))
                except Exception:
                    one = []
                vectors.append(one[0] if len(one) == 1 else None)
        for pos, vec in zip(positions, vectors):
            if vec is None:
                continue
            arr = np.asarray(vec, dtype=np.float32).ravel()
            if arr.size and np.all(np.isfinite(arr)):
                out[pos] = arr
        done += len(chunks)
        if progress is not None:
            progress(done, total)
    return out


class _JsonLibrary:
    """声纹库的只读替身（把 JSON 里的「姓名 → 向量列表」包成 ``match``）。

    认人逻辑与 ``VoiceprintLibrary.match`` 一致：每人取最像的一条，≥ 阈值才留，
    按分数降序、同分按姓名排（结果稳定，测试/界面不会随机换顺序）。
    """

    def __init__(self, data: dict | None) -> None:
        import numpy as np

        self._people: dict[str, list] = {}
        for name, vectors in dict(data or {}).items():
            cleaned = []
            for vec in vectors or []:
                try:
                    arr = np.asarray(vec, dtype=np.float64).ravel()
                except (TypeError, ValueError):     # 脏数据（老版本 / 手工改过的库）
                    continue
                if arr.size and np.all(np.isfinite(arr)) and float(np.linalg.norm(arr)) > 0:
                    cleaned.append(arr)
            if cleaned:
                self._people[str(name)] = cleaned

    def match(self, vector, threshold: float = 0.75) -> list[tuple[str, float]]:
        import numpy as np

        query = np.asarray(vector, dtype=np.float64).ravel()
        if query.size == 0 or not np.all(np.isfinite(query)):
            return []
        norm = float(np.linalg.norm(query))
        if norm <= 0.0:
            return []
        hits: list[tuple[str, float]] = []
        for name, vectors in self._people.items():
            best = -1.0
            for vec in vectors:
                if vec.size != query.size:
                    continue
                other = float(np.linalg.norm(vec))
                if other <= 0.0:
                    continue
                score = float(np.dot(query, vec) / (norm * other))
                best = max(best, max(-1.0, min(1.0, score)))
            if best >= float(threshold):
                hits.append((name, best))
        hits.sort(key=lambda item: (-item[1], item[0]))
        return hits


def _fast_result(audio, sample_rate: int, turns: list[tuple[float, float]],
                 *, num_speakers: int = 0, first_index: int = 0,
                 threshold: float = 0.0, library=None, progress=None,
                 embed_batch=None, token: str = "", tracks: dict | None = None
                 ) -> dict:
    """回合级声纹分人（一次性 CLI 与常驻模式共用）。返回可直接 JSON 化的 dict。"""
    from meeting_bot.fast_identify import classify, plan_windows

    windows = plan_windows(turns)
    if embed_batch is None:
        from meeting_bot.voiceprints import _build_batch_embedder
        embed_batch = _build_batch_embedder(token or None)
    source = audio
    if tracks:
        # 分轨 + 混音一起给：每个窗口自动挑最响的那一路（分轨里没有回声/串音）
        merged = {"mix": audio}
        for label, arr in dict(tracks).items():
            if arr is not None:
                merged[str(label)] = arr
        source = merged
    vectors = _embed_windows(source, sample_rate, windows, embed_batch, progress)
    kwargs = {"first_index": max(0, int(first_index)),
              "num_speakers": max(0, int(num_speakers or 0))}
    if threshold and float(threshold) > 0:
        kwargs["known_threshold"] = float(threshold)
    found = classify(windows, vectors, turns, library=library, **kwargs)
    return {"ok": True, "fast": True,
            "spans": [[float(s), float(e), str(lbl)] for s, e, lbl in found.spans],
            "names": dict(found.names), "scores": dict(found.scores),
            "counts": dict(found.counts), "embeddings": dict(found.embeddings)}


def _run_fast(args, result: dict) -> dict:
    """一次性快速模式（CLI）：读 wav → 回合级声纹 → 聚类 + 认熟人。"""
    from meeting_bot.voiceprints import VoiceprintLibrary

    audio, sample_rate = _read_wav(args.wav)
    raw_turns = json.loads(Path(args.spans).read_text(encoding="utf-8")) \
        if args.spans else []
    turns = [(float(a), float(b)) for a, b in raw_turns if float(b) > float(a)]
    if not turns:                 # 没给回合（老调用 / 空会议）：整段当一个回合
        duration = len(audio) / max(1, sample_rate)
        turns = [(0.0, duration)] if duration > 0 else []
    library = None
    token = ""
    try:
        from meeting_bot.config import load_settings
        settings = load_settings()
        token = str(getattr(settings, "hf_token", "") or "")
        if getattr(settings, "voiceprint_enabled", True):
            library = VoiceprintLibrary()
    except Exception:
        library = None
    result.update(_fast_result(audio, sample_rate, turns,
                              num_speakers=args.num_speakers,
                              first_index=args.first_index,
                              threshold=args.threshold, library=library,
                              token=token))
    return result


def _embedding_backend(token: str = ""):
    """声纹批量后端（抽成函数方便测试 monkeypatch；正式实现见 voiceprints）。"""
    from meeting_bot.voiceprints import _build_batch_embedder

    return _build_batch_embedder(token or None)


def np_mean(vectors):
    """平均向量（numpy 惰性 import：模块顶部不拖 torch/numpy）。"""
    import numpy as np

    return np.mean(np.stack([np.asarray(v, dtype=np.float32) for v in vectors]), axis=0)


def _clean_turns(raw) -> list[tuple[float, float]]:
    """把请求里的回合区间洗干净：非数/非有限/倒序丢掉，起点裁到 ≥ 0，按时间排序。

    ``plan_windows`` 假设回合按时间升序；脏数据（负数、NaN、乱序）不拦住会让
    后面按时间取音频时算到错位的内容。
    """
    import math

    out: list[tuple[float, float]] = []
    for item in list(raw or []):
        try:
            a, b = float(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not (math.isfinite(a) and math.isfinite(b)) or b <= a:
            continue
        out.append((max(0.0, a), b))
    out.sort(key=lambda turn: (turn[0], turn[1]))
    return out


def _serve() -> int:
    """常驻模式：模型加载一次，按行 JSON 接 ``fast`` 请求（协议见文件头）。"""
    errors = sys.stderr
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            request = json.loads(raw)
        except ValueError:
            print(json.dumps({"ok": False, "error": "bad json"}), flush=True)
            continue
        if not isinstance(request, dict):      # 合法 JSON 但不是对象（[1,2] / "x"）
            print(json.dumps({"ok": False, "error": "request must be an object"}),
                  flush=True)
            continue
        if str(request.get("op") or "") == "quit":
            break
        request_id = request.get("id")
        op = str(request.get("op") or "fast")
        try:
            started = time.monotonic()
            wav = str(request.get("wav") or "")
            audio, sample_rate = _read_wav(wav)
            tracks: dict = {}
            for label, path in dict(request.get("tracks") or {}).items():
                try:
                    if not path or not Path(str(path)).is_file():
                        continue
                    arr, track_rate = _read_wav(str(path))
                except Exception:
                    continue
                if int(track_rate) == int(sample_rate) and arr.size:
                    tracks[str(label)] = arr
            turns = _clean_turns(request.get("turns"))
            if not turns:
                duration = len(audio) / max(1, sample_rate)
                turns = [(0.0, duration)] if duration > 0 else []
            if op == "embed":
                # 一组时间区间 → 一条平均声纹向量（给「复核过但没有向量的场次」补学）
                from meeting_bot.fast_identify import plan_windows

                spans = _clean_turns(request.get("spans"))
                windows = plan_windows(spans)
                embed_batch = _embedding_backend()
                vectors = _embed_windows(audio, sample_rate, windows, embed_batch)
                usable = [v for v in vectors if v is not None]
                if not usable:
                    print(json.dumps({"id": request_id, "ok": True, "vector": []}),
                          flush=True)
                    continue
                mean = np_mean(usable)
                mean = mean / max(1e-8, float((mean * mean).sum()) ** 0.5)
                print(json.dumps({"id": request_id, "ok": True,
                                  "vector": [round(float(x), 6) for x in mean],
                                  "windows": len(usable),
                                  "elapsed": round(time.monotonic() - started, 2)}),
                      flush=True)
                continue
            library = _JsonLibrary(request.get("library"))

            def progress(done: int, total: int, _id=request_id) -> None:
                print(json.dumps({"id": _id, "progress": [int(done), int(total)]}),
                      flush=True)

            print(json.dumps({"id": request_id, "stage": "load"}), flush=True)
            payload = _fast_result(
                audio, sample_rate, turns,
                num_speakers=int(request.get("num_speakers") or 0),
                first_index=int(request.get("first_index") or 0),
                threshold=float(request.get("threshold") or 0.0),
                library=library, progress=progress, tracks=tracks or None)
            payload["id"] = request_id
            payload["elapsed"] = round(time.monotonic() - started, 2)
            print(json.dumps(payload), flush=True)
        except Exception as e:                 # 单个请求失败不弄死常驻进程
            try:
                errors.write(f"{type(e).__name__}: {e}\n{traceback.format_exc()}\n")
                errors.flush()
            except Exception:
                pass
            print(json.dumps({"id": request_id, "ok": False,
                              "error": f"{type(e).__name__}: {e}"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
