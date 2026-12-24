# -*- coding: utf-8 -*-
"""快速分人子进程：分桶只剪不补、批量向量、认人、常驻协议（不加载 torch）。"""
import io
import json
import sys

import numpy as np
import pytest

from meeting_bot import diarize_worker as dw


def _audio(seconds: float = 12.0, rate: int = 16000) -> np.ndarray:
    """造一段能分辨「起点」的音频：样本值 = 时间（秒），切片一眼看得出取到哪了。"""
    n = int(seconds * rate)
    t = np.arange(n, dtype=np.float32) / rate
    return (t / max(1.0, seconds)).astype(np.float32)


def test_embed_windows_trims_never_pads_and_buckets_by_length():
    """同一批必须等长：只剪短、绝不补零（补零会把声纹带偏，实测余弦 0.22）。"""
    rate = 16000
    audio = _audio(20.0, rate)
    windows = [
        (0, 0.0, 6.0),      # → 桶 3.0（剪短）
        (1, 5.0, 8.0),      # 正好 3.0
        (2, 9.0, 11.0),     # → 桶 2.0
        (3, 11.0, 12.2),    # 1.2 → 比最短桶（1.5）还短：丢弃
        (4, 12.0, 13.0),    # 1.0 → 丢弃
        (5, 13.5, 16.0),    # 2.5 → 桶 2.5
    ]
    batches = []
    progress = []

    def fake_embed(chunks, sample_rate):
        batches.append([len(c) for c in chunks])
        return [np.full(4, float(len(c)), dtype=np.float32) for c in chunks]

    vectors = dw._embed_windows(audio, rate, windows, fake_embed,
                                progress=lambda done, total: progress.append((done, total)))

    # 每个窗口的向量维度与等长分组
    assert len(vectors) == len(windows)
    assert all(v is None for v in vectors[3:5]), "太短的窗口应当丢弃（回溯由 classify 处理）"
    for lens in batches:
        assert len(set(lens)) == 1, f"同一批出现不等长片段（会被 torch 拒绝）：{lens}"
    assert sorted(sum(batches, [])) == sorted([int(3.0 * rate), int(3.0 * rate),
                                               int(2.0 * rate), int(2.5 * rate)])
    # 全部样本都被算过（没有为了批量而补零：每段长度都等于桶长，且都来自真实音频）
    assert progress and progress[-1] == (4, 4)


def test_embed_windows_skips_near_end_short_tail():
    """窗口落在文件尾、凑不满一个桶 → 跳过（不能拿越界/补零数据算声纹）。"""
    rate = 16000
    audio = _audio(4.0, rate)
    windows = [(0, 3.0, 4.0)]            # 只有 1 秒，比最短桶短
    vectors = dw._embed_windows(audio, rate, windows,
                                lambda chunks, sr: [np.ones(4, dtype=np.float32)])
    assert vectors == [None]


def test_embed_windows_falls_back_to_single_chunks_when_batch_fails():
    """整桶批量失败（显存/内存/尺寸异常）→ 退回逐条，别让整场白算。"""
    rate = 16000
    audio = _audio(10.0, rate)
    windows = [(0, 0.0, 3.0), (1, 3.0, 6.0)]
    calls = []

    def flaky(chunks, sr):
        calls.append(len(chunks))
        if len(chunks) > 1:
            raise RuntimeError("batch boom")
        return [np.ones(4, dtype=np.float32)]

    vectors = dw._embed_windows(audio, rate, windows, flaky)
    assert all(v is not None for v in vectors)
    assert calls[0] == 2 and calls[1:] == [1, 1]


def test_fast_result_clusters_and_caps_speakers_with_num_speakers():
    """回合 → 声纹 → 聚类：num_speakers 给定时簇数不再超过它。"""
    rate = 16000
    audio = _audio(30.0, rate)
    turns = [(0.0, 3.0), (4.0, 7.0), (8.0, 11.0), (12.0, 15.0)]
    # 两个明显不同的向量交替出现，但阈值会把它拆成 4 簇（每个都不同方向）
    dirs = [np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.9, 0.1, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0, 0.0]), np.array([0.0, 0.9, 0.1, 0.0])]

    def fake_embed(chunks, sr):
        # 每个桶按 chunk 的起始时间挑方向（用均值当指纹）
        out = []
        for chunk in chunks:
            out.append(dirs[int(np.mean(chunk) * 4) % 4])
        return out

    result = dw._fast_result(audio, rate, turns, embed_batch=fake_embed)
    assert result["ok"] and result["spans"]
    assert result["counts"], "至少要分出说话人"
    # 硬给 2 个人：簇数不得超过 2
    capped = dw._fast_result(audio, rate, turns, num_speakers=2, embed_batch=fake_embed)
    assert len(capped["counts"]) <= 2


def test_json_library_matches_like_voiceprint_library():
    """子进程里的声纹库替身：每人取最像的一条、≥ 阈值才留、按分数降序。"""
    lib = dw._JsonLibrary({"张总": [[1.0, 0.0, 0.0]], "李四": [[0.0, 1.0, 0.0]]})
    hits = lib.match([1.0, 0.0, 0.0], threshold=0.75)
    assert hits and hits[0][0] == "张总" and hits[0][1] == pytest.approx(1.0)
    assert [n for n, _ in hits] == ["张总"]
    assert lib.match([0.0, 0.0, 1.0], threshold=0.75) == []       # 谁都不像
    assert dw._JsonLibrary(None).match([1.0, 0.0], threshold=0.5) == []
    assert dw._JsonLibrary({"坏": [[0.0, 0.0], ["x"]]}).match([1.0, 0.0]) == []


def test_serve_protocol_handles_progress_errors_and_quit(monkeypatch):
    """常驻协议：进度行 → 结果行；单个请求失败不弄死进程；quit 退出。"""
    calls = {"libraries": [], "num_speakers": []}
    audio_path_note = [""]

    def fake_fast_result(audio, sample_rate, turns, *, num_speakers=0, first_index=0,
                         threshold=0.0, library=None, progress=None, embed_batch=None,
                         tracks=None):
        calls["turns"] = turns
        calls["num_speakers"].append(num_speakers)
        calls["libraries"].append(library)
        if progress is not None:
            progress(1, 2)
            progress(2, 2)
        if str(audio_path_note[0]).endswith("boom.wav"):
            raise RuntimeError("boom")
        return {"ok": True, "spans": [[0.0, 2.0, "SPEAKER_00"]], "names": {"SPEAKER_00": "张总"},
                "scores": {}, "counts": {"SPEAKER_00": 1}, "embeddings": {}}

    def fake_read(path):
        audio_path_note[0] = str(path)
        return _audio(4.0), 16000

    monkeypatch.setattr(dw, "_read_wav", fake_read)
    monkeypatch.setattr(dw, "_fast_result", fake_fast_result)

    requests = [
        {"id": 1, "op": "fast", "wav": "a.wav", "turns": [[0.0, 2.0]],
         "library": {"张总": [[1.0, 0.0]]}},
        {"id": 2, "op": "fast", "wav": "boom.wav", "turns": [[0.0, 2.0]]},  # 触发异常
        {"id": 3, "op": "fast", "wav": "a.wav", "turns": [[0.0, 2.0]]},     # 进程要还活着
        {"op": "quit"},
    ]
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(json.dumps(r) for r in requests)))
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)

    assert dw._serve() == 0
    lines = [json.loads(x) for x in out.getvalue().splitlines() if x.strip()]
    results = {x["id"]: x for x in lines if "id" in x and ("ok" in x or "stage" in x)}
    progress = [x for x in lines if "progress" in x]

    assert progress and progress[-1]["progress"] == [2, 2]
    assert results[1]["ok"] is True and results[1]["names"]["SPEAKER_00"] == "张总"
    assert results[2]["ok"] is False and "boom" in results[2]["error"]
    assert results[3]["ok"] is True, "单个请求报错不能把常驻进程弄死"
    assert calls["num_speakers"] == [0, 0, 0]
    first_library = calls["libraries"][0]          # 第一次请求带了声纹库
    assert first_library is not None and first_library.match([1.0, 0.0], 0.5)
    assert calls["libraries"][2].match([1.0, 0.0], 0.5) == []   # 没带库 = 空库


def test_embed_windows_never_reads_outside_the_window():
    """越界 / 负起点 / 文件尾：只能跳过或按窗口内裁剪，绝不能把起点往左挪。

    音频样本值编码「时间」，算出向量里带的长度/位置能直接看出取到了哪一段。
    """
    rate = 1000                       # 1kHz 便于心算：1 秒 = 1000 个样本
    audio = np.arange(4 * rate, dtype=np.float32) / (4 * rate)   # 4 秒，值域 0~1
    seen = []

    def fake_embed(chunks, sr):
        for c in chunks:
            seen.append((int(np.min(c) * 4 * rate), int(np.max(c) * 4 * rate) + 1))
        return [np.ones(4, dtype=np.float32) for _ in chunks]

    windows = [
        (0, 10.0, 12.0),      # 完全超出音频（4 秒）→ 必须跳过
        (1, 3.0, 5.0),        # 尾部只有 1 秒 < 最短桶 1.5 → 跳过（不能往前挪凑满）
        (2, -1.0, 2.0),       # 负起点 → 裁成 0~2（桶 2.0），不能吃到 2 秒之后
        (3, 1.0, 3.5),        # 2.5 秒 → 桶 2.5，取 1.0~3.5
    ]
    vectors = dw._embed_windows(audio, rate, windows, fake_embed)

    assert vectors[0] is None and vectors[1] is None
    assert vectors[2] is not None and vectors[3] is not None
    spans = sorted(seen)
    assert spans == [(0, 2000), (1000, 3500)], f"取到了窗口之外的音频：{spans}"


def test_clean_turns_drops_garbage_and_sorts():
    assert dw._clean_turns([[5.0, 8.0], [1.0, 2.0], [3.0, 3.0], [-1.0, 1.0],
                            ["x", 2], [float("nan"), 2.0], None]) == [
        (0.0, 1.0), (1.0, 2.0), (5.0, 8.0)]


def test_serve_survives_non_object_json(monkeypatch):
    """协议通道收到合法 JSON 但不是对象（比如 [1,2]）：报错但进程不能死。"""
    requests = ["[1, 2]", '"hello"', "not json", '{"op": "quit"}']
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(requests) + "\n"))
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    assert dw._serve() == 0
    lines = [json.loads(x) for x in out.getvalue().splitlines() if x.strip()]
    errs = [x for x in lines if x.get("ok") is False]
    assert len(errs) == 3 and any("object" in e.get("error", "") for e in errs)


def test_embed_windows_prefers_the_loud_track_per_window():
    """分轨：每个窗口挑最响的那一路（混音里有回声/串音，分轨里是分开的）。"""
    rate = 1000
    n = 12 * rate
    mix = np.full(n, 0.3, dtype=np.float32)
    # loopback 前 6 秒响、mic 后 6 秒响（两个人分别在两个时间段说）
    loop = np.concatenate([np.full(6 * rate, 0.9, dtype=np.float32),
                           np.full(6 * rate, 0.02, dtype=np.float32)])
    mic = np.concatenate([np.full(6 * rate, 0.02, dtype=np.float32),
                          np.full(6 * rate, 0.85, dtype=np.float32)])
    seen = []

    def fake_embed(chunks, sr):
        seen.extend(float(np.mean(c)) for c in chunks)
        return [np.ones(4, dtype=np.float32) for _ in chunks]

    windows = [(0, 1.0, 4.0), (1, 7.0, 10.0)]
    dw._embed_windows({"mix": mix, "loopback": loop, "mic": mic}, rate, windows,
                      fake_embed)
    assert len(seen) == 2
    assert seen[0] == pytest.approx(0.9, abs=0.01), "前一段应取 loopback（远端说话人）"
    assert seen[1] == pytest.approx(0.85, abs=0.01), "后一段应取 mic（现场说话人）"


def test_serve_embed_op_returns_normalized_mean_vector(monkeypatch):
    """op=embed：一组时间区间 → 平均声纹向量（给「复核过但日志没向量」的场次补学）。"""
    import io as _io

    monkeypatch.setattr(dw, "_read_wav", lambda path: (_audio(12.0), 16000))
    monkeypatch.setattr(dw, "_embedding_backend",
                        lambda *a, **k: (lambda chunks, sr: [np.array([2.0, 0.0])
                                                             for _ in chunks]))
    requests = [
        {"id": 1, "op": "embed", "wav": "a.wav", "spans": [[0.0, 3.0], [4.0, 7.0]]},
        {"id": 2, "op": "embed", "wav": "a.wav", "spans": [[0.0, 0.4]]},   # 太短 → 空
        {"op": "quit"},
    ]
    monkeypatch.setattr(sys, "stdin", _io.StringIO("\n".join(json.dumps(r) for r in requests)))
    out = _io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    assert dw._serve() == 0
    lines = [json.loads(x) for x in out.getvalue().splitlines() if x.strip()]
    first = next(x for x in lines if x.get("id") == 1 and "ok" in x)
    assert first["ok"] and first["vector"] == [1.0, 0.0]        # 归一化后的平均向量
    assert first["windows"] == 2
    second = next(x for x in lines if x.get("id") == 2 and "ok" in x)
    assert second["ok"] and second["vector"] == []
