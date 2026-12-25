# -*- coding: utf-8 -*-
"""本地声纹库：记住「谁的声音」，会后自动认人；用户改名即刻学习。

为什么是「向量池 + 最大相似度」而不是训练分类器：

- 一场会议只给每人一条声纹向量，样本量根本不足以训练任何模型，但足够做
  「最近邻 + 阈值」匹配；
- 同一个人的音色会随设备 / 房间 / 状态漂移，所以每人保留多条历史向量、
  取与 query 最相似的那条作为该人得分（max-pooling），比取平均更抗设备差异；
- 用户改名是最强的标注信号：改名即入库（正样本）；把「自动匹配错的人」改成
  别人时剔除误归属样本（负样本修正），库才会越用越准。

隐私：声纹属生物特征，只存本机 ``声纹库.json``（已 git 忽略），不随会议记录
导出、不上传任何服务。删掉该文件 = 全部遗忘（下次需要重新命名）。
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import PROJECT_ROOT

VOICEPRINT_FILENAME = "声纹库.json"
FORMAT_VERSION = 1
# 每人保留的历史样本上限：再多只会拖慢匹配、放大「陈年设备差异」，收益递减
MAX_VECTORS = 20
DEFAULT_THRESHOLD = 0.78
# 落盘时保留的小数位：1e-6 对余弦相似度的影响远小于阈值粒度，文件却能小一半
VECTOR_DECIMALS = 6
# 判「同一个样本」的相似度门槛：两条向量几乎完全一致（同一次计算的产物被重复登记）
# 就不再入库。0.999 远高于「同一人不同片段/不同设备」的正常差异（实测同人跨会议
# 0.73~0.82），所以不会把真正有价值的漂移样本当重复丢掉。
DEDUPE_SIMILARITY = 0.999
# 「同一个人自己的两条样本」至少该像到这个程度才算一组：低于它的那条是离群样本
# （跨设备正常漂移实测 0.7~0.85；0.45 以下基本就是两个人了）
OUTLIER_CLUSTER_SIMILARITY = 0.45

# 声纹模型与「每段 / 每人」的取音上限（见 compute_speaker_embeddings）
# 2026-12-25 换成 sherpa-onnx 的 ONNX 声纹模型：不用 torch/pyannote（venv 从 2.2GB → 0.5GB，
# 子进程内存 ~900MB → ~200MB），也不用 HF_TOKEN / 三个模型点 Agree：
# 模型直接放 <项目根>/models/speaker-embedding/（安装脚本能下）。
# 精度实测（用户复核过的 7 场 27 条向量、留一法）：CAM++ 同人/别人最像 0.66/0.45（中位），
# 比原来的 pyannote wespeaker-resnet34（0.62/0.47）略好，3 秒 73ms/段。
EMBED_MODEL = "wespeaker_en_voxceleb_CAM++.onnx"
EMBED_MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/"
                   "speaker-recongition-models/wespeaker_en_voxceleb_CAM++.onnx")
SPEAKER_MODEL_DIR = "models/speaker-embedding"
SEGMENT_SECONDS = 20.0
TOTAL_SECONDS = 60.0

def cosine(a, b) -> float:
    """余弦相似度（纯函数）。零向量 / 维度不一致 / 非法输入 → 0.0。"""
    try:
        va = np.asarray(a, dtype=np.float64).ravel()
        vb = np.asarray(b, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return 0.0
    if va.size == 0 or va.size != vb.size:
        return 0.0
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if not np.isfinite(na) or not np.isfinite(nb) or na <= 0.0 or nb <= 0.0:
        return 0.0
    score = float(np.dot(va, vb) / (na * nb))
    # 浮点误差可能给出 1.0000000000000002：截到 [-1, 1]，别让「相似度 > 1」吓到人
    return max(-1.0, min(1.0, score))

def _clean_vector(vector) -> list[float] | None:
    """规整成「有限浮点列表」；空 / 非数 / 全零（无法算夹角）→ None。"""
    try:
        arr = np.asarray(vector, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    if float(np.linalg.norm(arr)) <= 0.0:
        return None
    return [round(float(x), VECTOR_DECIMALS) for x in arr]

def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")

class VoiceprintLibrary:
    """本地声纹池：``{姓名: {"vectors": [[...]], "updated": iso, "meetings": n}}``。

    所有方法都**不抛异常**：IO / 数据损坏只记到 ``self.last_error`` 后安全返回。
    声纹是「让产品更聪明」的增强项，绝不能因为它把录制、导出、改名这些主流程搞崩。
    内存变更（add / penalize / remove / rename）不自动落盘，由调用方在合适的时机
    :meth:`save`（改名时一次、会后认人时一次，避免高频写盘）。
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else PROJECT_ROOT / VOICEPRINT_FILENAME
        self.last_error: Exception | None = None
        self._lock = threading.RLock()      # GUI 线程（改名）与标注线程（会后入库）都会碰
        self._people: dict[str, dict] = {}
        self._load()

    # ------------------------------------------------------------ 读
    def _load(self) -> None:
        """读库：文件不存在 = 空库（正常）；损坏 = 空库 + last_error（不删原文件）。"""
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        except OSError as e:
            self.last_error = e
            return
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, ValueError) as e:
            self.last_error = e
            return
        people = data.get("people") if isinstance(data, dict) else None
        if not isinstance(people, dict):
            return
        with self._lock:
            for name, entry in people.items():
                cleaned = _clean_entry(name, entry)
                if cleaned is not None:
                    self._people[str(name).strip()] = cleaned

    def people(self) -> list[str]:
        """已认识的姓名（按字典序，便于 UI / 断言稳定）。"""
        with self._lock:
            return sorted(self._people)

    def vectors_of(self, name: str) -> list[np.ndarray]:
        """某人的历史向量快照（float64 数组；不存在 → 空列表）。"""
        with self._lock:
            entry = self._people.get((name or "").strip())
            if not entry:
                return []
            return [np.asarray(v, dtype=np.float64) for v in entry["vectors"]]

    def meetings_of(self, name: str) -> int:
        """某人累计被登记的次数（粗略「见过几场」）。"""
        with self._lock:
            return int((self._people.get((name or "").strip()) or {}).get("meetings") or 0)

    # ------------------------------------------------------------ 写（内存）
    def export_people(self) -> dict[str, list[list[float]]]:
        """导出「姓名 → 历史向量」快照：传给声纹子进程用（不可能让子进程读盘）。"""
        with self._lock:
            return {name: [list(v) for v in entry["vectors"]]
                    for name, entry in self._people.items() if entry.get("vectors")}

    def add(self, name: str, vector) -> bool:
        """登记一条声纹样本（每人最多 20 条，超出丢最旧的）。"""
        key = (name or "").strip()
        if not key:
            return False                    # 没名字 = 没人可记
        clean = _clean_vector(vector)
        if clean is None:
            return False
        with self._lock:
            entry = self._people.setdefault(
                key, {"vectors": [], "updated": "", "meetings": 0})
            vectors = entry["vectors"]
            # 同一条向量被重复登记（快速认人 / 改名 / 重跑导出都可能碰同一个 label）
            # 只会虚增样本数与场次，不会带来任何新信息（余弦 0.999+ 就是同一段音频的
            # 同一份 embedding）——直接忽略，不写盘也不涨 meetings。
            if any(cosine(clean, old) >= DEDUPE_SIMILARITY for old in vectors):
                return False
            vectors.append(clean)
            if len(vectors) > MAX_VECTORS:
                del vectors[: len(vectors) - MAX_VECTORS]
            entry["updated"] = _now_iso()
            entry["meetings"] = int(entry.get("meetings") or 0) + 1
        return True

    def match(self, vector, threshold: float = DEFAULT_THRESHOLD) -> list[tuple[str, float]]:
        """返回 ``[(姓名, 分数), ...]``：每人取「最像的一条」得分，≥ threshold 才保留，按分数降序。"""
        query = _clean_vector(vector)
        if query is None:
            return []
        try:
            limit = float(threshold)
        except (TypeError, ValueError):
            limit = DEFAULT_THRESHOLD
        with self._lock:
            snapshot = [(name, list(entry["vectors"]))
                        for name, entry in self._people.items()]
        hits: list[tuple[str, float]] = []
        for name, vectors in snapshot:
            score = max((cosine(query, v) for v in vectors), default=-1.0)
            if score >= limit:
                hits.append((name, score))
        # 分数降序；同分按姓名排，保证结果稳定（测试 / UI 都不会随机换顺序）
        hits.sort(key=lambda item: (-item[1], item[0]))
        return hits

    def penalize(self, name: str, vector, tol: float = 0.15) -> bool:
        """剔除一条「误归属」样本：删掉该人名下与 vector **最相似的那一条**。

        用于「自动匹配认错人、用户改成别人」的纠正：留着那条样本，下次还会认错。

        ``tol`` 是「毫不相干」的下限：最相似度连 tol 都不到，说明这条向量与该人
        档案里的任何样本都没有关系（多半是不同人 / 坏数据），此时不动库 —— 盲目
        删除只会把真样本删掉、让库越学越薄。
        """
        key = (name or "").strip()
        query = _clean_vector(vector)
        if not key or query is None:
            return False
        try:
            floor = float(tol)
        except (TypeError, ValueError):
            floor = 0.15
        with self._lock:
            entry = self._people.get(key)
            if not entry or not entry["vectors"]:
                return False
            scores = [cosine(query, v) for v in entry["vectors"]]
            best = max(range(len(scores)), key=lambda i: scores[i])
            if scores[best] < floor:
                return False
            del entry["vectors"][best]
            entry["updated"] = _now_iso()
            if not entry["vectors"]:
                self._people.pop(key, None)   # 删空 = 这个人从库里消失（不留空壳）
        return True

    def remove(self, name: str) -> bool:
        """彻底忘掉一个人（返回是否真的删掉了）。"""
        key = (name or "").strip()
        with self._lock:
            return self._people.pop(key, None) is not None

    def rename(self, old: str, new: str) -> bool:
        """把 old 的档案改名成 new；new 已存在则合并向量（取最近 20 条）。"""
        src = (old or "").strip()
        dst = (new or "").strip()
        if not src or not dst or src == dst:
            return False
        with self._lock:
            entry = self._people.pop(src, None)
            if entry is None:
                return False
            existing = self._people.get(dst)
            if existing is None:
                self._people[dst] = entry
            else:
                merged = (existing["vectors"] + entry["vectors"])[-MAX_VECTORS:]
                existing["vectors"] = merged
                existing["updated"] = _now_iso()
                # 合并只为了不丢样本，累计场次取「较多的一边」而不是相加
                existing["meetings"] = max(int(existing.get("meetings") or 0),
                                           int(entry.get("meetings") or 0))
        return True

    def dedupe(self, tol: float = DEDUPE_SIMILARITY) -> dict[str, int]:
        """清掉库里近似重复的样本（历史遗留），返回 ``{姓名: 删掉几条}``。

        同一场会议的同一段音频可能被登记多次（早期版本没有去重），导致「有多少场
        样本」虚高、匹配变慢。这里按时间顺序保留最早的一条，仅删改内存，调用方
        决定要不要 ``save()``——脚本里是先备份再落盘。
        """
        removed: dict[str, int] = {}
        with self._lock:
            for name, entry in self._people.items():
                kept: list[list[float]] = []
                for vec in entry["vectors"]:
                    if any(cosine(vec, old) >= tol for old in kept):
                        removed[name] = removed.get(name, 0) + 1
                        continue
                    kept.append(vec)
                if not removed.get(name):
                    continue
                entry["vectors"] = kept
                # 重复登记同时把「见过几场」吹大了：收敛到样本数（只降不升，不猜原值）
                entry["meetings"] = min(int(entry.get("meetings") or 0), len(kept))
        return removed
    def prune_outliers(self, cluster_threshold: float = OUTLIER_CLUSTER_SIMILARITY
                       ) -> dict[str, list[list[float]]]:
        """同一个人的样本互相不像（跨设备漂移过大 / 某场标错了）时，只留最相一致的一组。

        为什么：实测库里会出现「同一人名下 0.00 / -0.05 相似度」的向量（两个名字标到同
        一个人，或那场聚错了）—— 留着只会在比对时把别人吸过来、或者本人反而认不出。
        做法：按相似度 ≥ ``cluster_threshold`` 单链接分组，保留成员最多的那组（并列取
        组内平均相似度更高的）；**只有 1 条样本的人不动**（没得比）。

        返回 ``{姓名: [被删掉的向量, ...]}``（不自动落盘：由调用方备份后 save）。
        """
        removed: dict[str, list[list[float]]] = {}
        with self._lock:
            for name, entry in list(self._people.items()):
                vectors = list(entry.get("vectors") or [])
                count = len(vectors)
                if count < 2:
                    continue
                parent = list(range(count))

                def find(index: int) -> int:
                    while parent[index] != index:
                        parent[index] = parent[parent[index]]
                        index = parent[index]
                    return index

                for i in range(count):
                    for j in range(i + 1, count):
                        if cosine(vectors[i], vectors[j]) >= cluster_threshold:
                            parent[find(i)] = find(j)
                groups: dict[int, list[int]] = {}
                for i in range(count):
                    groups.setdefault(find(i), []).append(i)
                if len(groups) == 1:
                    continue

                def quality(idxs: list[int]) -> tuple:
                    sims = [cosine(vectors[a], vectors[b])
                            for k, a in enumerate(idxs) for b in idxs[k + 1:]]
                    return (len(idxs), round(sum(sims) / len(sims), 4) if sims else 0.0)

                keep = set(max(groups.values(), key=quality))
                dropped = [vectors[i] for i in range(count) if i not in keep]
                entry["vectors"] = [vectors[i] for i in range(count) if i in keep]
                entry["updated"] = _now_iso()
                removed[name] = dropped
        return removed

    def save(self) -> bool:
        """写 JSON（UTF-8、缩进 1、先写临时文件再原子替换）；失败记 last_error 返回 False。"""
        with self._lock:
            data = {"version": FORMAT_VERSION,
                    "people": {name: {"vectors": [list(v) for v in entry["vectors"]],
                                      "updated": entry["updated"],
                                      "meetings": entry["meetings"]}
                               for name, entry in self._people.items()}}
        tmp = self.path.parent / (self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                           encoding="utf-8")
            os.replace(tmp, self.path)      # 原子替换：崩在写一半也不会留下坏库
        except (OSError, TypeError, ValueError) as e:
            self.last_error = e
            try:
                tmp.unlink()                # 清掉半截临时文件（清理失败也不影响结论）
            except OSError:
                pass
            return False
        self.last_error = None
        return True

def _clean_entry(name, entry) -> dict | None:
    """校验 / 归一化一条档案；无效（无名 / 无向量）→ None（丢弃，避免 match 白算）。"""
    if not isinstance(name, str) or not name.strip() or not isinstance(entry, dict):
        return None
    raw = entry.get("vectors")
    vectors: list[list[float]] = []
    if isinstance(raw, list):
        for item in raw[-MAX_VECTORS:]:
            vector = _clean_vector(item)
            if vector is not None:
                vectors.append(vector)
    if not vectors:
        return None
    try:
        meetings = max(0, int(entry.get("meetings")))
    except (TypeError, ValueError):
        meetings = 0
    return {"vectors": vectors, "updated": str(entry.get("updated") or ""),
            "meetings": meetings}

# ---------------------------------------------------------------------------
# 会后声纹向量（pyannote wespeaker）
# ---------------------------------------------------------------------------

def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0.0:
        return np.zeros_like(vector, dtype=np.float32)
    return (vector / norm).astype(np.float32, copy=False)

def _plan_segments(spans) -> dict[str, list[tuple[float, float]]]:
    """按 label 归并语音段，并截断到「每段 ≤20s、每人累计 ≤60s」。

    截断是必须的：wespeaker 每段推理几十到几百毫秒，两小时的会若不封顶会白等
    几分钟；而 60 秒语音对声纹已经足够（再多不涨准确率，只涨耗时）。
    """
    plan: dict[str, list[tuple[float, float]]] = {}
    used: dict[str, float] = {}
    for span in spans or ():
        try:
            start, end, label = float(span[0]), float(span[1]), str(span[2] or "").strip()
        except (IndexError, TypeError, ValueError):
            continue
        if not label:
            continue
        start = max(0.0, start)
        if end <= start:
            continue
        room = TOTAL_SECONDS - used.get(label, 0.0)
        if room <= 0.0:
            continue
        end = min(end, start + min(SEGMENT_SECONDS, room))
        if end <= start:
            continue
        plan.setdefault(label, []).append((start, end))
        used[label] = used.get(label, 0.0) + (end - start)
    return plan

# 模型只加载一次：一次会议几百段都走同一个实例
_EXTRACTOR = None


def speaker_model_path() -> Path:
    """声纹模型文件路径（<项目根>/models/speaker-embedding/<EMBED_MODEL>）。"""
    return Path(PROJECT_ROOT) / SPEAKER_MODEL_DIR / EMBED_MODEL


def speaker_model_ready() -> bool:
    """声纹模型是否就位（没就位 = 分人/声纹认人用不了，其余功能照常）。"""
    try:
        return speaker_model_path().is_file()
    except OSError:
        return False


def _load_extractor():
    """惰性构造 sherpa-onnx 声纹提取器（onnxruntime，不 import torch/pyannote）。

    sherpa-onnx 的 SpeakerEmbeddingExtractor 吃 16kHz 单声道 float32；
    ``create_stream() → accept_waveform() → input_finished() → compute()``。
    """
    global _EXTRACTOR
    if _EXTRACTOR is not None:
        return _EXTRACTOR
    path = speaker_model_path()
    if not path.is_file():
        raise RuntimeError(
            f"声纹模型不在：{path}（运行 scripts/fetch_models.py 下载，"
            f"或把 {EMBED_MODEL} 放到该目录）")
    import sherpa_onnx

    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(path), num_threads=4, debug=False)
    _EXTRACTOR = sherpa_onnx.SpeakerEmbeddingExtractor(config)
    return _EXTRACTOR




def _build_embedder(token: str | None = None):
    """惰性构造声纹模型 → ``fn(chunk, sr) -> np.ndarray``。

    ``token`` 只为兼容老调用方保留（ONNX 模型不需要 HF token）。
    """
    extractor = _load_extractor()

    def _embed(chunk, sample_rate: int) -> np.ndarray:
        samples = np.asarray(chunk, dtype=np.float32).ravel()
        stream = extractor.create_stream()
        stream.accept_waveform(int(sample_rate), samples)
        stream.input_finished()
        return np.asarray(extractor.compute(stream), dtype=np.float32).ravel()

    return _embed


def _build_batch_embedder(token: str | None = None, batch_size: int = 16):
    """兼容老签名：返回 ``fn(chunks, sr) -> list[np.ndarray]``（内部逐条跑 ONNX）。

    sherpa-onnx 的 extractor 是单条推理（3 秒 73ms，比原来 torch 批量 141ms 还快），
    所以不需要凑等长批次，也不用担心「补零把向量带偏」。
    """
    embed = _build_embedder(token)

    def _embed_batch(chunks, sample_rate: int) -> list[np.ndarray]:
        return [embed(chunk, sample_rate) for chunk in chunks]

    return _embed_batch


def compute_speaker_embeddings(audio, sample_rate: int, spans,
                               embed_fn=None, token: str | None = None
                               ) -> dict[str, np.ndarray]:
    """按 label 聚合语音段 → 每个 label 一条声纹向量（各段平均后 L2 归一化）。

    ``embed_fn(chunk, sr) -> 向量`` 可注入（测试用它替掉真模型，全程不 import
    torch）；``token`` 是 HF token（缺省读环境变量）。返回 ``{label: np.ndarray}``；
    模型不可用（无 token / 无缓存 / 网络失败）→ ``{}``，调用方（会后标注流程）
    据此跳过「认人」，产物不受影响。
    """
    try:
        sample_rate = int(sample_rate)
    except (TypeError, ValueError):
        return {}
    if sample_rate <= 0 or audio is None:
        return {}
    try:
        wave = np.asarray(audio, dtype=np.float32).ravel()
    except (TypeError, ValueError):
        return {}
    if wave.size == 0:
        return {}
    plan = _plan_segments(spans)
    if not plan:
        return {}
    if embed_fn is None:
        try:
            embed_fn = _build_embedder(token)
        except Exception:      # 没 token / 没缓存 / 没装 torch：声纹这条线整体放弃
            return {}
    result: dict[str, np.ndarray] = {}
    for label, ranges in plan.items():
        vectors: list[np.ndarray] = []
        for start, end in ranges:
            first = int(round(start * sample_rate))
            last = min(wave.size, int(round(end * sample_rate)))
            if last <= first:
                continue
            try:
                vector = np.asarray(embed_fn(wave[first:last], sample_rate),
                                    dtype=np.float32).ravel()
            except Exception:  # 单段失败（太短 / 太吵 / 模型内部异常）：跳过，别拖垮整场
                continue
            if vector.size == 0 or not np.all(np.isfinite(vector)):
                continue
            vectors.append(vector)
        if not vectors:
            continue
        mean = np.mean(np.stack(vectors, axis=0), axis=0)
        normalized = _l2_normalize(mean)
        if float(np.linalg.norm(normalized)) > 0.0:
            result[label] = normalized
    return result

