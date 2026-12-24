# -*- coding: utf-8 -*-
"""声纹对账：把「复核发言人里确认过的姓名」真正落到声纹库。

为什么需要它（2026-12-24 对账时查出来的三类窟窿）：

1. **有的场次日志里没有声纹向量** —— 老版本快速认人只拿向量去认人、没把它写进会议
   日志（现在的新流程会写）。用户在复核面板里填了名字，但 `_learn_rename` 拿不到向量
   → **声音学不进库**，还是认不出来（静默跳过，界面也不报）。对账时测了 8 个人、
   十几场都是这样。
2. **向量记在别人名下** —— 早期自动套用了错的建议名，之后改名字时剔除没命中
   （`penalize` 有相似度下限，向量被截断/改了精度就对不上）→ 库里留着错样本，
   下次照样认错人。
3. **同一个人两个名字**（如 Delores / Dolores Carrillo Arroyo）各存了几条 → 池子
   被拆薄、建议名时好时坏。

对账原则：**以「会议日志里的复核结果」为准**（那是人耳确认过的）：
- 有向量 → 归到复核后的名字名下；同一个向量若还记在别人名下，删掉那一条；
- 没向量 → 用同一套声纹模型现场算一条（回合级，每场十几秒）再入库；
- 「一个人两个名字」不擅自合并，只报出来让人决定（合并方向只有人知道）。

CLI 只是薄封装：``python scripts/sync_voiceprints.py [--compute] [--apply]``。
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from .voiceprints import DEDUPE_SIMILARITY, cosine

# 「同一个向量」的判定：库里按 6 位小数存，1e-4 足够容下浮点误差
SAME_VECTOR_ATOL = 1e-4
# 「可能是同一个人两个名字」：两两向量相似度
DUPLICATE_PERSON_SIMILARITY = 0.92
# 补算向量时至少要有多少句（太少算不准）
MIN_SEGMENTS_FOR_COMPUTE = 2


@dataclasses.dataclass
class Item:
    """一场会议里一位「已命名发言人」的对账记录。"""
    when: str
    title: str
    label: str
    name: str
    segments: int
    vector: list[float] | None            # 会议日志里的向量（或现场补算的）
    source: str                          # "journal" / "computed" / "none"
    misplaced: list[str] = dataclasses.field(default_factory=list)  # 同一向量还记在谁名下
    in_place: bool = False               # 已经在该记的名字名下
    note: str = ""
    journal: str = ""                    # 来源会议日志（补算的向量要写回去）

    @property
    def needs_fix(self) -> bool:
        if self.vector is None:
            return False
        return not self.in_place or bool(self.misplaced)


def _has_same_vector(library, name: str, vector) -> bool:
    query = np.asarray(vector, dtype=np.float64).ravel()
    for old in library.vectors_of(name):
        old = np.asarray(old, dtype=np.float64).ravel()
        if old.size == query.size and np.allclose(old, query, atol=SAME_VECTOR_ATOL):
            return True
    return False


def collect(library, journals, compute=None, progress=None) -> list[Item]:
    """扫一遍会议日志，对照声纹库产出对账清单（**只读**，不改任何东西）。

    ``journals``：会议日志路径列表（``rec_*.jsonl``，按时间倒序给更直观）。
    ``compute``：``fn(wav, spans) -> list[float] | None``，为「日志里没有向量」的
    发言人现场补算一条（不给就跳过补算，只在清单里标 ``source="none"``）。
    ``progress``：``fn(done, total)`` 进度回调。
    """
    from .transcript import load_journal

    items: list[Item] = []
    paths = list(journals)
    for index, journal in enumerate(paths):
        if progress is not None:
            progress(index, len(paths))
        try:
            title, started, store = load_journal(journal)
        except Exception:
            continue
        segs = store.segments()
        if not segs:
            continue
        vectors = dict(getattr(store, "voice_vectors", None) or {})
        when = started.strftime("%m-%d") if started else ""
        wav = Path(journal).with_suffix(".wav")
        for speaker in store.speakers():
            name = (speaker.name or "").strip()
            if not name:
                continue
            label = str(speaker.label or "")
            mine = [s for s in segs if s.speaker == label]
            vector = vectors.get(label)
            source = "journal"
            note = ""
            if vector is None:
                source = "none"
                if compute is not None and mine and len(mine) >= MIN_SEGMENTS_FOR_COMPUTE \
                        and wav.is_file():
                    try:
                        vector = compute(wav, [(s.start, s.end) for s in mine])
                    except Exception as e:
                        note = f"补算失败：{e}"
                        vector = None
                    if vector:
                        source = "computed"
                    else:
                        vector = None
                elif not wav.is_file():
                    note = "没有录音文件，补算不了"
                elif len(mine) < MIN_SEGMENTS_FOR_COMPUTE:
                    note = f"只有 {len(mine)} 句，样本太少不补算"
            item = Item(when=when, title=str(title or ""), label=label, name=name,
                        segments=len(mine),
                        vector=[float(x) for x in vector] if vector else None,
                        source=source, note=note, journal=str(journal))
            if item.vector is not None:
                item.in_place = _has_same_vector(library, name, item.vector)
                item.misplaced = [other for other in library.people()
                                  if other != name
                                  and _has_same_vector(library, other, item.vector)]
            items.append(item)
    if progress is not None:
        progress(len(paths), len(paths))
    return items


def apply(library, items: list[Item]) -> dict:
    """按清单把声纹库改对（**先自己备份**由调用方做；返回统计）。"""
    stats = {"moved": 0, "added": 0, "already": 0, "skipped": 0, "failed": 0}
    for item in items:
        if item.vector is None:
            stats["skipped"] += 1
            continue
        for other in item.misplaced:
            # tol 设到 DEDUPE_SIMILARITY：只删「几乎一模一样的那一条」，绝不误伤别人
            if library.penalize(other, item.vector, tol=DEDUPE_SIMILARITY):
                stats["moved"] += 1
                item.misplaced = [o for o in item.misplaced if o != other]
        if item.in_place:
            stats["already"] += 1
            continue
        if library.add(item.name, item.vector):
            stats["added"] += 1
            item.in_place = True
        else:
            stats["failed"] += 1
    return stats


def write_back_journals(items: list[Item]) -> int:
    """把「现场补算」的向量写回会议日志（下次打开这场复核面板就有「疑似谁」建议）。"""
    from .transcript import load_journal

    written = 0
    for item in items:
        if item.source != "computed" or not item.vector or not item.journal:
            continue
        try:
            _title, _started, store = load_journal(Path(item.journal), attach_journal=True)
        except Exception:
            continue
        try:
            if store.record_voice_vector(item.label, item.vector):
                written += 1
        except Exception:
            continue
    return written


def duplicate_people(library, threshold: float = DUPLICATE_PERSON_SIMILARITY) -> list[dict]:
    """报「可能是同一个人、却存了两个名字」的条目（不擅自合并，交给人决定）。"""
    names = library.people()
    out: list[dict] = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            best = 0.0
            for va in library.vectors_of(a):
                for vb in library.vectors_of(b):
                    best = max(best, cosine(va, vb))
            if best >= threshold:
                out.append({"a": a, "b": b, "score": round(best, 4),
                            "a_count": len(library.vectors_of(a)),
                            "b_count": len(library.vectors_of(b))})
    out.sort(key=lambda d: -d["score"])
    return out


def audit(library, items: list[Item], threshold: float = 0.75) -> dict:
    """复核后的自检：每场每位发言人的向量拿去查库，第一名是不是他本人。"""
    total = correct = wrong = unknown = 0
    problems: list[dict] = []
    for item in items:
        if item.vector is None:
            continue
        total += 1
        hits = library.match(item.vector, threshold=threshold)
        if not hits:
            unknown += 1
            problems.append({"name": item.name, "when": item.when, "got": "", "score": 0.0})
            continue
        top_name, score = hits[0]
        if top_name == item.name:
            correct += 1
        else:
            wrong += 1
            problems.append({"name": item.name, "when": item.when,
                             "got": top_name, "score": round(float(score), 4)})
    return {"total": total, "correct": correct, "wrong": wrong, "unknown": unknown,
            "problems": problems}
