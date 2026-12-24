# -*- coding: utf-8 -*-
"""声纹对账：复核结果 → 声纹库（补向量 / 纠正错名 / 报重复人名 / 自检）。"""
from __future__ import annotations

import json

import numpy as np
import pytest

from meeting_bot.voiceprint_sync import (apply, audit, collect, duplicate_people,
                                         write_back_journals)
from meeting_bot.voiceprints import VoiceprintLibrary

VEC_A = [1.0, 0.0, 0.0, 0.0]
VEC_B = [0.0, 1.0, 0.0, 0.0]


def _journal(tmp_path, name, title, when, rows, vectors=None) -> "object":
    """造一场会议日志：rows=[(label, name, 句数)]；vectors={label: 向量}。"""
    directory = tmp_path / "会议记录" / ".recording"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"rec_{name}.jsonl"
    lines = [json.dumps({"t": "header", "title": title, "started_at": when})]
    seq = 0
    for label, sp_name, count in rows:
        for i in range(count):
            seq += 1
            lines.append(json.dumps({"t": "add", "seq": seq, "start": seq * 2.0,
                                     "end": seq * 2.0 + 1.5, "text": f"line {seq}",
                                     "lang": "en", "speaker": label}))
        if sp_name:
            lines.append(json.dumps({"t": "speaker", "label": label, "name": sp_name}))
    for label, vec in (vectors or {}).items():
        lines.append(json.dumps({"t": "voice", "label": label, "vector": vec}))
    lines.append(json.dumps({"t": "footer"}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if True:
        path.with_suffix(".wav").write_bytes(b"RIFF" + b"\x00" * 40)
    return path


def _library(tmp_path, people: dict) -> VoiceprintLibrary:
    lib = VoiceprintLibrary(tmp_path / "声纹库.json")
    for name, vecs in people.items():
        for vec in vecs:
            lib.add(name, vec)
    lib.save()
    return lib


def test_collect_and_apply_moves_misplaced_and_adds_missing(tmp_path):
    """复核过的名字要落到自己名下：记在别人名下的移过来，没进库的补进去。"""
    lib = _library(tmp_path, {"错名": [VEC_A]})          # 这条其实是「张总」的声音
    journal = _journal(tmp_path, "m1", "周会", "2026-12-20T10:00:00",
                       rows=[("SPEAKER_00", "张总", 3), ("SPEAKER_01", "李四", 3)],
                       vectors={"SPEAKER_00": VEC_A, "SPEAKER_01": VEC_B})

    items = collect(lib, [journal])
    assert len(items) == 2
    zhang = next(i for i in items if i.name == "张总")
    li = next(i for i in items if i.name == "李四")
    assert zhang.misplaced == ["错名"] and not zhang.in_place
    assert li.misplaced == [] and not li.in_place and li.source == "journal"

    stats = apply(lib, items)
    assert stats["moved"] == 1 and stats["added"] == 2
    assert lib.match(VEC_A, threshold=0.75)[0][0] == "张总"     # 不再认成「错名」
    assert lib.people() == sorted(["张总", "李四"])             # 「错名」删空后消失
    assert len(lib.vectors_of("张总")) == 1 and len(lib.vectors_of("李四")) == 1
    # 再跑一次：已经在位，不需要修
    assert not any(i.needs_fix for i in collect(lib, [journal]))


def test_collect_computes_missing_vectors_and_writes_back(tmp_path):
    """日志里没有声纹向量（老流程）→ 现场补算一条；apply 时写回日志。"""
    lib = _library(tmp_path, {})
    journal = _journal(tmp_path, "m2", "老会议", "2026-12-18T09:00:00",
                       rows=[("SPEAKER_00", "张总", 4)])        # 没有 voice 记录
    calls = []

    def compute(wav, spans):
        calls.append((str(wav), list(spans)))
        return VEC_A

    items = collect(lib, [journal], compute=compute)
    assert len(calls) == 1 and len(calls[0][1]) == 4       # 拿这个人所有语句时间去算
    assert items[0].source == "computed" and not items[0].in_place

    stats = apply(lib, items)
    assert stats["added"] == 1
    assert lib.match(VEC_A, threshold=0.75)[0][0] == "张总"
    assert write_back_journals(items) == 1                 # 向量写回会议日志
    from meeting_bot.transcript import load_journal

    _t, _s, store = load_journal(journal)
    assert store.voice_vectors["SPEAKER_00"] == [1.0, 0.0, 0.0, 0.0]


def test_collect_skips_thin_or_audio_less_meetings(tmp_path):
    """只有 1 句 / 没有录音：不硬补算（算不准），只在清单里说明原因。"""
    lib = _library(tmp_path, {})
    thin = _journal(tmp_path, "m3", "短会", "2026-12-17T09:00:00",
                    rows=[("SPEAKER_00", "张总", 1)])

    def boom(*a, **k):
        raise AssertionError("样本太少不该去算向量")

    items = collect(lib, [thin], compute=boom)
    assert items[0].vector is None and items[0].source == "none" and items[0].note
    assert apply(lib, items)["skipped"] == 1


def test_duplicate_people_reports_same_voice_two_names(tmp_path):
    """同一个人两个名字 → 报出来（不擅自合并）。"""
    lib = _library(tmp_path, {"张总": [VEC_A], "张三": [VEC_A], "李四": [VEC_B]})
    dups = duplicate_people(lib)
    assert len(dups) == 1
    assert {dups[0]["a"], dups[0]["b"]} == {"张总", "张三"}    # 名字顺序不定，只看这一对
    assert dups[0]["score"] == pytest.approx(1.0)


def test_audit_checks_every_reviewed_vector_matches_its_own_name(tmp_path):
    """对账后的自检：每场每位发言人的向量查库，第一名就是本人。"""
    lib = _library(tmp_path, {"张总": [VEC_A], "李四": [VEC_B]})
    journal = _journal(tmp_path, "m4", "会", "2026-12-16T09:00:00",
                       rows=[("SPEAKER_00", "张总", 2), ("SPEAKER_01", "李四", 2)],
                       vectors={"SPEAKER_00": VEC_A, "SPEAKER_01": VEC_B})
    items = collect(lib, [journal])
    report = audit(lib, items)
    assert report["total"] == 2 and report["correct"] == 2 and report["wrong"] == 0

    # 故意把一条记到别人名下 → 自检要能抓出来
    lib2 = _library(tmp_path / "sub", {"错名": [np.array(VEC_A) * 1.0]})
    items2 = collect(lib2, [journal])
    assert audit(lib2, items2)["wrong"] >= 1
