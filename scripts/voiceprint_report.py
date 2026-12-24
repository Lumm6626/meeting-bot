# -*- coding: utf-8 -*-
"""声纹库体检：谁被记住了、样本够不够、下次认不认得出、有没有互相像到会认错。

用法::

    python scripts/voiceprint_report.py              # 表格（默认）
    python scripts/voiceprint_report.py --json       # 机器可读
    python scripts/voiceprint_report.py --dedupe     # 清掉历史重复样本（先备份）
    python scripts/voiceprint_report.py --prune      # 清掉同一个人名下「互相不像」的离群样本

「留一召回」= 拿某个人的某条样本去查库（排除它自己），看排第一的是不是本人。
单条样本没法留一自检，显示 «—» ——也就意味着这个人的可靠性还没经过验证。
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from meeting_bot.voiceprints import (DEFAULT_THRESHOLD, VoiceprintLibrary,  # noqa: E402
                                     cosine)

# 中文输出在 Windows 控制台（GBK）下的兜底：不这么做打出来全是乱码
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _worst_other(name: str, vec, pool: dict[str, list]) -> tuple[float, str]:
    """这条样本最像的「别人」是谁、多像（用来预判会认错的风险）。"""
    best, who = 0.0, ""
    for other, vectors in pool.items():
        if other == name:
            continue
        for ov in vectors:
            score = cosine(vec, ov)
            if score > best:
                best, who = score, other
    return best, who


def inspect(lib: VoiceprintLibrary, threshold: float = DEFAULT_THRESHOLD) -> dict:
    names = lib.people()
    pool = {n: lib.vectors_of(n) for n in names}
    people = []
    for name in names:
        vecs = pool[name]
        intra = [cosine(a, b) for i, a in enumerate(vecs) for b in vecs[i + 1:]]
        hits, tries = 0, 0
        risky = (0.0, "")
        for i, query in enumerate(vecs):
            own = max((cosine(query, p) for j, p in enumerate(vecs) if j != i), default=None)
            if own is None:
                continue                       # 只有一条样本：无法留一自检
            other_score, other_name = _worst_other(name, query, pool)
            tries += 1
            if own >= threshold and own > other_score:
                hits += 1
            if other_score > risky[0]:
                risky = (other_score, other_name)
        people.append({
            "name": name,
            "samples": len(vecs),
            "meetings": lib.meetings_of(name),
            "intra": round(sum(intra) / len(intra), 3) if intra else None,
            "recall": f"{hits}/{tries}" if tries else "—",
            # 单条样本时也给出「最像的别人」，但它没有自检可比
            "risk": round(risky[0], 3) if risky[1] else None,
            "risk_name": risky[1] or None,
        })
    return {
        "people": len(names),
        "samples": sum(len(v) for v in pool.values()),
        "threshold": threshold,
        "entries": people,
        # 跨人相似度最高的一对（越接近阈值，越容易认错）
        "collisions": sorted(
            ({"a": a, "b": b, "score": round(cosine(va, vb), 3)}
             for i, a in enumerate(names) for b in names[i + 1:]
             for va in pool[a] for vb in pool[b]),
            key=lambda d: -d["score"])[:3],
    }


def render(report: dict) -> str:
    head = (f"声纹库：{report['people']} 人 / {report['samples']} 条样本"
            f"（认人阈值 {report['threshold']:.2f}）")
    lines = [head, "",
             f"{'姓名':16s}{'样本':>4s}{'场次':>4s}{'自相似':>7s}{'留一召回':>8s}  最像的别人"]
    for e in report["entries"]:
        intra = f"{e['intra']:.2f}" if e["intra"] is not None else " — "
        risk = (f"{e['risk']:.2f} {e['risk_name']}" if e["risk_name"] else "—")
        lines.append(f"{e['name']:16s}{e['samples']:>4d}{e['meetings']:>4d}"
                     f"{intra:>7s}{e['recall']:>8s}  {risk}")
    if report["collisions"]:
        lines += ["", "最容易被搞混的几对（超过阈值就会认错）："]
        for c in report["collisions"]:
            flag = "⚠️" if c["score"] >= report["threshold"] else "  "
            lines.append(f"  {flag} {c['a']} ↔ {c['b']}  {c['score']:.3f}")
    thin = [e["name"] for e in report["entries"] if e["samples"] < 2]
    if thin:
        lines += ["", f"只有 1 条样本（可靠性未经验证，下次标记可再加厚）：{'、'.join(thin)}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="声纹库体检")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--dedupe", action="store_true",
                    help="清掉近似重复的历史样本（先备份成 声纹库.json.bak-时间戳）")
    ap.add_argument("--prune", action="store_true",
                    help="清掉同一个人的离群样本（跟自己其他样本都不像的那几条；先备份）")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help=f"认人阈值（默认 {DEFAULT_THRESHOLD}）")
    args = ap.parse_args(argv)

    lib = VoiceprintLibrary()
    if not lib.people():
        print(f"声纹库还是空的（{lib.path}）：标记/命名一次说话人就会开始记。")
        return 0

    if args.dedupe:
        removed = lib.dedupe()
        if not removed:
            print("没有重复样本，无需清理。")
        else:
            backup = lib.path.with_name(
                lib.path.name + ".bak-" + datetime.now().strftime("%Y%m%d_%H%M%S"))
            shutil.copy2(lib.path, backup)
            ok = lib.save()
            detail = "、".join(f"{n} 删 {c} 条" for n, c in sorted(removed.items()))
            print(f"已清理：{detail}（备份 {backup.name}，保存{'成功' if ok else '失败'}）")
        print()

    if args.prune:
        removed = lib.prune_outliers()
        if not removed:
            print("没有离群样本，无需清理。")
        else:
            backup = lib.path.with_name(
                lib.path.name + ".bak-" + datetime.now().strftime("%Y%m%d_%H%M%S"))
            shutil.copy2(lib.path, backup)
            ok = lib.save()
            detail = "、".join(f"{n} 删 {len(v)} 条留 {len(lib.vectors_of(n))} 条"
                              for n, v in sorted(removed.items()))
            print(f"已清理离群样本：{detail}（备份 {backup.name}，"
                  f"保存{'成功' if ok else '失败'}）")
        print()

    report = inspect(lib, args.threshold)
    print(json.dumps(report, ensure_ascii=False, indent=1) if args.json else render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
