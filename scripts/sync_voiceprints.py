# -*- coding: utf-8 -*-
"""声纹对账：把「复核发言人」里确认过的姓名真正落进声纹库。

为什么要它（2026-12-24 对账发现）：复核完所有会议、把名字都填对了，但声纹库里只有
一半左右 —— 有的场次日志里根本没有声纹向量（老版本快速认人没把向量写进日志），
填了名字也学不进去；还有几条向量记在别人名下（早期自动套错建议名的残留），下次
照样认错人。

用法::

    python scripts/sync_voiceprints.py                 # 只看：对账清单（不改任何文件）
    python scripts/sync_voiceprints.py --compute       # 顺便算出「没向量」场次的向量（要模型，约 10~25 秒/场）
    python scripts/sync_voiceprints.py --compute --apply   # 真的改库（先备份 声纹库.json）

做完会顺手跑一次自检：每场每位发言人的向量查库，第一名是不是他本人。
"""
from __future__ import annotations

import argparse
import io
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from meeting_bot.config import PROJECT_ROOT  # noqa: E402
from meeting_bot.voiceprint_sync import (apply, audit, collect,  # noqa: E402
                                         duplicate_people, write_back_journals)
from meeting_bot.voiceprints import VOICEPRINT_FILENAME, VoiceprintLibrary  # noqa: E402

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _journals(output_dir: Path) -> list[Path]:
    """会议日志（发起那次对账的时间倒序；abandoned 空壳不要）。"""
    directory = Path(output_dir) / ".recording"
    paths = [p for p in directory.glob("rec_*.jsonl") if "abandoned" not in p.name]
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把复核结果对账进声纹库")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "会议记录"))
    parser.add_argument("--library", default=str(PROJECT_ROOT / VOICEPRINT_FILENAME))
    parser.add_argument("--compute", action="store_true",
                        help="为日志里没向量的发言人现场补算一条（要加载声纹模型）")
    parser.add_argument("--apply", action="store_true", help="真的改库（默认只看）")
    args = parser.parse_args(argv)

    library = VoiceprintLibrary(Path(args.library))
    compute = None
    client = None
    if args.compute:
        from meeting_bot.diarize_client import FastDiarizer
        from meeting_bot.config import load_settings
        from meeting_bot.audio_clip import find_tracks

        settings = load_settings()
        client = FastDiarizer(token=str(getattr(settings, "hf_token", "") or ""))

        def compute(wav, spans):                     # noqa: ANN001
            tracks = {k: str(v) for k, v in find_tracks(wav).items()}
            return client.embed_spans(wav, spans, tracks=tracks or None)

    try:
        journals = _journals(Path(args.output_dir))
        print(f"会议日志 {len(journals)} 场，声纹库现有 {len(library.people())} 人")
        items = collect(library, journals, compute=compute,
                        progress=lambda d, t: print(f"\r  处理中 {d}/{t}", end="", flush=True))
        print()
    finally:
        if client is not None:
            client.close()

    todo = [it for it in items if it.needs_fix]
    skipped = [it for it in items if it.vector is None]
    print(f"\n已命名发言人对账：共 {len(items)} 条，需要修 {len(todo)} 条，缺向量 {len(skipped)} 条")
    for it in todo:
        bits = []
        if it.misplaced:
            bits.append("从 " + "/".join(it.misplaced) + " 名下移过来")
        if not it.in_place:
            bits.append("入库")
        print(f"  [{it.when}] {it.name} ({it.label}, {it.segments} 句) → "
              f"{' + '.join(bits)}  [{it.source}]")
    if skipped:
        print("\n缺向量（学不进库）：")
        for it in skipped:
            print(f"  [{it.when}] {it.name} ({it.label}, {it.segments} 句) {it.note}".rstrip())

    dups = duplicate_people(library)
    if dups:
        print("\n可能是同一个人、却存了两个名字（需要你决定用哪个）：")
        for d in dups:
            print(f"  {d['a']} ({d['a_count']} 条)  ↔  {d['b']} ({d['b_count']} 条)"
                  f"   相似度 {d['score']}")

    if not args.apply:
        print("\n（只看没改。要真改库请加 --apply；先 --compute 才能补上缺向量的那些）")
        return 0

    if todo:
        backup = Path(args.library).with_name(
            f"{VOICEPRINT_FILENAME}.bak-{datetime.now():%Y%m%d_%H%M%S}")
        backup.write_bytes(Path(args.library).read_bytes())
        print(f"\n已备份声纹库 → {backup.name}")
    stats = apply(library, items)
    written = write_back_journals(items)
    if written:
        print(f"已把 {written} 条补算的向量写回对应会议日志（以后打开那场就有「疑似谁」建议）")
    if library.save():
        print(f"已写回声纹库：入库 {stats['added']}，纠正错名 {stats['moved']}，"
              f"已在位 {stats['already']}，跳过 {stats['skipped']}，失败 {stats['failed']}")
    else:
        print(f"写回声纹库失败：{library.last_error}")
        return 1

    report = audit(library, items)
    print(f"\n自检（拿每场的向量查库）：{report['correct']}/{report['total']} 条第一名就是本人，"
          f"认成别人 {report['wrong']}，查不到 {report['unknown']}")
    for p in report["problems"][:20]:
        print(f"  [{p['when']}] {p['name']} → 认成 {p['got'] or '(无)'}（{p['score']}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
