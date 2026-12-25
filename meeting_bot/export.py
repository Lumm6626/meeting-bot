# -*- coding: utf-8 -*-
"""导出：逐字稿 Markdown + 纪要 Word。"""
from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

from docx import Document

from .config import Settings
from .transcript import TranscriptStore
from .translator import MinutesResult, TranslationError, Translator

MINUTES_FAILED_SUMMARY = "（纪要生成失败，请查看逐字稿）"
NO_TRANSLATOR_SUMMARY = "（翻译接口不可用，未生成纪要）"


def _safe_title(title: str) -> str:
    r"""净化标题：替换路径分隔符、Windows 非法字符与控制符，防止路径穿越。

    - `..` / `../` 中的斜杠与点被处理，标题无法逃出 output_dir；
    - `\ / : * ? " < > |` 与全部 C0 控制符（含 \t \r \n）及 DEL（\x7f）替换为 `_`，
      避免 Windows 文件名 OSError；
    - 净化后为空（空串、纯点、纯空格；控制符已先变成 `_`）回退「未命名会议」，最长 80 字符；
    - strip 在截断后再兜一次，避免超长标题截断时重新露出尾随空格/点。
    """
    # \x5c 即反斜杠（写成转义码，避免被工具链/编辑器吞掉一层）
    t = re.sub(r'[\x00-\x1f\x7f\x5c/:*?"<>|]', "_", title).strip(" .")
    return t[:80].strip(" .") or "未命名会议"


_XML_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _xml_safe(s: str) -> str:
    r"""删除 XML 1.0 非法控制符（保留 \t \n \r），避免 python-docx 抛 ValueError。

    python-docx 将字符串写入 XML，遇到 0x00-0x08 / 0x0b / 0x0c / 0x0e-0x1f 会报
    "All strings must be XML compatible"；LLM 生成的纪要内容不可信，统一先清洗。
    """
    return _XML_ILLEGAL.sub("", s)


def meeting_dir(settings: Settings, title: str, started_at: datetime) -> Path:
    """产物目录：标题已含日期时直接用标题（避免「日期_时间_日期 时间」重复）。"""
    safe = _safe_title(title)
    if re.match(r"^\d{4}-\d{2}-\d{2}", safe):
        d = settings.output_dir / safe
    else:
        d = settings.output_dir / f"{started_at:%Y-%m-%d_%H%M}_{safe}"
    # 防线：净化后仍校验落点包含关系，且先校验后建目录（越界不留半成品）
    assert d.resolve().is_relative_to(settings.output_dir.resolve())
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_transcript(store: TranscriptStore, directory: Path,
                     title: str, started_at: datetime,
                     md_text: str | None = None) -> Path:
    """写逐字稿；md_text 非空时复用调用方缓存的 Markdown，避免重复渲染。"""
    path = directory / "逐字稿.md"
    path.write_text(md_text if md_text is not None else store.to_markdown(title, started_at),
                    encoding="utf-8")
    return path


def minutes_to_docx(minutes: MinutesResult, path: Path) -> Path:
    doc = Document()
    doc.add_heading(_xml_safe(minutes.title), level=1)
    doc.add_paragraph(_xml_safe(minutes.summary))
    doc.add_heading("讨论要点", level=2)
    for p in minutes.key_points:
        doc.add_paragraph(_xml_safe(p), style="List Bullet")
    doc.add_heading("会议结论", level=2)
    for p in minutes.decisions:
        doc.add_paragraph(_xml_safe(p), style="List Bullet")
    doc.add_heading("行动项", level=2)
    for a in minutes.action_items:
        task = _xml_safe((a.task or "").strip()) or "（未命名任务）"
        owner = _xml_safe((a.owner or "").strip()) or "待定"
        due = f"（截止：{_xml_safe(a.due)}）" if a.due else ""
        doc.add_paragraph(f"{task} — 负责人：{owner}{due}", style="List Bullet")
    doc.add_heading("待跟进问题", level=2)
    for p in minutes.open_questions:
        doc.add_paragraph(_xml_safe(p), style="List Bullet")
    doc.save(str(path))
    return path


def _iter_paragraphs(doc):
    """文档里所有段落（含表格，递归下钻）——纪要模板可能把人名放进表格。

    合并单元格在 python-docx 的 ``row.cells`` 里会重复返回同一个 tc，按 XML 路径去重。
    """
    seen: set[str] = set()

    def _yield(paragraph):
        try:
            key = paragraph._element.getroottree().getpath(paragraph._element)
        except Exception:
            key = ""
        if key and key in seen:
            return None
        if key:
            seen.add(key)
        return paragraph

    for paragraph in doc.paragraphs:
        got = _yield(paragraph)
        if got is not None:
            yield got

    def _walk_tables(tables):
        for table in list(tables or []):
            for row in table.rows:
                for cell in row.cells:
                    for paragraph in cell.paragraphs:
                        got = _yield(paragraph)
                        if got is not None:
                            yield got
                    yield from _walk_tables(getattr(cell, "tables", []) or [])

    yield from _walk_tables(getattr(doc, "tables", []) or [])


def _set_paragraph_text(paragraph, text: str) -> None:
    """整段文本写进第一个 run（保住它的字号/加粗），其余 run 清空。

    注：这会把一段里多个 run 的**逐 run 格式**合并成第一个 run 的格式 —— 人名替换是
    本地尽力而为（纪要正文通常整段同一格式）；需要完全保真就把 REEXPORT_MINUTES_LLM
    打开，让 LLM 重写纪要。
    """
    runs = list(paragraph.runs)
    if not runs:
        paragraph.add_run(text)
        return
    runs[0].text = text
    for run in runs[1:]:
        run.text = ""


def read_minutes_text(path: Path | str) -> str:
    """把 纪要.docx 读成可读纯文本（标题段落前加「# 」，段间空行）。

    给面板里的「会议纪要」预览用：看一眼纪要内容不该非得开 Word。
    读不出来（文件损坏 / 不是 docx）直接抛异常，由调用方决定怎么提示。
    """
    doc = Document(str(path))
    lines: list[str] = []
    for paragraph in _iter_paragraphs(doc):
        text = (paragraph.text or "").strip()
        if not text:
            continue
        style = getattr(getattr(paragraph, "style", None), "name", "") or ""
        if style == "Title" or style.startswith("Heading"):
            if lines:
                lines.append("")
            lines.append(f"# {text}")
            lines.append("")
        else:
            lines.append(text)
            lines.append("")
    return "\n".join(lines).strip()


def patch_minutes_names(path: Path, renames: dict[str, str]) -> bool:
    """把纪要里出现的旧显示名就地换成新名字（本地改 docx，**不调 LLM、零 token**）。

    为什么需要它：复核/改名是最高频的动作（听完一段确认是谁 → 填名字），而以前每次
    都走 ``export_all`` → 又让 LLM 把纪要整篇重写一遍：要等十几秒、花几千 token，
    内容还可能和原来不一样。逐字稿本来就是本地渲染的；纪要只需把「发言人A → 张总」
    原地替换 —— 改名这件事根本不需要模型。

    细节（踩过）：
    - 单趟替换（长名字优先 + 转义）：不能逐个 ``str.replace`` —— 那样
      ``{发言人A: 发言人B, 发言人B: 李四}`` 会把 A 连锁改成李四，旧名是别人名字的
      子串时也会误伤；
    - 先写临时文件再 ``os.replace``：直接覆盖原 docx 时如果在写到一半失败（磁盘满 /
      被占用），原纪要会被截断成损坏文件；
    - 返回是否真的改动了；文件不存在 / 老名字没出现 / 文档打不开 → False（不抛）。
    需要「按新名字整篇重写纪要」时把 .env 的 REEXPORT_MINUTES_LLM=true 打开。
    """
    pairs = [(str(old), str(new)) for old, new in dict(renames or {}).items()
             if str(old).strip() and str(new).strip() and str(old) != str(new)]
    target = Path(path)
    if not pairs or not target.is_file():
        return False
    pairs.sort(key=lambda item: len(item[0]), reverse=True)   # 长名字优先，避免被前缀吃掉
    mapping = dict(pairs)
    pattern = re.compile("|".join(re.escape(old) for old, _ in pairs))
    try:
        doc = Document(str(target))
    except Exception:
        return False
    changed = False
    for paragraph in _iter_paragraphs(doc):
        text = paragraph.text
        new_text = pattern.sub(lambda m: mapping[m.group(0)], text)
        if new_text != text:
            _set_paragraph_text(paragraph, new_text)
            changed = True
    if not changed:
        return False
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        doc.save(str(tmp))
        os.replace(str(tmp), str(target))
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        return False
    return True


def export_all(store: TranscriptStore, settings: Settings, title: str,
               started_at: datetime,
               translator: Translator | None = None) -> tuple[Path, Path]:
    directory = meeting_dir(settings, title, started_at)
    md = store.to_markdown(title, started_at)
    transcript_path = write_transcript(store, directory, title, started_at, md_text=md)
    # 纪要模板（standard / action_first / bilingual）：由 .env 的 MINUTES_TEMPLATE 决定，
    # 老 Settings（无该字段的测试替身）回落 standard。
    template = (getattr(settings, "minutes_template", "standard") or "standard").strip().lower()
    if translator is not None:
        try:
            minutes = translator.minutes(md, template=template)
        except TranslationError:
            # 纪要失败不阻断导出：逐字稿已落盘，纪要降级为占位内容
            minutes = MinutesResult(title=_safe_title(title), summary=MINUTES_FAILED_SUMMARY)
    else:
        minutes = MinutesResult(title=_safe_title(title), summary=NO_TRANSLATOR_SUMMARY)
    minutes_path = minutes_to_docx(minutes, directory / "纪要.docx")
    return transcript_path, minutes_path
