# -*- coding: utf-8 -*-
"""会议纪要查阅：左侧列出所有已生成的纪要（纪要.docx），点一条右边直接看内容。

用户诉求（2026-12-24）：面板里要有「会议纪要」入口 —— 点一下能选历史场次的纪要来看。
以前纪要只能在 <output_dir>/<场次>/纪要.docx 里自己翻文件夹找（或会后弹窗里看到
一条路径），打开还要等 Word 起来。这里做成一个列表 + 预览的小窗口：

- 左边：按会议时间倒序的全部纪要（标题 · 时间），当前选中的那条高亮；
- 右边：纪要正文纯文本（标题段落带「# 」），只读、可复制；
- 下方：「用系统程序打开」调 Word/WPS 看原排版，「复制全文」进剪贴板。

扫描逻辑（:func:`list_minutes`）只认 ``<output_dir>/<场次>/纪要.docx``：没有纪要的
场次（只导出过逐字稿 / 导出失败）不列 —— 列出来点了只能看错误，不如不列。
"""
from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel,
                             QListWidget, QListWidgetItem, QPlainTextEdit,
                             QPushButton, QVBoxLayout)

from .export import read_minutes_text

MINUTES_FILENAME = "纪要.docx"

# 暗色主题（与 speaker_dialog 的内联样式同色）：本窗口是从 MainWindow 弹出来的，
# 但 QListWidget / QPlainTextEdit 不在 DARK_QSS 的覆盖范围里（默认浅底黑字），
# 直接继承主窗口样式会「黑框里一块白」—— 这里就地写死一套。
_LIST_QSS = (
    "QListWidget { background: #232839; border: 1px solid #343B4F;"
    " border-radius: 6px; color: #E6EAF2; alternate-background-color: #1F2433;"
    " selection-background-color: #2A7DE1; selection-color: #FFFFFF; }"
    "QListWidget::item { padding: 8px 10px; border-bottom: 1px solid #2A3145; }")
_TEXT_QSS = (
    "QPlainTextEdit { background: #1F2433; border: 1px solid #343B4F;"
    " border-radius: 6px; color: #E6EAF2; padding: 10px; font-size: 10pt; }"
    "QPlainTextEdit::selection { background: #2A7DE1; }")

# 场次目录名前缀：`export.meeting_dir` 生成「2026-12-22 15_27 - 标题」
# 或「2026-12-22_1527_标题」（老版本）；两种分隔符都认。
_DIR_TIME = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[ _]+(\d{2})[_:：\-]?(\d{2})")


def _dir_started(directory: Path) -> datetime | None:
    """从场次目录名开头解析会议开始时间；解析不出返回 None。"""
    m = _DIR_TIME.match(directory.name)
    if not m:
        return None
    try:
        return datetime(*(int(g) for g in m.groups()))
    except ValueError:
        return None


def _display_title(directory: Path) -> str:
    """列表里显示的标题：去掉目录名开头那串日期时间（时间已经单独显示）。"""
    name = directory.name
    m = _DIR_TIME.match(name)
    if m:
        rest = name[m.end():].strip(" -_·|")
        if rest:
            return rest
    return name


def list_minutes(output_dir: Path | str) -> list[dict]:
    """扫描 ``<output_dir>/*/纪要.docx``：返回按会议时间倒序的纪要清单。

    每项：``{"path": Path, "title": str, "when": str, "started": datetime|None}``。
    排序按**会议开始时间**（与「复核发言人」的场次清单一致）：不能按文件 mtime ——
    改名/重导/拷备份都会改 mtime，会把老会议排到前面（实测过）。
    目录名解析不出时间的（手动改过名）回落文件 mtime，至少不会乱序到最前。
    """
    out: list[dict] = []
    root = Path(output_dir)
    try:
        entries = [d for d in root.iterdir() if d.is_dir()]
    except OSError:
        return out
    for directory in entries:
        doc = directory / MINUTES_FILENAME
        if not doc.is_file():
            continue
        started = _dir_started(directory)
        if started is None:
            try:
                started = datetime.fromtimestamp(doc.stat().st_mtime)
            except OSError:
                started = None
        out.append({
            "path": doc,
            "title": _display_title(directory),
            "when": started.strftime("%Y-%m-%d %H:%M") if started else "",
            "started": started,
        })
    out.sort(key=lambda r: r["started"] or datetime.min, reverse=True)
    return out


class MinutesViewerDialog(QDialog):
    """会议纪要查阅窗口：左列表 + 右预览。

    ``picks``：:func:`list_minutes` 返回的清单（可从外面传进来，方便测试 / 复用）。
    """

    def __init__(self, picks, parent=None):
        super().__init__(parent)
        self.setWindowTitle("会议纪要")
        self.resize(980, 720)
        self._picks = list(picks or ())
        self.current_text = ""

        root = QVBoxLayout(self)

        tip = QLabel("点左边任意一场会议 → 右边直接看纪要；需要原排版就点「用系统程序打开」。")
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #8B93A7; font-size: 9pt;")
        root.addWidget(tip)
        body = QHBoxLayout()
        body.setSpacing(12)

        self.list = QListWidget()
        self.list.setStyleSheet(_LIST_QSS)
        self.list.setMinimumWidth(320)
        # 会议标题常很长（「2026-12-22 15_27 - AWC bi-weekly meeting EMEA」），
        # 不折行就会出现横向滚动条把标题裁掉一半 —— 自动换行 + 按内容给行高。
        self.list.setWordWrap(True)
        self.list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.list.setAlternatingRowColors(True)
        for item in self._picks:
            when = item.get("when") or ""
            label = f"{item['title']} · {when}" if when else str(item["title"])
            li = QListWidgetItem(label)
            li.setToolTip(str(item["path"]))
            self.list.addItem(li)
        body.addWidget(self.list, 0)

        right = QVBoxLayout()
        right.setSpacing(6)
        self.path_label = QLabel("")
        self.path_label.setStyleSheet("color: #8B93A7; font-size: 8.5pt;")
        self.path_label.setWordWrap(True)
        self.path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        right.addWidget(self.path_label)
        self.text = QPlainTextEdit()
        self.text.setStyleSheet(_TEXT_QSS)
        self.text.setReadOnly(True)
        self.text.setPlainText("")
        right.addWidget(self.text, 1)
        body.addLayout(right, 1)

        root.addLayout(body, 1)

        btns = QHBoxLayout()
        self.open_btn = QPushButton("用系统程序打开")
        self.copy_btn = QPushButton("复制全文")
        self.close_btn = QPushButton("关闭")
        btns.addWidget(self.open_btn)
        btns.addWidget(self.copy_btn)
        btns.addStretch(1)
        btns.addWidget(self.close_btn)
        root.addLayout(btns)

        self.list.currentRowChanged.connect(self._show_row)
        self.open_btn.clicked.connect(self._open_external)
        self.copy_btn.clicked.connect(self._copy_all)
        self.close_btn.clicked.connect(self.accept)

        if self._picks:
            self.list.setCurrentRow(0)
        else:
            self.text.setPlainText("（没有可查看的会议纪要）")
            self.open_btn.setEnabled(False)
            self.copy_btn.setEnabled(False)

    # ------------------------------------------------------------------

    def _show_row(self, row: int) -> None:
        """选中某场会议 → 读它的 纪要.docx 填到右边预览。"""
        if row < 0 or row >= len(self._picks):
            return
        pick = self._picks[row]
        path = Path(pick["path"])
        self.path_label.setText(str(path))
        try:
            text = read_minutes_text(path)
        except Exception as e:
            # 读不出来要把原因写出来（空着会让人以为纪要就是空的）
            text = f"（纪要读取失败：{e}）"
        self.current_text = text
        self.text.setPlainText(text)

    def _open_external(self) -> None:
        """用系统默认程序（Word / WPS）打开当前这条纪要的原文件。"""
        row = self.list.currentRow()
        if row < 0 or row >= len(self._picks):
            return
        path = Path(self._picks[row]["path"])
        startfile = getattr(os, "startfile", None)
        if startfile is None:
            self.text.setPlainText(
                self.current_text + f"\n\n（当前系统不支持自动打开，文件在：{path}）")
            return
        try:
            startfile(str(path))
        except OSError as e:
            self.text.setPlainText(
                self.current_text + f"\n\n（打开失败：{e}\n文件在：{path}）")

    def _copy_all(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.text.toPlainText())
