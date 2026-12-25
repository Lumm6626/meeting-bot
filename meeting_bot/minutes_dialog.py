# -*- coding: utf-8 -*-
"""会议纪要查阅：左侧列出所有已生成的纪要（纪要.docx），点一条右边直接看内容。

用户诉求（2026-12-24）：面板里要有「会议纪要」入口 —— 点一下能选历史场次的纪要来看。
以前纪要只能在 <output_dir>/<场次>/纪要.docx 里自己翻文件夹找（或会后弹窗里看到
一条路径），打开还要等 Word 起来。这里做成一个列表 + 预览的小窗口：

- 左边：按会议时间倒序的全部纪要（标题 · 时间），当前选中的那条高亮；
- 右边：纪要正文纯文本（标题段落带「# 」），只读、可复制；
- 下方：「重命名…」改会议名字（目录 / 纪要标题 / 逐字稿 / 复核列表一起改）、
  「用系统程序打开」调 Word/WPS 看原排版、「复制全文」进剪贴板。

扫描逻辑（:func:`list_minutes`）只认 ``<output_dir>/<场次>/纪要.docx``：没有纪要的
场次（只导出过逐字稿 / 导出失败）不列 —— 列出来点了只能看错误，不如不列。
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QInputDialog,
                             QLabel, QListWidget, QListWidgetItem, QMessageBox,
                             QPlainTextEdit, QPushButton, QVBoxLayout)

from .export import (meeting_time_from_name, meeting_title_from_dirname,
                     read_minutes_text, rename_meeting)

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
        started = meeting_time_from_name(directory.name)
        if started is None:
            try:
                started = datetime.fromtimestamp(doc.stat().st_mtime)
            except OSError:
                started = None
        out.append({
            "path": doc,
            "title": meeting_title_from_dirname(directory.name),
            "when": started.strftime("%Y-%m-%d %H:%M") if started else "",
            "started": started,
        })
    out.sort(key=lambda r: r["started"] or datetime.min, reverse=True)
    return out


class MinutesViewerDialog(QDialog):
    """会议纪要查阅窗口：左列表 + 右预览。

    ``picks``：:func:`list_minutes` 返回的清单（可从外面传进来，方便测试 / 复用）。
    ``renamed``：本次打开期间改过名就是 ``{"old_title","new_title","old_dir",
    "new_dir","new_path"}``，没改过为 None（主窗口据此把当前场次标题一起更新）。
    """

    def __init__(self, picks, parent=None):
        super().__init__(parent)
        self.setWindowTitle("会议纪要")
        self.resize(980, 720)
        self._picks = list(picks or ())
        project_dir = Path(self._picks[0]["path"]).parent.parent if self._picks else None
        self._output_dir = project_dir
        self.current_text = ""
        self.renamed: dict | None = None

        root = QVBoxLayout(self)

        tip = QLabel(
            "点左边任意一场会议 → 右边直接看纪要；需要原排版就点「用系统程序打开」。"
            "「重命名…」会给选中的会议换名字（纪要、逐字稿、复核发言人列表一起改）。")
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
        self.rename_btn = QPushButton("重命名…")
        self.rename_btn.setToolTip("给选中的这场会议换名字（目录 / 纪要标题 / 逐字稿 / 复核列表一起改）")
        self.open_btn = QPushButton("用系统程序打开")
        self.copy_btn = QPushButton("复制全文")
        self.close_btn = QPushButton("关闭")
        btns.addWidget(self.rename_btn)
        btns.addWidget(self.open_btn)
        btns.addWidget(self.copy_btn)
        btns.addStretch(1)
        btns.addWidget(self.close_btn)
        root.addLayout(btns)

        self.list.currentRowChanged.connect(self._show_row)
        self.rename_btn.clicked.connect(self._rename_current)
        self.open_btn.clicked.connect(self._open_external)
        self.copy_btn.clicked.connect(self._copy_all)
        self.close_btn.clicked.connect(self.accept)

        self._fill_items()
        if self._picks:
            self.list.setCurrentRow(0)
        else:
            self.text.setPlainText("（没有可查看的会议纪要）")
            for btn in (self.rename_btn, self.open_btn, self.copy_btn):
                btn.setEnabled(False)

    # ------------------------------------------------------------------

    def _fill_items(self) -> None:
        """按当前 _picks 重填左列表条目（初次打开 / 改名后刷新都用它）。"""
        self.list.blockSignals(True)
        self.list.clear()
        for item in self._picks:
            when = item.get("when") or ""
            label = f"{item['title']} · {when}" if when else str(item["title"])
            li = QListWidgetItem(label)
            li.setToolTip(str(item["path"]))
            self.list.addItem(li)
        self.list.blockSignals(False)

    def _reload(self, select_path: Path | None = None) -> None:
        """重新扫描 <output_dir>：改名后目录变了，旧清单不能再信。"""
        if self._output_dir is None:
            return
        self._picks = list_minutes(self._output_dir)
        self._fill_items()
        if not self._picks:
            self.text.setPlainText("（没有可查看的会议纪要）")
            return
        row = 0
        if select_path is not None:
            for i, item in enumerate(self._picks):
                if Path(item["path"]) == Path(select_path):
                    row = i
                    break
        self.list.setCurrentRow(row)
        self._show_row(row)              # 选中的还是同一行时 currentRowChanged 不会发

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

    def _rename_current(self) -> None:
        """给选中这场会议改名：弹输入框 → 改目录 + 纪要标题 + 逐字稿 + 会议日志。"""
        row = self.list.currentRow()
        if row < 0 or row >= len(self._picks):
            return
        pick = self._picks[row]
        old = str(pick["title"])
        new, ok = QInputDialog.getText(
            self, "重命名会议",
            f"给这场会议起个新名字（纪要、逐字稿、复核发言人列表都会跟着改）：\n\n原名字：{old}",
            text=old)
        if not ok:
            return
        new = str(new or "").strip()
        if not new or new == old:
            return
        old_path = Path(pick["path"])
        try:
            new_path = rename_meeting(old_path, new)
        except Exception as e:
            QMessageBox.warning(self, "重命名失败", f"没能改名：\n{e}")
            return
        self.renamed = {
            "old_title": old,
            "new_title": new,
            "old_dir": old_path.parent.name,
            "new_dir": Path(new_path).parent.name,
            "new_path": str(new_path),
        }
        self._reload(select_path=Path(new_path))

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
