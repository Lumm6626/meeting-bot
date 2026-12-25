# -*- coding: utf-8 -*-
"""面板「会议纪要」入口：清单扫描 + 点选预览 + 会议重命名（离屏，无网络/录音）。"""
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from datetime import datetime
from pathlib import Path

import pytest
from docx import Document
from PyQt6.QtWidgets import QApplication

from meeting_bot.export import (meeting_time_from_name, meeting_title_from_dirname,
                                minutes_to_docx, read_minutes_text, rename_meeting)
from meeting_bot.minutes_dialog import (MinutesViewerDialog, list_minutes)
from meeting_bot.translator import ActionItem, MinutesResult

_app = QApplication.instance() or QApplication([])


def _minutes(title="标题", summary="摘要") -> MinutesResult:
    return MinutesResult(
        title=title, summary=summary,
        key_points=["要点一"], decisions=["决定一"],
        action_items=[ActionItem(task="跟进客户", owner="张总", due="周五")],
        open_questions=["问题一"])


def _make_meeting(root: Path, dirname: str, title="标题") -> Path:
    directory = root / dirname
    directory.mkdir(parents=True, exist_ok=True)
    return minutes_to_docx(_minutes(title), directory / "纪要.docx")


# ---------------------------------------------------------------------------
# list_minutes
# ---------------------------------------------------------------------------

def test_list_minutes_only_lists_dirs_with_docx(tmp_path):
    _make_meeting(tmp_path, "2026-12-22 15_27 - AWC bi-weekly meeting EMEA")
    (tmp_path / "2026-12-01 10_00 - 只有逐字稿").mkdir()          # 没纪要：不列
    (tmp_path / ".recording").mkdir()
    (tmp_path / "stray.docx").write_bytes(b"x")

    picks = list_minutes(tmp_path)

    assert len(picks) == 1
    assert picks[0]["path"].name == "纪要.docx"
    assert picks[0]["title"] == "AWC bi-weekly meeting EMEA"
    assert picks[0]["when"] == "2026-12-22 15:27"


def test_list_minutes_sorted_by_meeting_time_not_mtime(tmp_path):
    """按会议开始时间倒序（mtime 会被重导/拷备份改乱，不能拿它排）。"""
    a = _make_meeting(tmp_path, "2026-10-27 14_01 - 老会议")
    b = _make_meeting(tmp_path, "2026-12-22 15_27 - 新会议")
    # 老会议的 mtime 人为调到最新：排序仍应把新会议排前面
    os.utime(a, (b.stat().st_mtime + 3600, b.stat().st_mtime + 3600))

    titles = [p["title"] for p in list_minutes(tmp_path)]

    assert titles == ["新会议", "老会议"]


def test_list_minutes_parses_legacy_dirname_and_falls_back_to_mtime(tmp_path):
    """两种历史目录名格式都认；解析不出时间的按 mtime 落底（也不丢条目）。"""
    _make_meeting(tmp_path, "2026-10-16_2354_e2e双语演练")
    _make_meeting(tmp_path, "手工改名的一场")

    picks = list_minutes(tmp_path)
    by_title = {p["title"]: p for p in picks}

    assert by_title["e2e双语演练"]["when"] == "2026-10-16 23:54"
    assert by_title["手工改名的一场"]["started"] is not None     # mtime 兜底


def test_list_minutes_missing_output_dir_is_empty(tmp_path):
    assert list_minutes(tmp_path / "不存在") == []


# ---------------------------------------------------------------------------
# read_minutes_text
# ---------------------------------------------------------------------------

def test_read_minutes_text_contains_all_sections(tmp_path):
    path = _make_meeting(tmp_path, "2026-12-22 15_27 - 周会", title="周会纪要")

    text = read_minutes_text(path)

    assert "# 周会纪要" in text
    assert "摘要" in text
    assert "要点一" in text and "决定一" in text
    assert "跟进客户 — 负责人：张总" in text and "周五" in text
    assert "问题一" in text


def test_read_minutes_text_broken_file_raises(tmp_path):
    bad = tmp_path / "纪要.docx"
    bad.write_bytes(b"not a docx")

    with pytest.raises(Exception):
        read_minutes_text(bad)


# ---------------------------------------------------------------------------
# MinutesViewerDialog
# ---------------------------------------------------------------------------

def _picks(tmp_path):
    p1 = _make_meeting(tmp_path, "2026-12-22 15_27 - 新会议", title="新会议纪要")
    p2 = _make_meeting(tmp_path, "2026-10-27 14_01 - 老会议", title="老会议纪要")
    return list_minutes(tmp_path)


def test_dialog_lists_and_previews_first_minutes(tmp_path):
    dlg = MinutesViewerDialog(_picks(tmp_path))

    assert dlg.list.count() == 2
    assert "新会议" in dlg.list.item(0).text()
    assert "新会议纪要" in dlg.text.toPlainText()          # 默认选中第一条
    assert dlg.path_label.text().endswith("纪要.docx")


def test_dialog_click_row_switches_preview(tmp_path):
    dlg = MinutesViewerDialog(_picks(tmp_path))

    dlg.list.setCurrentRow(1)

    text = dlg.text.toPlainText()
    assert "老会议纪要" in text and "新会议纪要" not in text
    assert dlg.current_text == text


def test_dialog_shows_error_text_when_docx_unreadable(tmp_path):
    """坏文件不能静默显示空内容 —— 要写明读取失败。"""
    picks = _picks(tmp_path)
    picks[0]["path"].write_bytes(b"broken")

    dlg = MinutesViewerDialog(picks)

    assert "读取失败" in dlg.text.toPlainText()


def test_dialog_empty_picks_disables_buttons():
    dlg = MinutesViewerDialog([])

    assert dlg.list.count() == 0
    assert not dlg.open_btn.isEnabled()
    assert not dlg.copy_btn.isEnabled()
    assert "没有可查看的会议纪要" in dlg.text.toPlainText()


def test_dialog_copy_fills_clipboard(tmp_path):
    dlg = MinutesViewerDialog(_picks(tmp_path))
    dlg.copy_btn.click()
    assert "新会议纪要" in QApplication.clipboard().text()


# ---------------------------------------------------------------------------
# 主窗口接线：面板有「会议纪要」按钮，点了开查看窗口（无纪要则只提示不弹窗）
# ---------------------------------------------------------------------------

def test_panel_has_minutes_button_and_opens_dialog(tmp_path, monkeypatch):
    import dataclasses

    import meeting_bot.app as appmod
    from meeting_bot.config import Settings

    monkeypatch.setattr(appmod, "QSystemTrayIcon", _FakeTray)
    monkeypatch.setattr(appmod, "secrets_source", lambda: "none")
    monkeypatch.setattr(appmod, "compute_speaker_embeddings", lambda *a, **k: {})
    settings = dataclasses.replace(
        Settings("https://example.invalid/v1", "sk-fake", "m1", "m2", tmp_path / "会议记录", tmp_path),
        background_after_stop=False)
    win = appmod.MainWindow(settings)
    try:
        assert win.minutes_btn.text() == "会议纪要"
        assert win.minutes_btn.isEnabled()
        for timer_name in ("_timer", "_elapsed_timer"):
            getattr(win, timer_name).stop()

        # 一场纪要都没有：只更新状态栏，不弹窗
        opened = []

        class _DlgStub:
            def __init__(self, picks, parent=None):
                opened.append(picks)

            def exec(self):
                return 1

        monkeypatch.setattr(appmod, "MinutesViewerDialog", _DlgStub)
        win._open_minutes()
        assert opened == []
        assert "还没有会议纪要" in win.status.text()

        # 有纪要：把清单传给查看窗口
        _make_meeting(tmp_path / "会议记录", "2026-12-22 15_27 - 周会", title="周会纪要")
        win._open_minutes()
        assert len(opened) == 1 and opened[0][0]["title"] == "周会"
    finally:
        win.hide()
        win.deleteLater()
        _app.processEvents()


class _FakeSignal:
    def connect(self, slot):
        pass


class _FakeTray:
    """最小托盘替身（离屏没有系统托盘）。"""

    class ActivationReason:
        Trigger = 0
        DoubleClick = 1

    def __init__(self, *a, **k):
        self.activated = _FakeSignal()

    def setToolTip(self, *a):
        pass

    def setContextMenu(self, *a):
        pass

    def show(self):
        pass

    def hide(self):
        pass

    def isVisible(self):
        return False

    def showMessage(self, *a, **k):
        pass


# ---------------------------------------------------------------------------
# 会议重命名：目录 / 纪要标题 / 逐字稿标题 / 会议日志标题 一起改
# ---------------------------------------------------------------------------


def _make_meeting_full(root: Path, dirname: str, title: str = "老名字"):
    """造一场完整会议：纪要.docx + 逐字稿.md + .recording 里的会议日志。"""
    doc = _make_meeting(root, dirname, title=title)
    directory = doc.parent
    (directory / "逐字稿.md").write_text(
        f"# 会议逐字稿：{title}\n\n**发言人A**　[00:00:01]\n\n你好\n",
        encoding="utf-8")
    rec = root / ".recording"
    rec.mkdir(parents=True, exist_ok=True)
    started = meeting_time_from_name(dirname) or datetime(2026, 12, 22, 15, 27)
    journal = rec / "rec_20261222_152703.jsonl"
    journal.write_text("\n".join([
        json.dumps({"t": "header", "title": title,
                    "started_at": started.isoformat(timespec="seconds")},
                   ensure_ascii=False),
        json.dumps({"t": "add", "seq": 1, "start": 1.0, "end": 2.0, "text": "你好",
                    "lang": "zh", "speaker": "", "translation": ""},
                   ensure_ascii=False),
        json.dumps({"t": "footer"}, ensure_ascii=False),
    ]) + "\n", encoding="utf-8")
    return doc, journal


def test_rename_meeting_updates_dir_minutes_transcript_and_journal(tmp_path):
    doc, journal = _make_meeting_full(tmp_path, "2026-12-22 15_27 - 老名字", title="老名字")

    new_doc = rename_meeting(doc, "新名字")

    new_dir = tmp_path / "2026-12-22 15_27 - 新名字"      # 日期前缀保留（排序靠它）
    assert new_doc == new_dir / "纪要.docx" and new_doc.is_file()
    assert not doc.parent.exists(), "旧目录还在（会变成两场会议）"
    assert "# 新名字" in read_minutes_text(new_doc), "纪要里的标题没改"
    first = (new_dir / "逐字稿.md").read_text(encoding="utf-8").splitlines()[0]
    assert first == "# 会议逐字稿：新名字"
    lines = journal.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    assert header["t"] == "header" and header["title"] == "新名字"
    assert header["started_at"] == "2026-12-22T15:27:00"   # 时间没动
    assert json.loads(lines[1])["text"] == "你好"           # 其余行原样不动
    picks = list_minutes(tmp_path)
    assert picks[0]["title"] == "新名字" and picks[0]["when"] == "2026-12-22 15:27"


def test_rename_meeting_strips_unfriendly_chars_in_dir_and_doc(tmp_path):
    doc, _ = _make_meeting_full(tmp_path, "2026-12-22 15_27 - 老名字", title="老名字")

    new_doc = rename_meeting(doc, "周会/复盘:Q4")

    assert new_doc.parent.name == "2026-12-22 15_27 - 周会_复盘_Q4"
    assert "# 周会_复盘_Q4" in read_minutes_text(new_doc)


def test_rename_meeting_conflict_raises_and_keeps_files(tmp_path):
    doc, _ = _make_meeting_full(tmp_path, "2026-12-22 15_27 - 老名字", title="老名字")
    _make_meeting_full(tmp_path, "2026-12-22 15_27 - 已有", title="已有")

    with pytest.raises(FileExistsError):
        rename_meeting(doc, "已有")

    assert doc.is_file() and doc.parent.name == "2026-12-22 15_27 - 老名字"
    assert "# 老名字" in read_minutes_text(doc)


def test_rename_meeting_rejects_blank_title(tmp_path):
    doc, _ = _make_meeting_full(tmp_path, "2026-12-22 15_27 - 老名字", title="老名字")
    with pytest.raises(ValueError):
        rename_meeting(doc, "   ")
    assert doc.is_file()


def test_rename_meeting_same_title_is_noop(tmp_path):
    doc, _ = _make_meeting_full(tmp_path, "2026-12-22 15_27 - 周会", title="周会")
    assert rename_meeting(doc, "周会") == doc
    assert doc.is_file()


def test_rename_meeting_dir_without_date_prefix(tmp_path):
    doc, _ = _make_meeting_full(tmp_path, "手工改名的一场", title="手工改名的一场")

    new_doc = rename_meeting(doc, "新名字")

    assert new_doc.parent.name == "新名字"
    assert "# 新名字" in read_minutes_text(new_doc)


def test_meeting_title_and_time_helpers():
    assert meeting_title_from_dirname("2026-12-22 15_27 - AWC bi-weekly meeting EMEA") \
        == "AWC bi-weekly meeting EMEA"
    assert meeting_title_from_dirname("2026-10-16_2354_e2e双语演练") == "e2e双语演练"
    assert meeting_title_from_dirname("手工改名的一场") == "手工改名的一场"
    assert meeting_time_from_name("2026-12-22 15_27 - 周会") \
        == datetime(2026, 12, 22, 15, 27)
    assert meeting_time_from_name("手工改名的一场") is None


# ---------------------------------------------------------------------------
# 纪要窗口的「重命名…」按钮
# ---------------------------------------------------------------------------

def _row_of(dlg, title: str) -> int:
    for i in range(dlg.list.count()):
        if title in dlg.list.item(i).text():
            return i
    raise AssertionError(f"列表里没有：{title}")


def test_dialog_rename_updates_list_and_reports_renamed(tmp_path, monkeypatch):
    import meeting_bot.minutes_dialog as md

    _make_meeting_full(tmp_path, "2026-12-22 15_27 - 周会", title="周会")
    dlg = MinutesViewerDialog(list_minutes(tmp_path))
    monkeypatch.setattr(md.QInputDialog, "getText",
                        staticmethod(lambda *a, **k: ("周会月会", True)))

    dlg.rename_btn.click()

    assert dlg.renamed is not None
    assert dlg.renamed["old_title"] == "周会"
    assert dlg.renamed["new_title"] == "周会月会"
    assert dlg.renamed["new_dir"] == "2026-12-22 15_27 - 周会月会"
    assert "周会月会" in dlg.list.item(0).text()
    assert "# 周会月会" in dlg.text.toPlainText()
    assert "周会月会" in dlg.path_label.text()
    assert (tmp_path / "2026-12-22 15_27 - 周会月会" / "纪要.docx").is_file()


def test_dialog_rename_cancelled_does_nothing(tmp_path, monkeypatch):
    import meeting_bot.minutes_dialog as md

    _make_meeting_full(tmp_path, "2026-12-22 15_27 - 周会", title="周会")
    dlg = MinutesViewerDialog(list_minutes(tmp_path))
    monkeypatch.setattr(md.QInputDialog, "getText",
                        staticmethod(lambda *a, **k: ("新名字", False)))

    dlg.rename_btn.click()

    assert dlg.renamed is None
    assert (tmp_path / "2026-12-22 15_27 - 周会" / "纪要.docx").is_file()
    assert "周会" in dlg.list.item(0).text()


def test_dialog_rename_failure_shows_warning_and_keeps_list(tmp_path, monkeypatch):
    import meeting_bot.minutes_dialog as md

    _make_meeting_full(tmp_path, "2026-12-22 15_27 - 周会", title="周会")
    _make_meeting_full(tmp_path, "2026-12-22 15_27 - 撞名", title="撞名")
    dlg = MinutesViewerDialog(list_minutes(tmp_path))
    dlg.list.setCurrentRow(_row_of(dlg, "周会"))
    monkeypatch.setattr(md.QInputDialog, "getText",
                        staticmethod(lambda *a, **k: ("撞名", True)))
    warns = []
    monkeypatch.setattr(md.QMessageBox, "warning",
                        staticmethod(lambda *a, **k: warns.append(a)))

    dlg.rename_btn.click()

    assert warns and "撞名" in str(warns[0][2])
    assert dlg.renamed is None
    assert (tmp_path / "2026-12-22 15_27 - 周会" / "纪要.docx").is_file()


def test_open_minutes_rename_updates_current_session_title(tmp_path, monkeypatch):
    """在纪要窗口里改完名：当前场次标题要跟着改（否则重导会写回旧目录）。"""
    import dataclasses

    import meeting_bot.app as appmod
    from meeting_bot.config import Settings

    monkeypatch.setattr(appmod, "QSystemTrayIcon", _FakeTray)
    monkeypatch.setattr(appmod, "secrets_source", lambda: "none")
    monkeypatch.setattr(appmod, "compute_speaker_embeddings", lambda *a, **k: {})
    settings = dataclasses.replace(
        Settings("https://example.invalid/v1", "sk-fake", "m1", "m2",
                 tmp_path / "会议记录", tmp_path),
        background_after_stop=False)
    win = appmod.MainWindow(settings)
    try:
        for timer_name in ("_timer", "_elapsed_timer"):
            getattr(win, timer_name).stop()
        _make_meeting(tmp_path / "会议记录", "2026-12-22 15_27 - 周会", title="周会")
        win._last_session = {"title": "2026-12-22 15:27 - 周会", "store": None}

        class _DlgStub:
            renamed = {
                "old_title": "周会", "new_title": "周会月会",
                "old_dir": "2026-12-22 15_27 - 周会",
                "new_dir": "2026-12-22 15_27 - 周会月会",
                "new_path": str(tmp_path / "会议记录" / "2026-12-22 15_27 - 周会月会" / "纪要.docx"),
            }

            def __init__(self, picks, parent=None):
                pass

            def exec(self):
                return 1

        monkeypatch.setattr(appmod, "MinutesViewerDialog", _DlgStub)
        win._open_minutes()

        assert win._last_session["title"] == "2026-12-22 15_27 - 周会月会"
        assert "会议已重命名" in win.status.text()
    finally:
        win.hide()
        win.deleteLater()
        _app.processEvents()
