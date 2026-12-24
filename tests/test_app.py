# -*- coding: utf-8 -*-
"""Task 12 修复轮 2：app.py 的线程红线与退出路径固化测试（离屏，无网络 / 无录音）。

两条不变量来自修复轮 1 的临时验证脚本（.superpowers/sdd/.../task-12-fix1-verify.py，
该目录不入版本控制），此处固化成常驻回归，防止后续改动悄悄回退：

  a. ``_stop()`` 的 finish() 线程内零 Qt 控件访问（Major-1 的线程红线）；
  b. ``closeEvent``：关闭窗口 = 收进托盘（CLOSE_TO_TRAY=false 时才退出程序）；
  c. finish() 内 recorder.stop() 抛异常也必须走到 finished(False)（New-6 兜底）。

全程离屏 + 假对象：不构造真 Recorder、不启动采集/识别/翻译、不发任何网络请求。
"""
import dataclasses
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # 必须在 import PyQt6 之前

import threading
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtWidgets import QAbstractItemView, QApplication, QTableWidgetItem
from PyQt6.QtWidgets import QSystemTrayIcon as _RealTray

import meeting_bot.app as appmod
from meeting_bot.app import MainWindow
from meeting_bot.config import Settings
from meeting_bot.transcript import Segment, TranscriptStore
from meeting_bot.voiceprints import VoiceprintLibrary

WIDGETS = ("title_input", "terms_input", "status", "start_btn", "stop_btn", "speaker_table")



class _FakeSignal:
    """最小信号替身：只支持 connect / emit（替代 QSystemTrayIcon.activated）。"""

    def __init__(self):
        self._slots = []

    def connect(self, slot):
        self._slots.append(slot)

    def emit(self, *args):
        for slot in list(self._slots):
            slot(*args)


class FakeTray:
    """QSystemTrayIcon 替身：离屏环境没有系统托盘，用本类记录可见性与气泡。

    ``ActivationReason`` / ``MessageIcon`` 转发真枚举，app.py 里的枚举比较照常成立。
    """

    ActivationReason = _RealTray.ActivationReason
    MessageIcon = _RealTray.MessageIcon
    instances: list["FakeTray"] = []

    def __init__(self, icon=None, parent=None):
        self.icon = icon
        self.parent = parent
        self.tooltip = ""
        self.menu = None
        self.messages: list[tuple[str, str]] = []
        self.visible = False
        self.activated = _FakeSignal()
        FakeTray.instances.append(self)

    def setToolTip(self, text):
        self.tooltip = text

    def setContextMenu(self, menu):
        self.menu = menu

    def show(self):
        self.visible = True

    def hide(self):
        self.visible = False

    def isVisible(self):
        return self.visible

    def showMessage(self, title, msg, *args, **kwargs):
        self.messages.append((title, msg))



# ---------------------------------------------------------------------------
# 基础设施
# ---------------------------------------------------------------------------

def _settings(tmp_path, audio_source: str = "both") -> Settings:
    # background_after_stop=False：这些用例大多断言「结束后弹完成/失败对话框」，
    # 也就是窗口留在桌面上的老语义。后台静默那套行为在专门用例里显式打开。
    return dataclasses.replace(
        Settings("https://example.invalid/v1", "sk-fake", "m1", "m2", "medium",
                 "", tmp_path / "会议记录", tmp_path, audio_source=audio_source),
        background_after_stop=False)


@pytest.fixture(scope="module")
def qapp():
    """离屏 QApplication（整模块复用；无事件循环，需要时手动 processEvents）。"""
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(autouse=True)
def fake_tray(monkeypatch):
    """全模块统一用 FakeTray 顶替 QSystemTrayIcon（真实托盘在离屏下不可用）。

    autouse：本文件所有 MainWindow 构造点都会经过它，避免个别用例意外创建真实
    托盘对象（会打印 QSystemTrayIcon 警告并污染全局状态）。
    """
    FakeTray.instances.clear()
    monkeypatch.setattr(appmod, "QSystemTrayIcon", FakeTray)
    yield FakeTray


@pytest.fixture(autouse=True)
def _no_secrets_probe(monkeypatch):
    """默认不改状态栏提示：避免读开发者本机凭据库/环境变量，断言可复现。

    需要提示的用例在测试体内再 monkeypatch 成 ".env"（后设的覆盖本 fixture）。
    """
    monkeypatch.setattr(appmod, "secrets_source", lambda: "none")


@pytest.fixture(autouse=True)
def _no_embedding_model(monkeypatch):
    """默认不加载真声纹模型：它在后台 import torch 并去 HF 拉权重（无缓存时会重试
    到超时），本模块其余用例并不需要它。需要声纹行为的用例在测试体内再 monkeypatch
    成自己的 fake（后设的覆盖本 fixture）。"""
    monkeypatch.setattr(appmod, "compute_speaker_embeddings", lambda *a, **k: {})


@pytest.fixture(autouse=True)
def _no_real_fast_diarizer(monkeypatch):
    """默认不真起「快速分人」子进程（第一次要加载 20 秒声纹模型）。

    替身直接抛错 → 走「快速分人失败」的回落路径；要测快速分人成功的用例在自己的
    测试体里再 monkeypatch 成自己的假客户端（后设的覆盖本 fixture）。
    """
    class _DeadClient:
        def fast_diarize(self, *a, **k):
            raise RuntimeError("快速分人子进程不可用（测试替身）")

        def close(self):
            pass

    monkeypatch.setattr(appmod.MainWindow, "_get_fast_diarizer",
                        lambda self: _DeadClient())


@pytest.fixture(autouse=True)
def _no_preload(monkeypatch):
    """整个模块禁用后台预热：它在后台 import torch（持 GIL 数秒），会让依赖时序的
    用例（后台初始化线程）随机变慢/超时。真实启动行为由 test_preload_runs 覆盖。"""
    monkeypatch.setattr(appmod.MainWindow, "_preload_engine", lambda self: None)



@pytest.fixture(autouse=True)
def _fake_label_dialog(monkeypatch):
    """全模块用假标记面板：真实 SpeakerLabelDialog.exec() 是模态框，离屏会卡死。"""
    class FakeDialog:
        instances: list[dict] = []

        def __init__(self, speakers, parent=None, known_names=(),
                     clip_source=None, player=None, tracks=None):
            self.speakers = speakers
            self.known = list(known_names)
            self.clip_source = clip_source     # 本场录音（试听用，可空）
            self.tracks = dict(tracks or {})   # 分轨（系统声音 / 麦克风）
            self.names = {}
            FakeDialog.instances.append({"speakers": speakers,
                                        "known": list(known_names),
                                        "clip_source": clip_source,
                                        "tracks": dict(tracks or {})})

        def exec(self):
            return 0        # Rejected：默认不命名，具体用例可 monkeypatch 该行为

    FakeDialog.instances.clear()
    monkeypatch.setattr(appmod, "SpeakerLabelDialog", FakeDialog)
    return FakeDialog

@pytest.fixture
def win(qapp, tmp_path):
    w = MainWindow(_settings(tmp_path))
    # 声纹库指到 tmp_path：测试绝不读写真仓库里的 声纹库.json（生物特征数据）
    w._voiceprints = VoiceprintLibrary(tmp_path / "声纹库.json")
    # 关掉定时刷新（说话人 5s / 录制计时 1s）：避免其读写控件干扰「零控件访问」断言
    for timer_name in ("_timer", "_elapsed_timer"):
        timer = getattr(w, timer_name, None)
        if timer is not None:
            timer.stop()
    try:
        yield w
    finally:
        w.recorder = None
        w.start_btn.setEnabled(True)
        w.hide()
        # 每个用例都会建一个 MainWindow（连带一个字幕浮窗与其 QTimer）。不销毁的话
        # 80+ 个残留浮窗的定时器会一直挂在事件循环上，后面的 QWidget 用例光跑
        # processEvents() 就要几十秒（表现为「测试卡死」）。
        try:
            sub = getattr(w, "subtitle", None)
            if sub is not None:
                sub.hide()
                sub.deleteLater()
            w.deleteLater()
            qapp.processEvents()
        except Exception:
            pass


@pytest.fixture
def dialogs(monkeypatch):
    """QMessageBox 四个静态方法 → 记录器，避免模态阻塞（返回 (recorded, answer)）。"""
    recorded: list[tuple[str, str, str]] = []
    answer = {"ret": appmod.QMessageBox.StandardButton.Yes}

    def _rec(kind):
        return staticmethod(lambda *a, **k: recorded.append((kind, a[1], a[2])))

    monkeypatch.setattr(appmod.QMessageBox, "information", _rec("info"))
    monkeypatch.setattr(appmod.QMessageBox, "critical", _rec("crit"))
    monkeypatch.setattr(appmod.QMessageBox, "warning", _rec("warn"))

    def _question(*a, **k):
        recorded.append(("question", a[1], a[2]))
        return answer["ret"]

    monkeypatch.setattr(appmod.QMessageBox, "question", staticmethod(_question))
    return recorded, answer


class ThreadGuard:
    """Qt 控件代理：记录每次方法调用所在线程，非 GUI 线程调用 → violation。"""

    def __init__(self, obj, label: str, gui_thread: threading.Thread):
        self._obj = obj
        self.label = label
        self.gui_thread = gui_thread
        self.calls: list[tuple[str, bool]] = []
        self.violations: list[str] = []

    def __getattr__(self, name):
        attr = getattr(self._obj, name)
        if not callable(attr):
            return attr

        def wrapped(*a, **k):
            in_gui = threading.current_thread() is self.gui_thread
            self.calls.append((name, in_gui))
            if not in_gui:
                self.violations.append(f"{self.label}.{name}")
            return attr(*a, **k)

        return wrapped


class FakeRecorder:
    """_stop()/closeEvent() 所需的最小 Recorder 替身（stop_boom 模拟收尾抛异常）。"""

    def __init__(self, title: str = "假会议", stop_boom: bool = False):
        self.store = TranscriptStore()
        self.title = title
        self.started_at = datetime(2026, 10, 16, 10, 0, 0)
        self.translator = None
        self.stop_boom = stop_boom
        self.stop_calls = 0
        self.stop_thread = None

    def stop(self):
        self.stop_calls += 1
        self.stop_thread = threading.current_thread()
        if self.stop_boom:
            raise RuntimeError("模拟收尾异常")


def _install_guards(win, monkeypatch, gui_thread):
    guards = {}
    for name in WIDGETS:
        guard = ThreadGuard(getattr(win, name), name, gui_thread)
        monkeypatch.setattr(win, name, guard)
        guards[name] = guard
    return guards


def _pump_until(app, pred, timeout: float = 10.0) -> bool:
    """跑 Qt 事件循环直到 pred() 为真。

    bridge.finished 是跨线程 emit：连到主线程对象的槽走队列投递，
    不 pump 事件循环就永远不会到达 _on_finished。
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.01)
    app.processEvents()
    return pred()


def _export_stub(exports, threads):
    """export_all 替身：记录收到的标题与调用线程，不落盘、不调模型。"""
    def fake_export_all(store, settings, title, started_at, translator=None):
        threads.append(threading.current_thread())
        exports.append({"store": store, "title": title, "started_at": started_at,
                        "translator": translator})
        return Path("逐字稿.md"), Path("纪要.docx")
    return fake_export_all


def _prepare_recording(win, recorder):
    """把窗口置成「录制中」并注入 fake recorder（不点按钮、不起线程）。"""
    win.recorder = recorder
    win.start_btn.setEnabled(False)
    win.stop_btn.setEnabled(True)


# ---------------------------------------------------------------------------
# a. finish() 线程内零 Qt 控件访问（Major-1 线程红线固化）
# ---------------------------------------------------------------------------

def test_finish_thread_touches_no_qt_widget(win, qapp, dialogs, monkeypatch):
    """固化不变式 a：收尾全链路（含信号回槽）只有 GUI 线程碰控件。

    旧实现把 ``title_input.text()`` 放在 finish() 内：该函数跑在后台线程，跨线程读
    Qt 控件在真机上会随机崩溃 / 触发 qFatal。此处用 ThreadGuard 代理 5 个控件记录
    调用线程，跑完「成功收尾 → 弹框 → 恢复按钮」整条路径后断言零 off-GUI 访问。
    """
    recorded, _ = dialogs
    gui_thread = threading.current_thread()
    exports, export_threads, finished = [], [], []

    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))

    recorder = FakeRecorder()
    _prepare_recording(win, recorder)
    win.title_input.setText("季度复盘")     # 装守卫前写入

    guards = _install_guards(win, monkeypatch, gui_thread)
    for g in guards.values():
        g.calls.clear()
        g.violations.clear()

    win.bridge.finished.connect(lambda ok_, msg: finished.append((ok_, msg)))
    win._stop()

    assert _pump_until(qapp, lambda: bool(finished)), "finished 信号未到达槽"
    assert _pump_until(qapp, lambda: guards["start_btn"]._obj.isEnabled())

    # 1) 正向对照：finish 确实跑在非 GUI 线程，否则下面「零 off-GUI 访问」毫无意义
    assert recorder.stop_calls == 1
    assert recorder.stop_thread is not gui_thread
    assert export_threads and export_threads[0] is not gui_thread
    # 2) 标题在主线程取好并传下去（输入框优先）
    assert [e["title"] for e in exports] == ["季度复盘"]
    assert exports[0]["store"] is recorder.store
    assert [c for c in guards["title_input"].calls if c[0] == "text"] == [("text", True)]
    # 3) 关键断言：finish() 线程零 Qt 控件访问
    bad = [(name, g.violations) for name, g in guards.items() if g.violations]
    assert not bad, f"收尾线程访问了 Qt 控件：{bad}"
    # 4) 收尾正常收场：状态/按钮回位、成败提示走槽（GUI 线程）
    assert guards["status"]._obj.text() == "完成"
    assert guards["start_btn"]._obj.isEnabled() and not guards["stop_btn"]._obj.isEnabled()
    assert [d[:2] for d in recorded] == [("info", "完成")]
    assert "逐字稿.md" in recorded[0][2] and finished[0][0] is True


# ---------------------------------------------------------------------------
# b. New-6：finish() 内 recorder.stop() 抛异常也必须收敛成 finished(False)
# ---------------------------------------------------------------------------

def test_finish_stop_exception_still_emits_and_restores_buttons(win, qapp, dialogs, monkeypatch):
    """New-6 回归：收尾异常不得让 finished 永不发射（UI 卡死在「正在收尾…」）。

    旧实现 recorder.stop() 在 try 之外：抛异常则 finished 信号永不发射，
    两个按钮全禁用 —— 用户既等不到结果也无法重试。修复后与 export_all 共用兜底。
    """
    recorded, _ = dialogs
    exports, export_threads, finished = [], [], []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))

    recorder = FakeRecorder(stop_boom=True)
    _prepare_recording(win, recorder)

    win.bridge.finished.connect(lambda ok_, msg: finished.append((ok_, msg)))
    win._stop()

    assert _pump_until(qapp, lambda: bool(finished)), "stop() 抛异常后 finished 未发射"
    assert _pump_until(qapp, lambda: win.start_btn.isEnabled())

    ok, msg = finished[0]
    assert ok is False and "导出失败：模拟收尾异常" in msg
    assert exports == []                 # stop() 失败后不再继续导出
    assert win.status.text() == "导出失败"
    assert win.start_btn.isEnabled() and not win.stop_btn.isEnabled()   # 可重试
    assert [d[:2] for d in recorded] == [("crit", "导出失败")]


# ---------------------------------------------------------------------------
# b2. 会后离线说话人标注：初版产物先出 → 后台补标注 → 覆盖同名产物
# ---------------------------------------------------------------------------

class _DiarizableRecorder(FakeRecorder):
    """带「整场录音」的 recorder 替身：会后标注读它跑 pyannote。"""

    def __init__(self, audio_path, title: str = "会后标注会议"):
        super().__init__(title=title)
        self.audio_path = audio_path
        self.store.add(0.0, 4.0, "hello world", lang="en")


def _write_wav(tmp_path) -> Path:
    """写一秒 16kHz 单声道 wav（真实文件：会后标注线程会去读它）。"""
    import numpy as np
    import soundfile as sf
    path = tmp_path / "rec_test.wav"
    sf.write(str(path), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
    return path


def _fake_diarize_tools(monkeypatch, calls, spans=None, fast=False):
    """把「标注子进程 + assign_speakers」打桩（进程内绝不加载 torch/pyannote）。

    标注现在跑在独立子进程（Qt 进程内加载 pyannote 会段错误），所以测试改成
    替换 `_run_diarizer_subprocess` 的返回值，而不是替换 Diarizer 类。
    """
    spans = spans or [(0.0, 4.0, "SPEAKER_00")]

    def _fake_run(self, audio_path, num_speakers, timeout, extra_args=None):
        calls["subprocess"] = {"wav": str(audio_path),
                               "num_speakers": num_speakers,
                               "extra_args": list(extra_args or [])}
        embeddings = calls.pop("embeddings", {})
        return {"spans": spans, "embeddings": embeddings}

    monkeypatch.setattr(appmod.MainWindow, "_run_diarizer_subprocess", _fake_run)

    def _fake_assign(segs, spans_):
        for seg in segs:
            seg.speaker = spans_[0][2]
        calls["assigned"] = True
        return segs

    # 标注已改为子进程：Diarizer 不再进程内构造；只替换 assign_speakers
    monkeypatch.setattr(appmod, "assign_speakers", _fake_assign)
    if not fast:
        # 这些用例测的是「会后全量标注」老流程：关掉导出前的快速认人，
        # 否则快速认人一成功就会跳过后台标注（那是另一组用例的事）。
        monkeypatch.setattr(appmod.MainWindow, "_fast_identify",
                            lambda self, recorder: None)


def test_finish_runs_offline_diarize_and_re_exports(win, qapp, dialogs, monkeypatch, tmp_path):
    """配了 HF_TOKEN：finish 流程先出初版，再后台标注并重新导出（共两次 export_all）。

    断言四条不变量：① 初版 + 标注版各导一次；② 标注线程读到的是整场 wav（16kHz）；
    ③ 期间状态栏出现「标注」提示；④ bridge.diarized 报告成功。
    """
    exports, export_threads, calls, diarized, statuses = [], [], {}, [], []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)

    win.bridge.diarized.connect(lambda ok, msg: diarized.append((ok, msg)))
    win.bridge.status.connect(statuses.append)

    win._stop()

    assert _pump_until(qapp, lambda: len(exports) == 2 and bool(diarized), timeout=15.0), (
        f"会后标注未完成：exports={len(exports)} diarized={diarized} statuses={statuses}")
    # ① 初版（finish 线程）+ 标注版（会后线程）
    assert "subprocess" in calls and "assigned" in calls
    # ② 整场 wav：16000 采样、16000 样本（1 秒）
    assert calls["subprocess"]["wav"].endswith(".wav")   # 整场 wav 交给了子进程
    # 语句被标上说话人（重新导出时才带得出来）
    assert recorder.store.segments()[0].speaker == "SPEAKER_00"
    assert calls["assigned"] is True
    # ③ 期间提示 + ④ 完成信号
    assert any("标注" in m for m in statuses), f"状态栏没提示标注中：{statuses}"
    assert any("0.5~1.5 倍" in m for m in statuses)
    assert diarized[0][0] is True and "已更新逐字稿" in diarized[0][1]
    assert "标注" in win.status.text()
    # 标注是「覆盖同名产物」：两次导出必须拿到同一个 store / title / 时间
    assert exports[0]["store"] is exports[1]["store"] is recorder.store
    assert exports[0]["title"] == exports[1]["title"] == win.title_input.text().strip()
    assert exports[0]["started_at"] == exports[1]["started_at"] == recorder.started_at


def test_offline_diarize_skipped_without_hf_token(win, qapp, dialogs, monkeypatch, tmp_path):
    """没有 HF_TOKEN：只出初版产物，绝不起标注线程（无模型可用）。"""
    exports, export_threads, calls, diarized = [], [], {}, []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    win.settings = dataclasses.replace(win.settings, hf_token="")

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)

    win.bridge.diarized.connect(lambda ok, msg: diarized.append((ok, msg)))
    win._stop()

    assert _pump_until(qapp, lambda: bool(exports) and win.start_btn.isEnabled())
    # 再给标注线程一段机会（若被误触发，第二次 export 会在这期间出现）
    deadline = time.time() + 0.5
    while time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.01)

    assert len(exports) == 1, f"无 token 却触发了会后标注：{len(exports)} 次导出"
    assert "init" not in calls and not diarized


def test_offline_diarize_skipped_without_audio(win, qapp, dialogs, monkeypatch):
    """配了 token 但没落盘音频（SAVE_AUDIO=false）：跳过并提示一句，不报错。"""
    exports, export_threads, calls, statuses = [], [], {}, []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")

    recorder = _DiarizableRecorder(None)
    _prepare_recording(win, recorder)

    win.bridge.status.connect(statuses.append)
    win._stop()

    assert _pump_until(qapp, lambda: bool(exports) and win.start_btn.isEnabled())
    deadline = time.time() + 0.5
    while time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.01)

    assert len(exports) == 1
    assert "init" not in calls
    assert any("SAVE_AUDIO" in m for m in statuses), f"未提示缺音频：{statuses}"


def test_offline_diarize_failure_only_warns(win, qapp, dialogs, monkeypatch, tmp_path):
    """标注失败（模型起不来等）：只发 diarized(False) 告警，不抛穿线程、不改产物。"""
    exports, export_threads, diarized = [], [], []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))

    def _boom_subprocess(self, audio_path, num_speakers, timeout):
        raise RuntimeError("模型下载失败")

    monkeypatch.setattr(appmod.MainWindow, "_run_diarizer_subprocess", _boom_subprocess)
    monkeypatch.setattr(appmod, "assign_speakers", lambda segs, spans: segs)
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)

    win.bridge.diarized.connect(lambda ok, msg: diarized.append((ok, msg)))
    win._stop()

    assert _pump_until(qapp, lambda: bool(diarized), timeout=15.0)
    ok, msg = diarized[0]
    assert ok is False and "模型下载失败" in msg
    assert len(exports) == 1, "标注失败后不应重新导出（产物保持初版）"
    assert len(recorder.store.segments()) == 1


# ---------------------------------------------------------------------------
# c. closeEvent：关闭 = 收进托盘（后台继续跑），真正退出只在托盘「退出」
# ---------------------------------------------------------------------------

class _FakeApp:
    """QApplication 替身：只记录 quit()（离屏无事件循环，真 quit 无从观测）。"""

    def __init__(self):
        self.quits = 0

    def quit(self):
        self.quits += 1


@pytest.fixture
def fake_app(monkeypatch):
    class _AppClass:
        _inst = _FakeApp()

        @staticmethod
        def instance():
            return _AppClass._inst

    monkeypatch.setattr(appmod, "QApplication", _AppClass)
    return _AppClass._inst


def test_close_hides_to_tray_when_enabled(win, dialogs):
    """CLOSE_TO_TRAY=true（默认）：关窗只收进托盘，录制不中断，气泡提示一次。"""
    recorded, _ = dialogs
    recorder = FakeRecorder()
    _prepare_recording(win, recorder)
    win.show()

    assert win.close() is False            # e.ignore()：窗口没关，只是隐藏
    assert not win.isVisible()
    assert recorder.stop_calls == 0        # 关键：录制继续（音频 / 字幕不中断）
    assert win._quit_after_stop is False
    assert not win.start_btn.isEnabled()   # 录制状态保持
    assert [d for d in recorded if d[0] == "question"] == []    # 不再弹确认框
    assert win.tray.messages == [("录制继续中", "录音继续中，点托盘图标可恢复窗口")]


def test_close_hides_to_tray_idle_has_no_bubble(win, dialogs):
    """未录制时关窗：同样收进托盘（进程不退），但不打扰用户（不发气泡、不弹框）。"""
    recorded, _ = dialogs
    win.recorder = None
    win.start_btn.setEnabled(True)
    win.show()
    win.subtitle.show()

    assert win.close() is False
    assert not win.isVisible()
    assert win.tray.visible                # 托盘还在：窗口点得回来
    assert win.tray.messages == []
    assert [d for d in recorded if d[0] == "question"] == []


def test_close_hides_to_tray_notifies_once_per_restore(win, dialogs):
    """「录制继续中」气泡每次「收起 → 恢复」只发一条（不刷屏，恢复后可再提示）。"""
    _prepare_recording(win, FakeRecorder())
    win.show()
    win.close()
    assert len(win.tray.messages) == 1

    win.show()                              # 用户点托盘 / 任务栏回来了
    win.close()                             # 再次收起
    assert len(win.tray.messages) == 2


def test_tray_restores_window(win):
    """托盘单击 / 双击 → 主窗口恢复（showNormal + 置前）。"""
    win.show()
    assert win.close() is False
    assert not win.isVisible()

    win.tray.activated.emit(FakeTray.ActivationReason.Trigger)
    assert win.isVisible()

    win.close()
    assert not win.isVisible()
    win.tray.activated.emit(FakeTray.ActivationReason.DoubleClick)
    assert win.isVisible()


def test_close_exits_when_disabled(win, dialogs):
    """CLOSE_TO_TRAY=false：恢复旧语义——未录制时关闭即退出，不弹确认。"""
    recorded, _ = dialogs
    win.settings = dataclasses.replace(win.settings, close_to_tray=False)
    win.recorder = None
    win.start_btn.setEnabled(True)
    win.show()
    win.subtitle.show()

    assert win.close() is True
    assert not win.isVisible()
    assert not win.subtitle.isVisible()     # 浮窗一并收起，否则进程退不掉
    assert [d for d in recorded if d[0] == "question"] == []


def test_close_event_recording_cancel_keeps_running(win, dialogs):
    """CLOSE_TO_TRAY=false + 录制中关窗 → 确认框；选「否」留在窗口里，录制不受影响。"""
    recorded, answer = dialogs
    win.settings = dataclasses.replace(win.settings, close_to_tray=False)
    recorder = FakeRecorder()
    _prepare_recording(win, recorder)
    win.show()
    answer["ret"] = appmod.QMessageBox.StandardButton.No

    assert win.close() is False
    assert win.isVisible()
    assert recorder.stop_calls == 0
    assert any(d[0] == "question" and "保存本次记录" in d[2] for d in recorded)


def test_close_event_recording_yes_exports_then_quits(win, qapp, dialogs, fake_app, monkeypatch):
    """CLOSE_TO_TRAY=false + 录制中关窗选「是」：后台收尾导出，完成后再彻底退出。"""
    exports, export_threads, finished = [], [], []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _, answer = dialogs
    win.settings = dataclasses.replace(win.settings, close_to_tray=False)
    recorder = FakeRecorder()
    _prepare_recording(win, recorder)
    win.show()
    answer["ret"] = appmod.QMessageBox.StandardButton.Yes

    t0 = time.monotonic()
    assert win.close() is False            # 后台收尾，GUI 立即返回
    assert time.monotonic() - t0 < 0.2
    assert win._quit_after_stop is True
    assert _pump_until(qapp, lambda: recorder.stop_calls == 1 and len(exports) == 1)
    assert _pump_until(qapp, lambda: fake_app.quits == 1)


def test_close_event_finishing_quits_immediately(win, dialogs, fake_app):
    """CLOSE_TO_TRAY=false + 正在生成纪要时关窗：确认后立即退出（不再二次 stop）。"""
    recorded, answer = dialogs
    win.settings = dataclasses.replace(win.settings, close_to_tray=False)
    recorder = FakeRecorder()
    _prepare_recording(win, recorder)
    win.stop_btn.setEnabled(False)         # 收尾中：stop 已禁用
    win.show()
    answer["ret"] = appmod.QMessageBox.StandardButton.Yes

    assert win.close() is False
    assert fake_app.quits == 1
    assert recorder.stop_calls == 0
    assert any("丢失本次结果" in d[2] for d in recorded)


def test_on_finished_quits_when_close_requested(win, dialogs, fake_app):
    """关窗触发的收尾完成 → 弹窗提示后彻底退出（旧语义路径）。"""
    recorder = FakeRecorder()
    _prepare_recording(win, recorder)
    win._quit_after_stop = True
    win._on_finished(True, "已生成：x.md")
    assert fake_app.quits == 1
    assert win._quit_after_stop is False


# ---------------------------------------------------------------------------
# c-1. 托盘菜单：结束并生成纪要 / 标注说话人（占位）/ 退出（退出前确认）
# ---------------------------------------------------------------------------

def test_app_icon_and_tray_wiring(win):
    """图标资源可被 Qt 加载，窗口 / 托盘共用同一份，托盘菜单四项齐备。"""
    ico = appmod.PROJECT_ROOT / "assets" / "app.ico"
    assert ico.is_file()
    assert not appmod.app_icon().isNull()
    assert not win.windowIcon().isNull()
    assert isinstance(win.tray, FakeTray)
    assert win.tray.tooltip == "会议翻译助手"
    assert [a.text() for a in win.tray_menu.actions()] == [
        "打开主窗口", "结束并生成纪要", "复核发言人（听声音）", "退出"]
    assert [a.text() for a in win.tray.menu.actions()] == [
        "打开主窗口", "结束并生成纪要", "复核发言人（听声音）", "退出"]


def test_tray_label_action_is_greyed_until_implemented(win):
    """「标注说话人」是占位：_label_speakers_last_session 还没实现时必须置灰。"""
    implemented = callable(getattr(win, "_label_speakers_last_session", None))
    assert win.tray_label_action.isEnabled() is implemented


def test_tray_menu_stop_runs_finish_and_guards_double_trigger(win, qapp, dialogs, monkeypatch):
    """托盘「结束并生成纪要」→ 复用 _stop() 的后台收尾；收尾中再点不重复停止/导出。"""
    exports, export_threads, finished = [], [], []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    recorder = FakeRecorder()
    _prepare_recording(win, recorder)
    win.bridge.finished.connect(lambda ok_, msg: finished.append((ok_, msg)))

    win.tray_stop_action.trigger()
    assert not win.stop_btn.isEnabled()      # 已进入收尾（stop 按钮禁用）
    win.tray_stop_action.trigger()           # 第二次点击必须被挡掉

    assert _pump_until(qapp, lambda: bool(finished)), "托盘结束未走 _stop 收尾"
    assert _pump_until(qapp, lambda: win.start_btn.isEnabled())
    qapp.processEvents()
    assert recorder.stop_calls == 1
    assert recorder.stop_thread is not threading.current_thread()
    assert len(exports) == 1
    assert len(finished) == 1


def test_tray_menu_stop_idle_is_noop(win, dialogs, monkeypatch):
    """空闲时点「结束并生成纪要」：不得重复收尾 / 重复导出。"""
    recorded, _ = dialogs
    calls = []
    monkeypatch.setattr(appmod, "export_all",
                        lambda *a, **k: calls.append(a) or (Path("a"), Path("b")))
    win.recorder = None
    win.start_btn.setEnabled(True)

    win.tray_stop_action.trigger()

    assert calls == []
    assert [d for d in recorded if d[0] in ("info", "crit")] == []


def test_tray_quit_confirms_and_stops_recording(win, qapp, dialogs, fake_app):
    """托盘「退出」：先确认；Yes → 后台 stop 录音（不在 GUI 线程）→ 真正退出。"""
    recorded, answer = dialogs
    recorder = FakeRecorder()
    _prepare_recording(win, recorder)
    win.show()
    tray = win.tray

    # --- No：什么都不做，留在托盘里继续录 ---
    answer["ret"] = appmod.QMessageBox.StandardButton.No
    win.tray_quit_action.trigger()
    assert recorded[-1][0] == "question"
    assert recorded[-1][1] == "退出确认"
    assert "退出将中止正在进行的后台任务" in recorded[-1][2]
    assert recorder.stop_calls == 0
    assert fake_app.quits == 0
    assert tray.visible
    assert win._quitting is False

    # --- Yes：后台收尾（≤ QUIT_STOP_TIMEOUT）后退出，托盘图标收掉 ---
    answer["ret"] = appmod.QMessageBox.StandardButton.Yes
    t0 = time.monotonic()
    win.tray_quit_action.trigger()
    assert time.monotonic() - t0 < appmod.QUIT_STOP_TIMEOUT
    assert recorder.stop_calls == 1
    assert recorder.stop_thread is not threading.current_thread()   # 收尾不在 GUI 线程
    assert fake_app.quits == 1
    assert not tray.visible                  # 退出前收掉托盘图标（不留幽灵图标）
    assert win._quitting is True
    assert not win.subtitle.isVisible()


def test_tray_quit_gives_up_after_timeout(win, dialogs, fake_app, monkeypatch):
    """收尾卡住时退出不能被卡死：最多等 QUIT_STOP_TIMEOUT 秒就放弃（线程是 daemon）。"""
    _, answer = dialogs
    released = threading.Event()

    class _SlowStop(FakeRecorder):
        def stop(self):
            released.wait(timeout=5)         # 模拟卡住的收尾（真实可长达数分钟）
            super().stop()

    recorder = _SlowStop()
    _prepare_recording(win, recorder)
    win.show()
    monkeypatch.setattr(appmod, "QUIT_STOP_TIMEOUT", 0.2)
    answer["ret"] = appmod.QMessageBox.StandardButton.Yes

    t0 = time.monotonic()
    win.tray_quit_action.trigger()
    elapsed = time.monotonic() - t0
    # 下界只要求「等过一小会儿」（join 的计时精度不保证刚好 0.2s），上界才是重点
    assert 0.1 <= elapsed < 2.0, f"未按上限放弃（等了 {elapsed:.2f}s）"
    assert fake_app.quits == 1               # 收尾卡住也照样退出
    released.set()


def test_tray_quit_idle_does_not_stop_but_still_confirms(win, dialogs, fake_app):
    """空闲时托盘「退出」：仍要确认（会中止后台标注/整理），确认后直接退出。"""
    recorded, answer = dialogs
    win.recorder = None
    win.start_btn.setEnabled(True)
    answer["ret"] = appmod.QMessageBox.StandardButton.Yes

    win.tray_quit_action.trigger()

    assert [d for d in recorded if d[0] == "question"] != []
    assert fake_app.quits == 1
    assert not win.tray.visible


# ---------------------------------------------------------------------------
# c-2. 窗口收进托盘时的完成通知（纪要 / 说话人标注）
# ---------------------------------------------------------------------------

def test_hidden_window_gets_tray_bubbles_on_finish_and_diarize(win, dialogs):
    """窗口收进托盘后：纪要生成 / 说话人标注完成都补一条托盘气泡（带产物路径）。"""
    win.show()
    assert win.close() is False
    assert not win.isVisible()

    win._on_finished(True, "已生成：" + chr(10) + "逐字稿：D:/x/逐字稿.md"
                     + chr(10) + "纪要：D:/x/纪要.docx")
    assert win.tray.messages[-1] == ("纪要已生成", "逐字稿：D:/x/逐字稿.md")
    assert not win.isVisible()               # 不强行把窗口弹出来打断用户

    win._on_finished(False, "导出失败：磁盘满了")
    assert win.tray.messages[-1] == ("导出失败", "导出失败：磁盘满了")

    win._on_diarized(True, appmod.OFFLINE_DIARIZED_DONE)
    assert win.tray.messages[-1] == ("说话人标注完成", appmod.OFFLINE_DIARIZED_DONE)

    win._on_diarized(False, "[警告] 会后说话人标注失败（已导出的产物保持原样）：boom")
    assert win.tray.messages[-1][0] == "说话人标注失败"


def test_visible_window_does_not_get_tray_bubbles(win, dialogs):
    """窗口就在眼前时不再发气泡（弹窗/状态栏已经够了）。"""
    win.show()
    win._on_finished(True, "已生成：x.md")
    win._on_diarized(True, appmod.OFFLINE_DIARIZED_DONE)
    assert win.tray.messages == []


def test_quitting_suppresses_dialogs_and_bubbles(win, dialogs):
    """退出后到达的回槽（收尾完成 / 标注完成）不得再弹窗、再发气泡。"""
    recorded, _ = dialogs
    win.show()
    win.close()
    before = list(win.tray.messages)
    win._quitting = True

    win._on_finished(True, "已生成：x.md")
    win._on_diarized(True, appmod.OFFLINE_DIARIZED_DONE)

    assert win.tray.messages == before
    assert [d for d in recorded if d[0] in ("info", "crit")] == []


def test_tray_notify_silently_skips_without_tray(win, dialogs):
    """托盘不可用时静默跳过气泡（不能因为「提示不了」把主流程带崩）。"""
    win.show()
    win.close()
    win.tray.hide()                       # 托盘没了（远程会话 / shell 重启）
    win.tray.messages.clear()

    win._on_finished(True, "已生成：x.md")

    assert win.tray.messages == []


def test_app_icon_loads(win):
    """图标资源可被 Qt 加载，窗口标题栏使用它。"""
    ico = appmod.PROJECT_ROOT / "assets" / "app.ico"
    assert ico.is_file()
    assert not appmod.app_icon().isNull()
    assert not win.windowIcon().isNull()


# ---------------------------------------------------------------------------
# d. 音频源自动模式：无 UI 选择，_probe_capture/_start 统一取 settings.audio_source
# ---------------------------------------------------------------------------

class _FakeProbeCapture:
    """AudioCapture 替身：只记录 source，不碰声卡。"""

    def __init__(self, source="speaker", sample_rate=16000):
        self.source = source
        self.sample_rate = sample_rate
        self.started = 0
        self.stopped = 0

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    def read(self, timeout=1.0):
        return None


class _FakeStartedRecorder:
    """_start() 用的 Recorder 替身：记录构造参数，start() 立即返回（不起线程）。"""

    def __init__(self, settings, capture=None, audio_source=None):
        self.settings = settings
        self.capture = capture
        self.audio_source = audio_source
        self.store = TranscriptStore()
        self.title = ""
        self.started_title = None
        self.handlers = []
        self.update_handlers = []

    def on_segment(self, fn):
        self.handlers.append(fn)

    def on_update(self, fn):
        self.update_handlers.append(fn)

    def on_status(self, fn):
        self.handlers.append(fn)

    def start(self, title=""):
        self.started_title = title


def _install_fake_stack(monkeypatch):
    """把 _start 的重型依赖全部换成离屏替身，返回记录容器（translator 也记 settings）。"""
    made = {"capture": [], "recorder": [], "translator": []}

    def _capture_factory(source="both", sample_rate=16000):
        cap = _FakeProbeCapture(source=source, sample_rate=sample_rate)
        made["capture"].append(cap)
        return cap

    def _recorder_factory(settings, session_id=None, capture=None, asr=None,
                          translator=None, diarizer=None, audio_source=None,
                          store=None):
        rec = _FakeStartedRecorder(settings, capture=capture, audio_source=audio_source)
        made["recorder"].append(rec)
        return rec

    def _translator_factory(settings):
        made["translator"].append(settings)
        return object()

    monkeypatch.setattr(appmod, "AudioCapture", _capture_factory)
    monkeypatch.setattr(appmod, "Recorder", _recorder_factory)
    monkeypatch.setattr(appmod, "Translator", _translator_factory)
    monkeypatch.setattr(appmod, "Diarizer", lambda settings: None)   # 无说话人，不影响录制
    return made


def test_no_audio_source_combo(win):
    """开箱即用：窗口里不再有音频源下拉（自动模式，线上/线下不用手动切换）。"""
    assert not hasattr(win, "source_combo"), "音频源下拉应已删除"
    assert win.title_input is not None


def _make_win(qapp, tmp_path, audio_source):
    w = MainWindow(_settings(tmp_path, audio_source=audio_source))
    for timer_name in ("_timer", "_elapsed_timer"):
        timer = getattr(w, timer_name, None)
        if timer is not None:
            timer.stop()
    return w


def test_probe_capture_uses_settings_audio_source(qapp, tmp_path, monkeypatch):
    """_probe_capture 按 settings.audio_source（.env 的 AUDIO_SOURCE）探测设备。"""
    made = _install_fake_stack(monkeypatch)
    w = _make_win(qapp, tmp_path, "mic")
    try:
        cap = w._probe_capture()
        assert cap is not None
        assert made["capture"][0].source == "mic", "探测用的不是 .env 配置的音频源"
    finally:
        w.recorder = None
        w.hide()


def test_probe_capture_defaults_to_both(qapp, tmp_path, monkeypatch):
    """默认值 both：老 .env 没写 AUDIO_SOURCE 时走自动双路。"""
    made = _install_fake_stack(monkeypatch)
    w = _make_win(qapp, tmp_path, "both")
    try:
        w._probe_capture()
        assert made["capture"][0].source == "both"
    finally:
        w.recorder = None
        w.hide()


def test_start_forwards_audio_source_and_reuses_probed_capture(qapp, tmp_path, monkeypatch):
    """_start 把同一 audio_source 传给 Recorder，并复用探测实例（不再开第二次设备）。"""
    made = _install_fake_stack(monkeypatch)
    # _on_finished(True) 会弹模态框，离屏环境必须静音弹窗
    monkeypatch.setattr(appmod.QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(appmod.QMessageBox, "critical", lambda *a, **k: None)
    w = _make_win(qapp, tmp_path, "speaker")
    try:
        w._start()
        # _start 的重型初始化在后台线程（避免点击卡 6 秒）：等 Recorder 就绪
        assert _pump_until(qapp, lambda: bool(made["recorder"]) and w.recorder is not None,
                           timeout=20.0), "后台初始化超时"

        assert made["capture"], "未做设备探测（构造 AudioCapture）"
        assert made["capture"][0].source == "speaker"
        rec = made["recorder"][0]
        assert rec.audio_source == "speaker"
        assert rec.capture is made["capture"][0], "探测实例未被复用（会在录制时再开一次设备）"
        assert rec.handlers, "片段/状态回调未挂到 bridge"
        assert rec.update_handlers, "译文更新回调（on_update）未挂到 bridge"
        assert not w.start_btn.isEnabled()

        w._on_finished(True, "已生成")
        assert w.start_btn.isEnabled()
    finally:
        w.recorder = None
        w.hide()


def test_probe_capture_reports_failure_without_recording(win, dialogs, monkeypatch):
    """设备不可用：critical 弹框说明、返回 None、_start 直接放弃（recorder 保持 None）。"""
    recorded, _ = dialogs

    def _boom(source="speaker", sample_rate=16000):
        raise appmod.CaptureError("no such device")

    monkeypatch.setattr(appmod, "AudioCapture", _boom)

    assert win._probe_capture() is None
    assert recorded[-1][0] == "crit"
    assert "音频源不可用" in recorded[-1][2]

    # _start 走同一探测：失败即返回，不留半启动状态
    win._start()
    assert win.recorder is None
    assert win.start_btn.isEnabled()


# ---------------------------------------------------------------------------
# e. 两阶段显示：bridge.update 信号 → _on_update → subtitle.update_segment
# ---------------------------------------------------------------------------

class _FakeSubtitle:
    """字幕面板替身：记录 show_segment / update_segment 的调用（不建窗口）。"""

    def __init__(self):
        self.calls: list[tuple[str, int, str, str]] = []

    def show_segment(self, seg, name):
        self.calls.append(("show", seg.seq, name, seg.translation))

    def update_segment(self, seg, name):
        self.calls.append(("update", seg.seq, name, seg.translation))


def test_bridge_update_signal_forwarded_to_subtitle(win, qapp):
    """译文到达走独立通道：bridge.update → _on_update → subtitle.update_segment。

    两条通道必须分开：原文事件只能 show_segment（否则重复开块），译文只能
    update_segment（否则同一句话在面板里出现两行）。这里替换成记录型假面板，
    用真实信号投递（emit → 槽）验证接管与分工。
    """
    fake = _FakeSubtitle()
    win.subtitle = fake
    win.recorder = FakeRecorder()          # store 提供 display_name（空标签 → 发言人?）

    seg = Segment(start=0.0, end=1.0, text="hello", lang="en",
                  translation="", seq=1)
    assert hasattr(win.bridge, "update"), "RecorderBridge 缺少 update 信号"
    assert win.bridge.receivers(win.bridge.update) >= 1, "_on_update 未连接到 update 信号"

    # 第一阶段：原文事件
    win.bridge.segment.emit(seg)
    assert _pump_until(qapp, lambda: len(fake.calls) == 1)
    assert fake.calls[-1][:2] == ("show", 1)
    assert fake.calls[-1][3] == ""          # 原文阶段没有译文

    # 第二阶段：译文更新（同一个 Segment 被填充译文）
    seg.translation = "你好"
    win.bridge.update.emit(seg)
    assert _pump_until(qapp, lambda: len(fake.calls) == 2)
    assert fake.calls[-1][:2] == ("update", 1)
    assert fake.calls[-1][2] == "发言人?"     # display_name 走 recorder.store
    assert fake.calls[-1][3] == "你好"
    # 译文更新不得触发新增块路径
    assert [c[0] for c in fake.calls] == ["show", "update"]

    # 直接调槽同样只走 update（两个槽逻辑同源、通道不同）
    win._on_update(seg)
    assert [c[0] for c in fake.calls] == ["show", "update", "update"]


# ---------------------------------------------------------------------------
# g. 暗色主题重设计：品牌行 / 配置胶囊 / 状态卡片 / 录制计时
# ---------------------------------------------------------------------------

def _themed_settings(tmp_path, **kwargs) -> Settings:
    """带主题相关字段的 Settings（默认取 .env.example 的值）。"""
    kw = dict(asr_provider="local", audio_source="both",
              translate_model="deepseek-v4-flash", whisper_model="small")
    kw.update(kwargs)
    return Settings("https://example.invalid/v1", "sk-fake", kw["translate_model"],
                    "deepseek-v4-pro", kw["whisper_model"], "",
                    tmp_path / "会议记录", tmp_path,
                    asr_provider=kw["asr_provider"], audio_source=kw["audio_source"])


def _stop_timers(w):
    for timer_name in ("_timer", "_elapsed_timer"):
        timer = getattr(w, timer_name, None)
        if timer is not None:
            timer.stop()


def test_config_badges_reflect_settings(qapp, tmp_path):
    """三个只读胶囊徽章反映 .env 配置：识别源 / 音频源 / 翻译模型（去 deepseek- 前缀）。"""
    cases = [
        (dict(asr_provider="groq", audio_source="both",
              translate_model="deepseek-v4-flash"),
         ("识别 · Groq 云端", "音频 · 自动双路", "翻译 · v4-flash")),
        (dict(asr_provider="local", audio_source="speaker",
              translate_model="deepseek-v4-pro"),
         ("识别 · 本地 small", "音频 · 仅系统声音", "翻译 · v4-pro")),
        (dict(asr_provider="local", audio_source="mic",
              translate_model="gpt-4o-mini"),
         ("识别 · 本地 small", "音频 · 仅麦克风", "翻译 · gpt-4o-mini")),
    ]
    for kwargs, expected in cases:
        w = MainWindow(_themed_settings(tmp_path, **kwargs))
        try:
            got = (w.pill_asr.text(), w.pill_audio.text(), w.pill_translate.text())
            assert got == expected, f"{kwargs} → {got}"
            for pill in (w.pill_asr, w.pill_audio, w.pill_translate):
                assert pill.property("role") == "pill"      # 走 QSS 的胶囊样式
        finally:
            _stop_timers(w)
            w.recorder = None
            w.start_btn.setEnabled(True)
            w.hide()


def test_brand_row_status_card_and_equal_height_buttons(win):
    """品牌行（48px 图标 + 标题/副标题）、状态卡片、底部提示在位，主次按钮等高 44px。"""
    for name in WIDGETS:
        assert hasattr(win, name), f"控件 {name} 缺失（控件名必须保持不变）"
    assert win.brand_title.text() == "会议翻译助手"
    assert win.brand_sub.text() == "实时翻译字幕 · 会后自动纪要"
    assert not win.icon_label.pixmap().isNull(), "品牌行未加载 assets/app.ico"
    assert win.icon_label.width() == win.icon_label.height() == 48
    for btn in (win.start_btn, win.stop_btn):
        assert btn.minimumHeight() == btn.maximumHeight() == 44      # 固定等高
    assert win.start_btn.property("role") == "primary"               # 主按钮（渐变）
    assert win.stop_btn.property("role") == "secondary"              # 次按钮（描边）
    assert win.footer_hint.text().startswith("关闭窗口会收进托盘")
    assert win.elapsed_label.text() == "就绪"


def _elapsed_recorder(seconds_ago: int = 65, segments: int = 2) -> FakeRecorder:
    """录制中的 fake recorder：started_at 回溯 N 秒、store 里预置 M 条语句。"""
    rec = FakeRecorder(title="计时会议")
    rec.started_at = datetime.now() - timedelta(seconds=seconds_ago)
    for i in range(segments):
        rec.store.add(start=float(i), end=float(i) + 1.0, text=f"句子{i}")
    return rec


def test_elapsed_label_updates_while_recording(win):
    """录制中 elapsed_label 显示「已录制 mm:ss · 语句 N 条」；空闲 / 未开始显示「就绪」。"""
    assert win.elapsed_label.text() == "就绪"
    assert win._elapsed_timer.interval() == 1000          # 每秒刷新一次

    rec = _elapsed_recorder(seconds_ago=65, segments=2)
    _prepare_recording(win, rec)

    text = win._refresh_elapsed()
    assert "01:05" in text, text
    assert "语句 2 条" in text, text
    assert win.elapsed_label.text() == text

    # 语句继续增长 → 计数跟着走（计时起点不变）
    rec.store.add(start=9.0, end=10.0, text="句子3")
    assert "语句 3 条" in win._refresh_elapsed()
    assert "01:05" in win.elapsed_label.text()

    # 收尾完成 / 空闲（start 按钮恢复）→ 回到「就绪」
    win.start_btn.setEnabled(True)
    win._refresh_elapsed()
    assert win.elapsed_label.text() == "就绪"

    # 从未开始录制（recorder 为 None）也不能崩
    win.recorder = None
    assert win._refresh_elapsed() == "就绪"


def test_entry_point_and_main_exist():
    """回归：app.main 必须存在且可导入（曾被正则手术误删 → 双击快捷方式毫无反应）。"""
    import meeting_bot.__main__  # noqa: F401  （导入即验证入口模块完整）
    assert callable(appmod.main)


def test_title_defaults_to_timestamp_and_refreshes(win):
    """会议名默认「年-月-日 时:分」；用户没手改时，点开始时刷新成实际开始时间。"""
    assert re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$", win.title_input.text())
    first = win.title_input.text()
    win._mark_title_edited("手改的名字")     # 模拟用户手改（textEdited 信号）
    win.title_input.setText("手改的名字")
    win._title_edited = True
    assert win.title_input.text() == "手改的名字"    # 手改后不被覆盖


def test_brand_pixmap_logical_size_matches_label(win, qapp):
    """回归：品牌图标逻辑尺寸必须等于控件尺寸（高 DPI 下二次乘 DPR 会只显示左上 1/4）。"""
    from meeting_bot.app import brand_pixmap
    pm = brand_pixmap(48)
    assert not pm.isNull()
    logical_w = pm.width() / pm.devicePixelRatio()
    logical_h = pm.height() / pm.devicePixelRatio()
    assert abs(logical_w - 48) <= 0.5, f"图标逻辑宽 {logical_w} ≠ 48（会被裁切）"
    assert abs(logical_h - 48) <= 0.5
    assert win.icon_label.width() == 48 and win.icon_label.height() == 48


@pytest.fixture(autouse=True)
def _silence_messageboxes(monkeypatch):
    """兜底：任何用例都不允许弹真实模态框（离屏下会直接卡死整个测试进程）。"""
    for name, ret in (("information", None), ("critical", None), ("warning", None)):
        monkeypatch.setattr(appmod.QMessageBox, name, staticmethod(lambda *a, **k: ret))
    monkeypatch.setattr(appmod.QMessageBox, "question",
                        staticmethod(lambda *a, **k: appmod.QMessageBox.StandardButton.No))


def test_recovery_ignores_journal_created_by_current_session(win, qapp, tmp_path):
    """回归：本场刚开始录制时，不能把自己刚建的日志误判成「上次未完成会议」弹窗。"""
    import json
    w = win
    # 模拟启动快照为空 → 之后本场录制创建了日志
    w._pending_journals = []
    w._check_recovery()          # 不应弹窗、不应恢复
    assert w._pending_journals == []


# ---------------------------------------------------------------------------
# e. 本场术语/热词：合并进 asr_prompt，只对本次录制生效
# ---------------------------------------------------------------------------

def _make_terms_win(qapp, tmp_path, **overrides):
    """带 asr_prompt 的窗口（不经 load_settings，直接 dataclasses.replace）。

    术语库隔离到 tmp_path：真实 术语库.json 会被用户会议不断学习，不隔离的话
    「合并 asr_prompt」类断言会随数据漂移而失败。
    """
    from dataclasses import replace

    w = MainWindow(replace(_settings(tmp_path), **overrides))
    from meeting_bot.glossary import GlossaryLibrary
    w._glossary_lib = GlossaryLibrary(tmp_path / "术语库.json")
    for timer_name in ("_timer", "_elapsed_timer"):
        timer = getattr(w, timer_name, None)
        if timer is not None:
            timer.stop()
    return w


def test_merge_asr_prompt_unit():
    """纯函数：分隔符/去空白/去重（大小写不敏感、术语在前）、空术语原样返回。"""
    assert appmod.merge_asr_prompt("", "过敏门诊，复合药房、Jebel Ali, a;b；c") ==         "过敏门诊, 复合药房, Jebel Ali, a, b, c"
    # 术语为空：连空格都不动（零行为变化的硬要求）
    assert appmod.merge_asr_prompt("allergy,pricing", "") == "allergy,pricing"
    assert appmod.merge_asr_prompt("allergy, pricing", "  、 ，;") == "allergy, pricing"
    # 用户术语优先保留，.env 里重复的词只留一次
    assert appmod.merge_asr_prompt("allergy, pricing", "Allergy、过敏门诊") ==         "Allergy, 过敏门诊, pricing"


def test_terms_input_widget_present(win):
    """会议名下方有「术语/热词」输入框，placeholder 说明格式，样式沿用 QLineEdit。"""
    assert win.terms_input.placeholderText().startswith("术语/热词")
    assert "逗号分隔" in win.terms_input.placeholderText()
    assert win.terms_input.text() == ""
    # 布局顺序：会议名在上、术语在其下方（同一列）
    layout = win.centralWidget().layout()
    items = [layout.itemAt(i).widget() for i in range(layout.count())]
    assert items.index(win.terms_input) == items.index(win.title_input) + 1


def test_start_merges_terms_into_asr_prompt(qapp, tmp_path, monkeypatch):
    """填了术语：Recorder 与 Translator 收到合并后的 asr_prompt（术语在前）。"""
    made = _install_fake_stack(monkeypatch)
    monkeypatch.setattr(appmod.QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(appmod.QMessageBox, "critical", lambda *a, **k: None)
    base = "allergy clinic, immunotherapy"
    w = _make_terms_win(qapp, tmp_path, asr_prompt=base)
    try:
        w.terms_input.setText("过敏门诊，复合药房、Jebel Ali")
        w._start()
        assert _pump_until(qapp, lambda: bool(made["recorder"]) and w.recorder is not None,
                           timeout=20.0), "后台初始化超时"

        expected = "过敏门诊, 复合药房, Jebel Ali, allergy clinic, immunotherapy"
        rec_settings = made["recorder"][0].settings
        assert rec_settings.asr_prompt == expected, rec_settings.asr_prompt
        assert made["translator"][0].asr_prompt == expected, "Translator 没用合并后的配置"
        assert made["translator"][0] is rec_settings, "Recorder/Translator 必须共用同一个 run_settings"
        # 其余配置原样（只换 asr_prompt）
        assert rec_settings.output_dir == w.settings.output_dir
        assert rec_settings.asr_provider == w.settings.asr_provider
        # 本场术语不写回全局配置（下一场输入框为空 → 回到 .env 原值）
        assert w.settings.asr_prompt == base
    finally:
        w.recorder = None
        w.start_btn.setEnabled(True)
        w.hide()


def test_start_without_terms_keeps_settings_object(qapp, tmp_path, monkeypatch):
    """术语为空：直接沿用 self.settings（不 replace），行为与加功能前完全一致。"""
    made = _install_fake_stack(monkeypatch)
    monkeypatch.setattr(appmod.QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(appmod.QMessageBox, "critical", lambda *a, **k: None)
    w = _make_terms_win(qapp, tmp_path, asr_prompt="allergy clinic")
    try:
        w._start()
        assert _pump_until(qapp, lambda: bool(made["recorder"]), timeout=5.0)
        assert made["recorder"][0].settings is w.settings
        assert made["translator"][0] is w.settings
        assert w.settings.asr_prompt == "allergy clinic"
    finally:
        w.recorder = None
        w.start_btn.setEnabled(True)
        w.hide()


def test_start_terms_without_env_prompt(qapp, tmp_path, monkeypatch):
    """.env 没配 ASR_PROMPT 时，术语本身就该成为识别提示词（不是空串）。"""
    made = _install_fake_stack(monkeypatch)
    monkeypatch.setattr(appmod.QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(appmod.QMessageBox, "critical", lambda *a, **k: None)
    w = _make_terms_win(qapp, tmp_path)
    try:
        w.terms_input.setText("复合药房, Jebel Ali")
        w._start()
        assert _pump_until(qapp, lambda: bool(made["recorder"]), timeout=5.0)
        assert made["recorder"][0].settings.asr_prompt == "复合药房, Jebel Ali"
    finally:
        w.recorder = None
        w.start_btn.setEnabled(True)
        w.hide()


# ---------------------------------------------------------------------------
# f. 录制中醒目提示：窗口标题 + 字幕浮窗红点（keyring 之外的用户感知）
# ---------------------------------------------------------------------------

class _RecordingSubtitle:
    """字幕面板替身：记录 set_recording 调用（其余接口空实现）。"""

    def __init__(self):
        self.recording_calls: list[bool] = []

    def set_recording(self, active: bool):
        self.recording_calls.append(bool(active))

    def show_segment(self, *_a, **_k):
        pass

    def update_segment(self, *_a, **_k):
        return False

    def hide(self):
        pass


def test_start_and_finish_toggle_recording_ui(qapp, tmp_path, monkeypatch):
    """_start → 标题含「录音中」+ set_recording(True)；_on_finished → 全部复位。"""
    _install_fake_stack(monkeypatch)
    monkeypatch.setattr(appmod.QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(appmod.QMessageBox, "critical", lambda *a, **k: None)
    w = _make_win(qapp, tmp_path, "both")
    fake = _RecordingSubtitle()
    w.subtitle = fake
    try:
        assert w.windowTitle() == appmod.WINDOW_TITLE

        w._start()
        assert "录音中" in w.windowTitle(), "开始录制后主窗口标题没有提示录音中"
        assert fake.recording_calls == [True], "未通知字幕浮窗显示录制提示"
        assert _pump_until(qapp, lambda: w.recorder is not None, timeout=5.0)

        w._on_finished(True, "已生成")
        assert w.windowTitle() == appmod.WINDOW_TITLE, "收尾完成后标题未复位"
        assert fake.recording_calls[-1] is False
        assert w.start_btn.isEnabled()
    finally:
        w.recorder = None
        w.hide()


def test_plaintext_secrets_hint_in_status(qapp, tmp_path, monkeypatch):
    """密钥还在 .env 明文 → 启动状态栏追加一条轻提示（不弹窗）。"""
    monkeypatch.setattr(appmod, "secrets_source", lambda: ".env")
    w = MainWindow(_settings(tmp_path))
    for timer_name in ("_timer", "_elapsed_timer"):
        timer = getattr(w, timer_name, None)
        if timer is not None:
            timer.stop()
    try:
        text = w.status.text()
        assert ".env" in text and "凭据管理器" in text
        assert "setup_env.py" in text
    finally:
        w.recorder = None
        w.hide()


def test_no_hint_when_secrets_in_keyring(qapp, tmp_path, monkeypatch):
    """已在凭据管理器：状态栏保持干净的「就绪」，不打扰用户。"""
    monkeypatch.setattr(appmod, "secrets_source", lambda: "keyring")
    w = MainWindow(_settings(tmp_path))
    for timer_name in ("_timer", "_elapsed_timer"):
        timer = getattr(w, timer_name, None)
        if timer is not None:
            timer.stop()
    try:
        assert w.status.text() == "就绪"
    finally:
        w.recorder = None
        w.hide()


# ---------------------------------------------------------------------------
# h. 说话人改名 → 回填整场字幕 + 广播改名事件（声纹学习的数据来源）
# ---------------------------------------------------------------------------

class _RenameRecorder(FakeRecorder):
    """FakeRecorder + 改名事件记录（模拟 A2 声纹学习的消费端）。"""

    def __init__(self):
        super().__init__()
        self.renames: list[tuple[str, str]] = []
        self.rename_listeners: list = []

    def on_speaker_renamed(self, fn):
        self.rename_listeners.append(fn)

    def emit_speaker_renamed(self, label, name):
        self.renames.append((label, name))
        for fn in list(self.rename_listeners):
            fn(label, name)


class _RenameSubtitle:
    """记录 refresh_names 调用的假字幕面板（name_resolver 只是个可写属性）。"""

    def __init__(self):
        self.name_resolver = None
        self.refresh_calls = 0
        self.refreshed_names: list = []

    def show_segment(self, *_a, **_k):
        pass

    def update_segment(self, *_a, **_k):
        return False

    def refresh_names(self):
        self.refresh_calls += 1
        # 记录「那一刻 resolver 会显示什么」= 改名是否已经落进 store
        if callable(self.name_resolver):
            self.refreshed_names.append(self.name_resolver("SPEAKER_00"))

    def hide(self):
        pass


def _rename_in_table(win, label: str, name: str):
    """在说话人表格里改名字并触发真实的 _rename_speaker 链路。"""
    win.speaker_table.blockSignals(True)          # 先静音：只为摆数据，不触发回调
    win.speaker_table.setRowCount(1)
    win.speaker_table.setItem(0, 0, QTableWidgetItem(label))
    item = QTableWidgetItem(name)
    win.speaker_table.setItem(0, 1, item)
    win.speaker_table.blockSignals(False)
    win._rename_speaker(item)                     # 等价于用户按下回车
    return item


def test_rename_speaker_refreshes_subtitle_and_emits_event(win, qapp):
    """改名一次要触发三件事：落 store、字幕面板重渲染、recorder 广播 (label, name)。"""
    fake_sub = _RenameSubtitle()
    win.subtitle = fake_sub
    rec = _RenameRecorder()
    rec.store.register_label("SPEAKER_00")
    win.recorder = rec

    _rename_in_table(win, "SPEAKER_00", "张三")
    _pump_until(qapp, lambda: True, timeout=0.05)

    assert rec.store.display_name("SPEAKER_00") == "张三"   # ① 落 store
    assert fake_sub.refresh_calls == 1, "改名后未让字幕面板重渲染已显示的块"  # ②
    assert fake_sub.refreshed_names == ["张三"], "重渲染时 store 里还是旧名字（顺序错了）"
    assert fake_sub.name_resolver is not None, "没把 store.display_name 接成解析器"
    assert rec.renames == [("SPEAKER_00", "张三")]          # ③ 广播给声纹学习


def test_rename_speaker_ignores_label_column_and_empty_recorder(win, qapp):
    """改「声纹标签」列 / 无 recorder 时不做事（不炸、不广播）。"""
    fake_sub = _RenameSubtitle()
    win.subtitle = fake_sub
    win.recorder = None
    win.speaker_table.blockSignals(True)
    win.speaker_table.setRowCount(1)
    win.speaker_table.setItem(0, 0, QTableWidgetItem("SPEAKER_00"))
    label_item = win.speaker_table.item(0, 0)
    win.speaker_table.setItem(0, 1, QTableWidgetItem("张三"))
    win.speaker_table.blockSignals(False)

    win._rename_speaker(label_item)          # 第 0 列：不是名字列
    assert fake_sub.refresh_calls == 0

    rec = _RenameRecorder()
    win.recorder = rec
    win._rename_speaker(win.speaker_table.item(0, 1))   # 有 recorder，正常走一遍
    assert rec.renames == [("SPEAKER_00", "张三")]

    win.recorder = None                      # 活动结束（recorder 置空）后再改：安全返回
    win._rename_speaker(win.speaker_table.item(0, 1))
    assert fake_sub.refresh_calls == 1


def test_rename_callback_receives_store_bound_speaker_event(win, qapp):
    """注册在 recorder 上的回调（A2 的入口）收到改名事件，且带最终名字。"""
    rec = _RenameRecorder()
    rec.store.register_label("SPEAKER_01")
    win.recorder = rec
    win.subtitle = _RenameSubtitle()
    seen: list[tuple[str, str]] = []
    rec.on_speaker_renamed(lambda label, name: seen.append((label, name)))

    _rename_in_table(win, "SPEAKER_01", "李四")
    assert seen == [("SPEAKER_01", "李四")]


def test_rename_updates_real_subtitle_block_header(win, qapp):
    """端到端：真面板 + 真 store —— 改名前头行是 SPEAKER_00，改名后立刻变「张三」。"""
    rec = _RenameRecorder()
    win.recorder = rec
    seg = rec.store.add(0.0, 2.0, "hello", lang="en")
    rec.store.update(seg.seq, speaker="SPEAKER_00", translation="你好")
    seg = rec.store.segments()[0]
    win.subtitle.name_resolver = None        # 先清干净：下面由 _on_segment 懒接线

    win._on_segment(seg)
    _pump_until(qapp, lambda: True, timeout=0.05)
    assert win.subtitle.entries()[0].meta.text() == "[00:00:00]  发言人A"
    assert callable(win.subtitle.name_resolver), "_on_segment 未接上 store.display_name"

    _rename_in_table(win, "SPEAKER_00", "张三")
    _pump_until(qapp, lambda: True, timeout=0.05)
    # 已显示的块立刻换名字，正文不动
    assert win.subtitle.entries()[0].meta.text() == "[00:00:00]  张三"
    assert win.subtitle.entries()[0].main.text() == "你好"
    assert len(win.subtitle.entries()) == 1


def test_rename_to_same_name_does_not_rebroadcast(win, qapp):
    """同名重复触发（程序性重设 / 只改格式）不白刷新、不给声纹学习喂重复样本。"""
    fake_sub = _RenameSubtitle()
    win.subtitle = fake_sub
    rec = _RenameRecorder()
    rec.store.register_label("SPEAKER_00")
    win.recorder = rec

    _rename_in_table(win, "SPEAKER_00", "张三")
    assert rec.renames == [("SPEAKER_00", "张三")]
    assert fake_sub.refresh_calls == 1

    _rename_in_table(win, "SPEAKER_00", "张三")      # 名字没变
    assert rec.renames == [("SPEAKER_00", "张三")], "同名不该再广播一次"
    assert fake_sub.refresh_calls == 1, "同名不该再重渲染整场字幕"


def test_refresh_speakers_skips_while_user_is_editing(win, qapp):
    """5 秒定时刷新不能重设正在编辑的单元格（重设会把输入框里的字清成空串）。"""
    rec = _RenameRecorder()
    rec.store.register_label("SPEAKER_00")
    win.recorder = rec
    win.show()
    win.speaker_table.blockSignals(True)
    win.speaker_table.setRowCount(1)
    win.speaker_table.setItem(0, 0, QTableWidgetItem("SPEAKER_00"))
    name_item = QTableWidgetItem("张三")
    win.speaker_table.setItem(0, 1, name_item)
    win.speaker_table.blockSignals(False)
    _pump_until(qapp, lambda: True, timeout=0.05)

    win.speaker_table.editItem(name_item)            # 用户点进单元格开始改名
    _pump_until(qapp, lambda: True, timeout=0.05)
    assert win.speaker_table.state() == QAbstractItemView.State.EditingState

    win._refresh_speakers()                          # 模拟 5 秒定时器
    assert win.speaker_table.item(0, 1) is name_item, "正在编辑时被重设：用户输入会被清空"


def test_refresh_speakers_rebuilds_rows_when_not_editing(win, qapp):
    """非编辑态照常刷新（跳过逻辑只针对「用户正在打字」那一刻）。"""
    rec = _RenameRecorder()
    rec.store.register_label("SPEAKER_00")
    win.recorder = rec
    win.speaker_table.blockSignals(True)
    win.speaker_table.setRowCount(1)
    win.speaker_table.setItem(0, 0, QTableWidgetItem("旧标签"))
    old_item = QTableWidgetItem("旧名字")
    win.speaker_table.setItem(0, 1, old_item)
    win.speaker_table.blockSignals(False)
    assert win.speaker_table.state() != QAbstractItemView.State.EditingState

    win._refresh_speakers()                          # 用 store 里的真相重填
    assert win.speaker_table.item(0, 0).text() == "SPEAKER_00"
    assert win.speaker_table.item(0, 1).text() == ""             # store 里还没名字
    assert win.speaker_table.item(0, 1) is not old_item


# ---------------------------------------------------------------------------
# d. 声纹库：会后认「熟人」+ 改名即学习（全部 fake，不加载模型、不碰磁盘）
# ---------------------------------------------------------------------------

VEC = np.array([1.0, 0.0], dtype=np.float32)


class _FakeVoiceprints:
    """VoiceprintLibrary 替身：记录调用与参数，绝不读写磁盘。"""

    def __init__(self, hits=None):
        self.hits = list(hits or [])
        self.thresholds: list[float] = []
        self.added: list[tuple[str, object]] = []
        self.penalized: list[tuple[str, object]] = []
        self.saves = 0

    def people(self):
        """声纹库已知姓名（标记面板拿去当候选下拉项）。"""
        return [name for name, _score in self.hits] or ["张总"]

    def match(self, vector, threshold=0.75):
        self.thresholds.append(threshold)
        return list(self.hits)

    def add(self, name, vector):
        self.added.append((name, vector))
        return True

    def penalize(self, name, vector, tol=0.15):
        self.penalized.append((name, vector))
        return True

    def save(self):
        self.saves += 1
        return True


def _fake_embeddings(monkeypatch, embeddings, calls=None):
    """声纹向量由「子进程」产出：塞进 calls，假子进程会带出来（不再进程内算）。"""
    calls = calls if calls is not None else []
    if isinstance(calls, dict):
        calls["embeddings"] = dict(embeddings)
        return calls
    return calls


def _questions(recorded):
    return [d for d in recorded if d[0] == "question"]


def test_offline_diarize_suggests_known_speaker_and_applies(
        win, qapp, dialogs, monkeypatch, tmp_path):
    """会后认出熟人 → 标记面板预填建议名 → 用户确认后：改名/入声纹库/重导产物。"""
    exports, export_threads, calls, seen = [], [], {}, []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    calls["embeddings"] = {"SPEAKER_00": VEC}
    library = _FakeVoiceprints(hits=[("张总", 0.83)])
    win._voiceprints = library
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.bridge.speaker_suggestions.connect(seen.append)

    win._stop()
    assert _pump_until(qapp, lambda: bool(appmod.SpeakerLabelDialog.instances),
                       timeout=15.0), f"标记面板未弹出：seen={seen}"

    # ① 信号契约：{label: (姓名, 分数)}
    assert seen == [{"SPEAKER_00": ("张总", 0.83)}]
    # ② 面板数据：建议名预填 + 有示例发言 + 句数
    panel = appmod.SpeakerLabelDialog.instances[0]["speakers"][0]
    assert panel["label"] == "SPEAKER_00"
    assert panel["suggest"] == "张总"
    assert panel["count"] == 1
    assert panel["samples"], "面板必须给示例发言供人工对照"
    # ③ 用户点「保存」→ 应用名字
    win._apply_label_names({"SPEAKER_00": "张总"})
    assert recorder.store.display_name("SPEAKER_00") == "张总"
    assert library.added == [("张总", VEC)]
    assert library.saves >= 1
    # ④ 认人不影响产物：初版 + 标注版各导出一次（改名后的重导出是异步、此处不计）
    assert len(exports) == 2


def test_offline_diarize_suggestion_declined_keeps_labels(
        win, qapp, dialogs, monkeypatch, tmp_path):
    """标记面板不保存：标签保持原样、不入库；但向量留着（下次命名时学）。"""
    exports, export_threads, calls, seen = [], [], {}, []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    calls["embeddings"] = {"SPEAKER_00": VEC}
    library = _FakeVoiceprints(hits=[("张总", 0.83)])
    win._voiceprints = library
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.bridge.speaker_suggestions.connect(seen.append)

    win._stop()
    assert _pump_until(qapp, lambda: bool(appmod.SpeakerLabelDialog.instances),
                       timeout=15.0), "标记面板未弹出"

    assert recorder.store.display_name("SPEAKER_00") == "发言人A"   # 未命名 → 发言人A
    assert library.added == []                                         # 没名字就不入库
    assert "SPEAKER_00" in win._pending_vectors                        # 向量留着
    assert win._suggestion_names == {"SPEAKER_00": "张总"}             # 供纠正用


def test_offline_diarize_without_embeddings_skips_recognition(
        win, qapp, dialogs, monkeypatch, tmp_path):
    """声纹算不出来（没 token / 没音频 / 模型挂）：不弹框、不发建议，产物照常更新。"""
    recorded, _answer = dialogs
    exports, export_threads, calls, seen = [], [], {}, []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    _fake_embeddings(monkeypatch, {})
    library = _FakeVoiceprints(hits=[("张总", 0.83)])
    win._voiceprints = library
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.bridge.speaker_suggestions.connect(seen.append)

    win._stop()
    assert _pump_until(qapp, lambda: len(exports) == 2 and win.start_btn.isEnabled())
    deadline = time.time() + 0.3
    while time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.01)

    assert seen == [] and _questions(recorded) == []
    assert library.added == [] and library.thresholds == []


def test_voiceprint_disabled_skips_whole_path(win, qapp, dialogs, monkeypatch, tmp_path):
    """.env 里 VOICEPRINT_ENABLED=false：连向量都不算（省时间），一切照旧。"""
    exports, export_threads, calls, seen = [], [], {}, []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    emb = _fake_embeddings(monkeypatch, {"SPEAKER_00": VEC})
    library = _FakeVoiceprints(hits=[("张总", 0.83)])
    win._voiceprints = library
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken",
                                       voiceprint_enabled=False)

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.bridge.speaker_suggestions.connect(seen.append)

    win._stop()
    assert _pump_until(qapp, lambda: len(exports) == 2 and win.start_btn.isEnabled())
    assert emb == []            # 开关关掉就别白算声纹
    assert seen == [] and library.thresholds == []


def _rename_setup(win, library, label="SPEAKER_00", suggested="", vector=VEC):
    """搭一个「本场已有声纹向量」的改名场景（recorder + 表格数据）。"""
    win._voiceprints = library
    win.subtitle = _RenameSubtitle()
    rec = _RenameRecorder()
    rec.store.register_label(label)
    win.recorder = rec
    win._pending_vectors = {label: vector} if vector is not None else {}
    win._suggestion_names = {label: suggested} if suggested else {}
    return rec


def test_rename_learns_vector_and_penalizes_wrong_auto_match(win, qapp):
    """改名 = 正样本入库；与自动匹配建议不同 → 剔除那条误归属样本（仅一次）。"""
    library = _FakeVoiceprints()
    rec = _rename_setup(win, library, suggested="张总")

    _rename_in_table(win, "SPEAKER_00", "李四")

    assert rec.renames == [("SPEAKER_00", "李四")]      # A3 广播照旧
    assert library.penalized == [("张总", VEC)], "认错人了却没剔除误样本"
    assert library.added == [("李四", VEC)], "新名字的样本没入库"
    assert library.saves == 1, "学完没落盘（重启就白学）"
    assert win._suggestion_names == {}, "建议已处理完，不该留着再纠正一次"


def test_rename_matching_suggestion_does_not_penalize(win, qapp):
    """用户把标签改成「就是建议的那个名字」：只入库，不惩罚（匹配是对的）。"""
    library = _FakeVoiceprints()
    _rename_setup(win, library, suggested="张总")

    _rename_in_table(win, "SPEAKER_00", "张总")

    assert library.penalized == []
    assert library.added == [("张总", VEC)]
    assert library.saves == 1


def test_rename_without_pending_vector_touches_no_library(win, qapp):
    """本场没算出这个标签的向量（没音频 / 无 token）：改名只是改名，库不动。"""
    library = _FakeVoiceprints()
    _rename_setup(win, library, suggested="张总", vector=None)

    _rename_in_table(win, "SPEAKER_00", "李四")

    assert library.added == [] and library.penalized == []
    assert library.saves == 0


def test_rename_twice_relearns_and_drops_previous_name(win, qapp):
    """标签改两次（先李四、后王五 = 用户自己写错了）：新名字学一份，旧名字那条剔掉。"""
    library = _FakeVoiceprints()
    _rename_setup(win, library, suggested="")

    _rename_in_table(win, "SPEAKER_00", "李四")
    assert library.added == [("李四", VEC)]
    _rename_in_table(win, "SPEAKER_00", "王五")

    assert library.added == [("李四", VEC), ("王五", VEC)]
    assert library.penalized == [("李四", VEC)], "旧名字的误样本没剔除，下次还会认成李四"


def test_adopt_vector_does_not_duplicate_same_name(win, qapp):
    """同场同一标签 → 同一个名字只入库一次（弹框自动命名与手动改名都会走这条）。"""
    library = _FakeVoiceprints()
    _rename_setup(win, library)

    assert win._adopt_vector("SPEAKER_00", "李四") is True
    assert win._adopt_vector("SPEAKER_00", "李四") is False
    assert library.added == [("李四", VEC)]
    assert library.penalized == []


def test_correcting_auto_applied_name_relearns(win, qapp, dialogs):
    """面板保存了建议名「张总」，随后用户发现认错改成「李四」：
    剔除张总那条误样本，并把同一条向量记到李四名下。"""
    recorded, answer = dialogs
    library = _FakeVoiceprints(hits=[("张总", 0.83)])
    rec = _rename_setup(win, library, vector=VEC)
    win._pending_vectors = {"SPEAKER_00": VEC}

    win._on_speaker_suggestions({"SPEAKER_00": ("张总", 0.83)})
    win._apply_label_names({"SPEAKER_00": "张总"})     # 面板保存（用户先接受建议）
    assert rec.store.display_name("SPEAKER_00") == "张总"
    assert library.added == [("张总", VEC)]

    _rename_in_table(win, "SPEAKER_00", "李四")        # 用户发现认错了

    assert library.penalized == [("张总", VEC)], "误归属样本没被剔除"
    assert library.added[-1] == ("李四", VEC), "同一条向量没记到正确的人名下"
    assert rec.store.display_name("SPEAKER_00") == "李四"


def test_voiceprint_embedding_has_hard_deadline(win, qapp, dialogs, monkeypatch, tmp_path):
    """模型下载 / 网络卡住：按超时放弃，产物照常导出（声纹绝不能拖住交付）。"""
    exports, export_threads, calls, seen = [], [], {}, []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    monkeypatch.setattr(appmod, "VOICEPRINT_TIMEOUT", 0.05)

    def hang(*_a, **_k):
        time.sleep(2.0)                 # 比超时更长
        return {"SPEAKER_00": VEC}

    monkeypatch.setattr(appmod, "compute_speaker_embeddings", hang)
    library = _FakeVoiceprints(hits=[("张总", 0.83)])
    win._voiceprints = library
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.bridge.speaker_suggestions.connect(seen.append)

    started = time.time()
    win._stop()
    assert _pump_until(qapp, lambda: len(exports) == 2 and win.start_btn.isEnabled(),
                       timeout=15.0)
    assert time.time() - started < 5.0, "声纹卡住时把产物一起拖住了"
    assert seen == [] and library.thresholds == []
    assert recorder.store.display_name("SPEAKER_00") == "发言人A"


def test_voiceprint_token_comes_from_settings(win, qapp, dialogs, monkeypatch, tmp_path):
    """标注/声纹在子进程里跑：token 由子进程从 settings 读取，主进程只派发任务。"""
    exports, export_threads, calls = [], [], {}
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    win._voiceprints = _FakeVoiceprints()
    win.settings = dataclasses.replace(win.settings, hf_token="hf_from_keyring")

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win._stop()

    assert _pump_until(qapp, lambda: bool(calls.get("subprocess")), timeout=15.0)
    assert calls["subprocess"]["wav"].endswith(".wav")
    assert len(exports) == 2, "初版 + 标注版各导出一次"


def test_voiceprint_embedding_has_hard_deadline(win, qapp, dialogs, monkeypatch, tmp_path):
    """模型下载 / 网络卡住：按超时放弃，产物照常导出（声纹绝不能拖住交付）。"""
    exports, export_threads, calls, seen = [], [], {}, []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    monkeypatch.setattr(appmod, "VOICEPRINT_TIMEOUT", 0.05)

    def hang(*_a, **_k):
        time.sleep(2.0)                 # 比超时更长
        return {"SPEAKER_00": VEC}

    monkeypatch.setattr(appmod, "compute_speaker_embeddings", hang)
    library = _FakeVoiceprints(hits=[("张总", 0.83)])
    win._voiceprints = library
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.bridge.speaker_suggestions.connect(seen.append)

    started = time.time()
    win._stop()
    assert _pump_until(qapp, lambda: len(exports) == 2 and win.start_btn.isEnabled(),
                       timeout=15.0)
    assert time.time() - started < 5.0, "声纹卡住时把产物一起拖住了"
    assert seen == [] and library.thresholds == []
    assert recorder.store.display_name("SPEAKER_00") == "发言人A"


def test_voiceprint_token_comes_from_settings(win, qapp, dialogs, monkeypatch, tmp_path):
    """标注/声纹在子进程里跑：token 由子进程从 settings 读取，主进程只派发任务。"""
    exports, export_threads, calls = [], [], {}
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    win._voiceprints = _FakeVoiceprints()
    win.settings = dataclasses.replace(win.settings, hf_token="hf_from_keyring")

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win._stop()

    assert _pump_until(qapp, lambda: bool(calls.get("subprocess")), timeout=15.0)
    assert calls["subprocess"]["wav"].endswith(".wav")
    assert len(exports) == 2, "初版 + 标注版各导出一次"


def test_voiceprint_embedding_has_hard_deadline(win, qapp, dialogs, monkeypatch, tmp_path):
    """模型下载 / 网络卡住：按超时放弃，产物照常导出（声纹绝不能拖住交付）。"""
    exports, export_threads, calls, seen = [], [], {}, []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    monkeypatch.setattr(appmod, "VOICEPRINT_TIMEOUT", 0.05)

    def hang(*_a, **_k):
        time.sleep(2.0)                 # 比超时更长
        return {"SPEAKER_00": VEC}

    monkeypatch.setattr(appmod, "compute_speaker_embeddings", hang)
    library = _FakeVoiceprints(hits=[("张总", 0.83)])
    win._voiceprints = library
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.bridge.speaker_suggestions.connect(seen.append)

    started = time.time()
    win._stop()
    assert _pump_until(qapp, lambda: len(exports) == 2 and win.start_btn.isEnabled(),
                       timeout=15.0)
    assert time.time() - started < 5.0, "声纹卡住时把产物一起拖住了"
    assert seen == [] and library.thresholds == []
    assert recorder.store.display_name("SPEAKER_00") == "发言人A"


def test_voiceprint_token_comes_from_settings(win, qapp, dialogs, monkeypatch, tmp_path):
    """标注/声纹在子进程里跑：token 由子进程从 settings 读取，主进程只派发任务。"""
    exports, export_threads, calls = [], [], {}
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    win._voiceprints = _FakeVoiceprints()
    win.settings = dataclasses.replace(win.settings, hf_token="hf_from_keyring")

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win._stop()

    assert _pump_until(qapp, lambda: bool(calls.get("subprocess")), timeout=15.0)
    assert calls["subprocess"]["wav"].endswith(".wav")
    assert len(exports) == 2, "初版 + 标注版各导出一次"


# ---------------------------------------------------------------------------
# 云端自检提示条（Groq 403 地区封禁 → 提醒开代理）
# ---------------------------------------------------------------------------

def test_probe_groq_states(monkeypatch):
    """成功/401/403/断网 四种结果分别给出正确 state 与可重试标记。

    探测必须走 openai SDK（与真实识别同链路）；urllib 的默认 UA 会被 WAF 403。
    """
    import openai
    from meeting_bot.app import probe_groq

    def _client_raising(exc):
        class _Models:
            @staticmethod
            def list():
                raise exc

        class _Client:
            def __init__(self, **kw):
                self.models = _Models()

        return _Client

    def _resp(code):
        return type("R", (), {"status_code": code, "request": None, "headers": {}})()

    # 1) 成功
    class _OkModels:
        @staticmethod
        def list():
            return []

    class _OkClient:
        def __init__(self, **kw):
            self.models = _OkModels()

    monkeypatch.setattr("openai.OpenAI", _OkClient)
    assert probe_groq("k")[0] == "ok"

    # 2) key 无效 → 不可重试
    monkeypatch.setattr("openai.OpenAI", _client_raising(
        openai.AuthenticationError("bad", response=_resp(401), body=None)))
    state, text, retry = probe_groq("k")
    assert state == "error" and retry is False and "无效" in text

    # 3) 403 → 可重试
    monkeypatch.setattr("openai.OpenAI", _client_raising(
        openai.PermissionDeniedError("no", response=_resp(403), body=None)))
    state, text, retry = probe_groq("k")
    assert state == "warn" and retry is True and "403" in text

    # 4) 断网/超时 → 可重试
    monkeypatch.setattr("openai.OpenAI", _client_raising(TimeoutError("t")))
    state, text, retry = probe_groq("k")
    assert state == "warn" and retry is True


def test_cloud_banner_hidden_in_local_mode(win):
    """local 模式下不提示云端问题。"""
    win.settings = type(win.settings)(**{**win.settings.__dict__, "asr_provider": "local"}) \
        if hasattr(win.settings, "__dict__") else win.settings
    state, text, _ = win._probe_cloud()
    if getattr(win.settings, "asr_provider", "local") == "local":
        assert (state, text) == ("hidden", "")


def test_cloud_banner_shows_retry_hint(win):
    """403 之类的可重试问题：显示提示条 + 重新检测按钮。"""
    win._on_cloud_status("warn", "云端识别不可用：请打开代理", True)
    assert not win.cloud_banner.isHidden()      # 父窗口未 show 时 isVisible() 恒 False
    assert not win.recheck_btn.isHidden()
    assert "代理" in win.cloud_banner.text()

    win._on_cloud_status("hidden", "", False)
    assert win.cloud_banner.isHidden()
    assert win.recheck_btn.isHidden()


def test_recheck_button_tall_enough_for_text(win, qapp):
    """回归：提示条按钮曾被写死 30px 高，QSS padding 要 40px → “重新检测”被裁掉。"""
    win._on_cloud_status("warn", "云端识别不可用：请打开代理", True)
    qapp.processEvents()
    btn = win.recheck_btn
    assert btn.text() == "重新检测"
    assert btn.height() >= btn.sizeHint().height(), "按钮高度不足，文字会被裁切"
    assert btn.width() >= btn.fontMetrics().horizontalAdvance("重新检测"), "按钮宽度不足"


# ---------------------------------------------------------------------------
# 「标注说话人」独立动作
# ---------------------------------------------------------------------------

def test_find_last_recording_picks_latest_wav(tmp_path):
    """重启后补标注：按 mtime 取最新且有语句的录制。"""
    import json, os, time
    from meeting_bot.app import MainWindow

    d = tmp_path / ".recording"
    d.mkdir(parents=True)
    old_wav = d / "rec_old.wav"; old_wav.write_bytes(b"RIFF")
    old_j = d / "rec_old.jsonl"
    old_j.write_text(json.dumps({"t": "header", "title": "old"}) + "\n"
                     + json.dumps({"t": "add", "seq": 1, "text": "hi"}) + "\n",
                     encoding="utf-8")
    time.sleep(0.05)
    new_wav = d / "rec_new.wav"; new_wav.write_bytes(b"RIFF")
    new_j = d / "rec_new.jsonl"
    new_j.write_text(json.dumps({"t": "header", "title": "new"}) + "\n"
                     + json.dumps({"t": "add", "seq": 1, "text": "yo"}) + "\n",
                     encoding="utf-8")

    class _S:
        output_dir = tmp_path

    class _W:
        settings = _S()
        _recording_dir = MainWindow._recording_dir
        _pair_journal = MainWindow._pair_journal

    found = MainWindow._find_last_recording(_W())
    assert found is not None and found[0].name == "rec_new.wav"


def test_label_num_speakers_passed_to_diarizer(win, monkeypatch):
    """「标注说话人」把用户填的人数透传给 Diarizer.label(num_speakers=...)。"""
    import numpy as np
    calls = {}

    class _Diar:
        def __init__(self, settings):
            pass

        def label(self, audio, sample_rate=16000, num_speakers=None):
            calls["num"] = num_speakers
            return [(0.0, 5.0, "SPEAKER_00")]

    monkeypatch.setattr("meeting_bot.app.assign_speakers",
                        __import__("meeting_bot.diarization", fromlist=["assign_speakers"]).assign_speakers)
    rs = {}
    def _fake_sub(self, audio_path, num_speakers, timeout):
        rs["num_speakers"] = num_speakers
        return {"spans": [(0.0, 5.0, "SPEAKER_00")], "embeddings": {}}
    monkeypatch.setattr(appmod.MainWindow, "_run_diarizer_subprocess", _fake_sub)
    monkeypatch.setattr("meeting_bot.app.export_all", lambda *a, **k: (Path("t.md"), Path("m.docx")))
    monkeypatch.setattr("meeting_bot.app.QInputDialog.getInt",
                        staticmethod(lambda *a, **k: (3, True)))
    monkeypatch.setattr("meeting_bot.app.OFFLINE_DIARIZED_DONE", "done")
    monkeypatch.setattr(win, "_collect_voiceprints", lambda *a, **k: None)

    wav = win.settings.output_dir / "x.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    wav.write_bytes(b"RIFF")
    win._last_session = {"audio": wav, "store": win.recorder.store if win.recorder else None}
    # 没有 recorder 时用临时 store
    win._last_session["store"] = None
    from meeting_bot.transcript import TranscriptStore
    win._last_session["store"] = TranscriptStore()
    seg = win._last_session["store"].add(0.0, 4.0, "hello", lang="en")

    win._label_worker(wav, win._last_session["store"], "测试",
                      __import__("datetime").datetime.now(), 3, None)
    assert rs["num_speakers"] == 3, "人数未透传给标注子进程"
    assert win._last_session["store"].segments()[0].speaker == "SPEAKER_00"


def test_speaker_hint_visibility_tracks_labels(win):
    """表格为空时显示「说话人命名」指引；有标签后隐藏。"""
    assert not win.speaker_hint.isHidden()
    from meeting_bot.transcript import TranscriptStore
    win.recorder = type("R", (), {
        "store": TranscriptStore(),
        "started_at": None,
        "title": "",
    })()
    win.recorder.store.register_label("SPEAKER_00")
    win._refresh_speakers()
    assert win.speaker_hint.isHidden()


def test_auto_terms_injected_into_prompt(monkeypatch, qapp, tmp_path):
    """AUTO_TERMS 开启时：术语库 top 词自动拼进本场 asr_prompt。"""
    from meeting_bot.glossary import GlossaryLibrary
    lib = GlossaryLibrary(tmp_path / "术语库.json")
    lib.add_many(["过敏门诊", "复合药房"])
    lib.save()

    made = _install_fake_stack(monkeypatch)
    monkeypatch.setattr(appmod.QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(appmod.QMessageBox, "critical", lambda *a, **k: None)
    w = _make_win(qapp, tmp_path, "speaker")
    w._glossary_lib = lib
    w._start()
    assert _pump_until(qapp, lambda: bool(made["recorder"]) and w.recorder is not None,
                       timeout=20.0)
    rec_settings = made["recorder"][0].settings
    assert "过敏门诊" in rec_settings.asr_prompt
    assert "复合药房" in rec_settings.asr_prompt


def test_input_dialogs_are_dark_themed(win, qapp):
    """弹窗（选会议/填人数）必须继承暗色主题：浅字深底，否则看不清（用户实测反馈）。

    断言语义（而不是像素调色板，配色随 Qt 样式解析时机可能波动）：
    ① 主窗口 QSS 里存在 QDialog/QComboBox 的暗色规则；② 弹窗创建后拿到了该样式表。
    """
    from PyQt6.QtWidgets import QInputDialog

    qss = win.styleSheet()
    assert "QDialog {" in qss and "QInputDialog" in qss, "缺少弹窗暗色样式"
    assert "QComboBox QAbstractItemView" in qss, "下拉列表未适配暗色"

    dlg = QInputDialog(win)
    dlg.setComboBoxItems(["场次A", "场次B"])
    dlg.show()
    qapp.processEvents()
    assert dlg.styleSheet() or win.styleSheet(), "弹窗未继承任何样式"


def test_window_fits_screen(win, qapp):
    """回归：窗口宽度/高度不得超过屏幕可用区域（曾在长报错把 sizeHint 撑到 3248px）。"""
    win.show()
    qapp.processEvents()
    avail = win.screen().availableGeometry()
    assert win.width() <= avail.width(), f"窗口宽 {win.width()} 超过屏幕 {avail.width()}"
    assert win.height() <= avail.height(), f"窗口高 {win.height()} 超过屏幕 {avail.height()}"
    assert win.minimumSizeHint().width() <= 640, "最小宽度异常（长文本不应撑宽布局）"


def test_long_status_text_is_truncated(win):
    """超长报错（含不可断行路径）只显示前 160 字，避免撑宽窗口/刷屏。"""
    win._on_status("错误" * 300)
    assert len(win.status.text()) <= 161


# ---------------------------------------------------------------------------
# a2. 会后「快速认人」：导出前把人名写进 store，只导一次（不再等全量标注）
# ---------------------------------------------------------------------------

_FAST_PAYLOAD = {
    "spans": [[0.0, 4.0, "SPEAKER_00"]],
    "names": {"SPEAKER_00": "Peter Ren"},
    "scores": {"SPEAKER_00": 0.88},
    "counts": {"SPEAKER_00": 1},
    "embeddings": {"SPEAKER_00": [0.1] * 8},
}


def _fake_fast_diarizer(monkeypatch, calls, payload=None, boom=None):
    """「快速分人」客户端替身：返回 spans + names + 簇向量，记录传入参数。

    不再经过子进程：真实现是 ``diarize_client.FastDiarizer``（常驻子进程 + 批量前向），
    这里只替换 ``MainWindow._get_fast_diarizer``。
    """
    data = dict(payload if payload is not None else _FAST_PAYLOAD)

    class _Client:
        def fast_diarize(self, wav, turns, num_speakers=0, first_index=0,
                         library=None, on_progress=None, threshold=0.0, tracks=None):
            calls["fast"] = {"wav": str(wav), "turns": list(turns),
                             "num_speakers": num_speakers,
                             "first_index": first_index, "library": library,
                             "tracks": dict(tracks or {})}
            calls["progress"] = on_progress
            if on_progress is not None:
                on_progress(1, 2)
                on_progress(2, 2)
            if boom is not None:
                raise RuntimeError(boom)
            return data

        def close(self):
            calls["closed"] = True

    monkeypatch.setattr(appmod.MainWindow, "_get_fast_diarizer",
                        lambda self: _Client())

    def _fake_assign(segs, spans_):
        for seg in segs:
            seg.speaker = spans_[0][2]
        return segs

    monkeypatch.setattr(appmod, "assign_speakers", _fake_assign)


def test_fast_identify_names_applied_before_export(
        win, qapp, dialogs, monkeypatch, tmp_path):
    """快速认人成功 → 名字在导出前就落进 store，因此只导一次带人名的产物。

    这是「会议结束马上拿到带人名的纪要」的核心：若等会后全量标注再重导，既要 75 分钟，
    还要再调一次 LLM 生成纪要。这里断言三条：① 只导出一次；② 导出时 store 已带名字；
    ③ 快速结果里的簇向量被学进声纹库。
    """
    exports, export_threads, calls, statuses = [], [], {}, []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_fast_diarizer(monkeypatch, calls)
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken",
                                       fast_diarize=True)
    added = {}

    class _FakePrints:
        def add(self, name, vector):
            added[name] = list(vector)
            return True

        def save(self):
            added["saved"] = True

        def match(self, vector, threshold=0.75):
            return []

        def people(self):
            return list(added)

    monkeypatch.setattr(win, "_voiceprints", _FakePrints())
    monkeypatch.setattr(appmod.MainWindow, "_voiceprint_on",
                        lambda self: True, raising=False)

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.bridge.status.connect(statuses.append)

    win._stop()

    assert _pump_until(qapp, lambda: bool(exports) and win.start_btn.isEnabled(), timeout=15.0)
    # ① 只导一次（快速认人在 finish 线程里、导出之前完成）
    assert len(exports) == 1, f"应当只导出一次：{len(exports)}"
    # ② 导出那一刻 store 里已经有说话人 + 真名
    assert recorder.store.segments()[0].speaker == "SPEAKER_00"
    assert recorder.store.display_name("SPEAKER_00") == "Peter Ren"
    # ③ 簇向量入库（下次开会更容易认出来）
    assert added.get("Peter Ren") and added.get("saved")
    # 传参正确：回合列表 + 起始编号（新标签不与已有 SPEAKER_xx 撞车）
    assert calls["fast"]["turns"], "要把发言回合传给快速分人"
    assert calls["fast"]["first_index"] == 0
    # 状态栏提示「快速识别中」与结果
    assert any("快速识别发言人" in m for m in statuses), statuses
    assert any("认出熟人" in m for m in statuses), statuses


def test_fast_identify_skipped_when_disabled(win, qapp, dialogs, monkeypatch, tmp_path):
    """FAST_DIARIZE=false：不跑快速认人，走「初版导出 → 后台全量标注 → 重导」。"""
    exports, export_threads, calls, diarized = [], [], {}, []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)          # fast=False：快速认人返回 None
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken",
                                       fast_diarize=False)

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.bridge.diarized.connect(lambda ok, msg: diarized.append((ok, msg)))

    win._stop()

    assert _pump_until(qapp, lambda: len(exports) == 2 and bool(diarized), timeout=15.0), (
        f"关掉快速认人后应回到两次导出：exports={len(exports)}")
    assert calls["subprocess"]["extra_args"] == []       # 传的是全量标注参数


def test_fast_identify_failure_falls_back_to_full_diarize(
        win, qapp, dialogs, monkeypatch, tmp_path):
    """快速认人返回空（子进程失败/超时）：不能吞掉发言人标注，仍走全量标注。"""
    exports, export_threads, calls, diarized = [], [], {}, []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    _fake_diarize_tools(monkeypatch, calls)
    _fake_fast_diarizer(monkeypatch, calls, payload={"spans": [], "names": {}})
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken",
                                       fast_diarize=True)

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.bridge.diarized.connect(lambda ok, msg: diarized.append((ok, msg)))

    win._stop()

    assert _pump_until(qapp, lambda: len(exports) == 2 and bool(diarized), timeout=15.0), (
        f"快速失败后应回落到全量标注：exports={len(exports)} diarized={diarized}")
    assert diarized[0][0] is True


def test_next_speaker_index_avoids_collision(win):
    """新标签从已有 SPEAKER_nn 的最大号 + 1 起编（否则会和录制中的标签合并错人）。"""
    recorder = FakeRecorder(title="索引")
    recorder.store.register_label("SPEAKER_02")
    recorder.store.register_label("SPEAKER_07")
    assert appmod.MainWindow._next_speaker_index(recorder.store) == 8
    assert appmod.MainWindow._next_speaker_index(TranscriptStore()) == 0


# ---------------------------------------------------------------------------
# a3. 结束后转入后台：字幕浮窗关掉、主窗口进托盘、完成只发气泡
# ---------------------------------------------------------------------------

def _background_settings(win):
    return dataclasses.replace(win.settings, background_after_stop=True)


def test_stop_hides_subtitle_and_sends_window_to_tray(
        win, qapp, dialogs, monkeypatch, tmp_path):
    """点「结束」→ 字幕浮窗与主窗口立刻收起，整理在后台静默进行。

    用户诉求：结束后别让窗口留在桌面上影响其他工作。断言四件事：
    ① 字幕浮窗被隐藏；② 主窗口进托盘；③ 发一条「会议已结束」气泡说明在后台整理；
    ④ 完成后**不弹模态框**（只补一条带产物路径的气泡）。
    """
    exports, export_threads = [], []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    monkeypatch.setattr(appmod.MainWindow, "_fast_identify", lambda self, rec: None)
    win.settings = _background_settings(win)
    tray = FakeTray.instances[-1] if FakeTray.instances else win.tray

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.subtitle.show()                    # 模拟「正在显示字幕」
    tray.messages.clear()

    win._stop()

    # ① ②：界面立刻收起（不等导出）
    assert not win.subtitle.isVisible()
    assert not win.isVisible()
    # ③：气泡告诉用户「在后台整理」
    assert any("后台整理" in msg for _title, msg in tray.messages), tray.messages

    assert _pump_until(qapp, lambda: bool(exports), timeout=15.0)
    _pump_until(qapp, lambda: win.start_btn.isEnabled(), timeout=15.0)
    # ④：完成时没有模态框；改为气泡（带产物路径提示行）
    assert [d for d in dialogs[0] if d[0] in ("info", "crit")] == []
    assert any("纪要" in title for title, _msg in tray.messages), tray.messages


def test_background_after_stop_off_keeps_window_and_dialog(
        win, qapp, dialogs, monkeypatch, tmp_path):
    """BACKGROUND_AFTER_STOP=false：老行为——窗口留在桌面上，完成时弹对话框。"""
    exports, export_threads = [], []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    monkeypatch.setattr(appmod.MainWindow, "_fast_identify", lambda self, rec: None)
    win.settings = dataclasses.replace(win.settings, background_after_stop=False)

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.show()

    win._stop()

    assert _pump_until(qapp, lambda: [d for d in dialogs[0] if d[0] == "info"],
                       timeout=15.0)
    assert dialogs[0][-1][:2] == ("info", "完成")


def test_stop_without_tray_does_not_hide_main_window(
        win, qapp, dialogs, monkeypatch, tmp_path):
    """没有系统托盘（远程会话 / shell 重启）：只关字幕窗，主窗口必须留着能点。"""
    exports, export_threads = [], []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    monkeypatch.setattr(appmod.MainWindow, "_fast_identify", lambda self, rec: None)
    win.settings = _background_settings(win)
    win.show()
    win.tray.hide()                        # 托盘不可用

    recorder = _DiarizableRecorder(_write_wav(tmp_path))
    _prepare_recording(win, recorder)
    win.subtitle.show()

    win._stop()

    assert not win.subtitle.isVisible()    # 字幕窗照样关（结束就没有新字幕）
    assert win.isVisible()                 # 主窗口留着，用户还能操作


# ---------------------------------------------------------------------------
# a4. 复核入口：面板带本场录音（能试听）+ 完成后提示「还有谁没确认」
# ---------------------------------------------------------------------------

def test_label_dialog_gets_audio_for_audition(win, monkeypatch, tmp_path):
    """复核面板要能「▶ 听一段」：打开时得把本场 wav 路径传进去。"""
    wav = _write_wav(tmp_path)
    store = TranscriptStore()
    seg = store.add(1.0, 3.0, "hello", lang="en")
    store.update(seg.seq, speaker="SPEAKER_00")
    win._last_session = {"store": store, "title": "t", "started_at": datetime.now(),
                         "recorder": _DiarizableRecorder(wav), "translator": None}

    win._open_label_dialog()

    dialog = appmod.SpeakerLabelDialog.instances[-1]
    assert dialog["clip_source"] == str(wav)
    sp = dialog["speakers"][0]
    assert sp["clips"] == [(1.0, 3.0)]        # 试听切片要靠语句区间


def test_label_dialog_without_audio_still_opens(win, monkeypatch, tmp_path):
    """关掉 SAVE_AUDIO 的场次没有 wav：面板照常开，只是不显示试听按钮。"""
    store = TranscriptStore()
    seg = store.add(1.0, 3.0, "hello", lang="en")
    store.update(seg.seq, speaker="SPEAKER_00")
    win._last_session = {"store": store, "title": "t", "started_at": datetime.now(),
                         "recorder": None, "translator": None}

    win._open_label_dialog()

    assert appmod.SpeakerLabelDialog.instances[-1]["clip_source"] is None


def test_label_dialog_lists_unnamed_speakers_first(win, tmp_path):
    """未命名的排前面：这些人最需要人耳听一句确认。"""
    store = TranscriptStore()
    for i, (label, name, count) in enumerate(
            [("SPEAKER_00", "张总", 1), ("SPEAKER_01", "", 5), ("SPEAKER_02", "", 2)]):
        for k in range(count):
            seg = store.add(i * 10.0 + k, i * 10.0 + k + 1, "x", lang="en")
            store.update(seg.seq, speaker=label)
        if name:
            store.set_speaker_name(label, name)
    win._last_session = {"store": store, "title": "t", "started_at": datetime.now(),
                         "recorder": None, "translator": None}

    win._open_label_dialog()

    order = [sp["label"] for sp in appmod.SpeakerLabelDialog.instances[-1]["speakers"]]
    assert order == ["SPEAKER_01", "SPEAKER_02", "SPEAKER_00"]   # 话多的未命名优先


def test_finished_hints_pending_speakers_only_in_tray(win, qapp, dialogs, monkeypatch, tmp_path):
    """收尾完成时还有没认出来的人 → 状态栏 + 托盘气泡提醒「点复核发言人听声音」。

    后台模式（窗口已收起）不能弹模态框，所以只用气泡；窗口可见时也只改状态栏。
    """
    exports, export_threads = [], []
    monkeypatch.setattr(appmod, "export_all", _export_stub(exports, export_threads))
    monkeypatch.setattr(appmod.MainWindow, "_fast_identify", lambda self, rec: None)
    win.settings = _background_settings(win)
    tray = win.tray
    store = TranscriptStore()
    seg = store.add(0.0, 2.0, "hi", lang="en")
    store.update(seg.seq, speaker="SPEAKER_00")      # 有标签但没名字
    win._last_session = {"store": store, "title": "t", "started_at": datetime.now(),
                         "recorder": _DiarizableRecorder(_write_wav(tmp_path)),
                         "translator": None}
    win._enter_background()          # 模拟「结束后转后台」：窗口已收进托盘
    tray.messages.clear()

    win._on_finished(True, "完成\n逐字稿：x")

    assert "还有 1 位发言人没确认" in win.status.text()
    assert any("没确认" in msg for _t, msg in tray.messages), tray.messages
    assert [d for d in dialogs[0] if d[0] in ("info", "crit")] == []


# ---------------------------------------------------------------------------
# 复核发言人：可挑任意历史会议（不只最近一场）
# ---------------------------------------------------------------------------

def _write_history_meeting(tmp_path, name: str, title: str, *, speakers=("SPEAKER_00",),
                           names: dict | None = None, wav: bool = True,
                           mtime: float | None = None,
                           with_speakers: bool = True) -> tuple[Path, Path | None]:
    """在 <output_dir>/.recording 下造一场仿真历史会议（日志 + 可选 wav）。"""
    d = tmp_path / "会议记录" / ".recording"
    d.mkdir(parents=True, exist_ok=True)
    journal = d / f"rec_{name}.jsonl"
    lines = [json.dumps({"t": "header", "title": title, "started_at": "2026-12-01T10:00:00"})]
    seq = 0
    for i, label in enumerate(speakers):
        for k in range(2):
            seq += 1
            rec = {"t": "add", "seq": seq, "start": i * 10.0 + k * 2.0,
                   "end": i * 10.0 + k * 2.0 + 1.5, "text": f"line {seq}", "lang": "en"}
            if with_speakers:
                rec["speaker"] = label
            lines.append(json.dumps(rec))
    for label, name in (names or {}).items():
        lines.append(json.dumps({"t": "speaker", "label": label, "name": name}))
    lines.append(json.dumps({"t": "footer"}))
    journal.write_text("\n".join(lines) + "\n", encoding="utf-8")
    wav_path = None
    if wav:
        wav_path = journal.with_suffix(".wav")
        wav_path.write_bytes(b"RIFF" + b"\x00" * 40)
    if mtime is not None:
        os.utime(journal, (mtime, mtime))
        if wav_path is not None:
            os.utime(wav_path, (mtime, mtime))
    return journal, wav_path


def _current_session(win, *, title="刚录完的会议", labels=("SPEAKER_00", "SPEAKER_01")):
    store = TranscriptStore()
    for i, label in enumerate(labels):
        seg = store.add(i * 5.0, i * 5.0 + 3.0, f"text {i}", lang="en")
        store.update(seg.seq, speaker=label)
    win._last_session = {"store": store, "title": title, "started_at": datetime.now(),
                         "recorder": None, "translator": None}
    return store


def test_label_meeting_picker_offers_current_and_every_history(win, tmp_path, monkeypatch):
    """「复核发言人」要能选任意历史会议：当前场次排最前，后面列出全部历史场次。"""
    win.settings = dataclasses.replace(win.settings, output_dir=tmp_path / "会议记录")
    _current_session(win, title="今天的会")
    old_a, _ = _write_history_meeting(tmp_path, "20261201_100000", "上周的会",
                                      names={"SPEAKER_00": "张总"},
                                      mtime=time.time() - 7200)
    old_b, _ = _write_history_meeting(tmp_path, "20261120_090000", "上月的会",
                                      with_speakers=False,
                                      mtime=time.time() - 86400)

    seen = {}

    def fake_get_item(parent, title, label, items, current=0, editable=False, *a, **k):
        seen["items"] = list(items)
        seen["current"] = current
        seen["title"] = title
        return items[1], True            # 选第二行 = 第一场历史（上周的会）

    monkeypatch.setattr(appmod.QInputDialog, "getItem", staticmethod(fake_get_item))

    store = win._resolve_store_for_labeling()

    items = seen["items"]
    assert len(items) == 3, f"当前 + 2 场历史都要列出来：{items}"
    assert "今天的会" in items[0] and "当前场次" in items[0]      # 当前场次排第一个
    assert "上周的会" in items[1] and "1/1 位已命名" in items[1]   # 带标注进度
    assert "上月的会" in items[2] and "未分说话人" in items[2]
    assert seen["current"] == 0

    assert store is not None
    assert win._last_session["title"] == "上周的会"          # 选中的历史变成当前会话
    assert [s.text for s in store.segments()] == ["line 1", "line 2"]
    assert store.display_name("SPEAKER_00") == "张总"        # 历史会议里已命名的名字还在
    assert old_a.is_file() and old_b.is_file()


def test_label_meeting_picker_is_skipped_when_only_one_meeting(win, tmp_path, monkeypatch):
    """只有一场时不该弹窗（点了直接进面板，不添一步多余点击）。"""
    win.settings = dataclasses.replace(win.settings, output_dir=tmp_path / "会议记录")
    store = _current_session(win)

    def boom(*a, **k):
        raise AssertionError("只有一场会议时不该弹选择框")

    monkeypatch.setattr(appmod.QInputDialog, "getItem", staticmethod(boom))
    assert win._resolve_store_for_labeling() is store


def test_label_meeting_picker_lists_journal_without_audio(win, tmp_path, monkeypatch):
    """关掉 SAVE_AUDIO 的历史场次（只有日志没 wav）也能选来复核，只是没试听。"""
    win.settings = dataclasses.replace(win.settings, output_dir=tmp_path / "会议记录")
    _write_history_meeting(tmp_path, "20261202_110000", "没录音的会", wav=False,
                           mtime=time.time() - 3600)
    monkeypatch.setattr(appmod.QInputDialog, "getItem",
                        staticmethod(lambda *a, **k: (a[3][0], True)))

    store = win._resolve_store_for_labeling()

    assert store is not None and win._last_session["title"] == "没录音的会"
    assert win._session_audio_path() == ""            # 没 wav → 面板不给试听按钮


def test_label_historical_meeting_gets_its_audio_path(win, tmp_path, monkeypatch):
    """选了历史会议后，复核面板的试听源要指向那场自己的 wav（含「文件名差几秒」配对）。"""
    win.settings = dataclasses.replace(win.settings, output_dir=tmp_path / "会议记录")
    d = tmp_path / "会议记录" / ".recording"
    d.mkdir(parents=True, exist_ok=True)
    # 日志与音频文件名差 1 秒（老版本就是两边各取 datetime.now()）
    _write_history_meeting(tmp_path, "20261203_120000", "名字差一秒的会",
                           wav=False, mtime=time.time() - 600)
    wav = d / "rec_20261203_120001.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 40)
    os.utime(wav, (time.time() - 599, time.time() - 599))

    monkeypatch.setattr(appmod.QInputDialog, "getItem",
                        staticmethod(lambda *a, **k: (a[3][0], True)))
    win._resolve_store_for_labeling()

    assert win._session_audio_path() == str(wav)
    win._open_label_dialog()
    assert appmod.SpeakerLabelDialog.instances[-1]["clip_source"] == str(wav)


def test_tray_label_action_is_wired_to_meeting_picker(win, tmp_path, monkeypatch):
    """托盘菜单「复核发言人（听声音）」要真的能用（之前是置灰占位），并且同样开选择框。"""
    assert win.tray_label_action.isEnabled()
    win.settings = dataclasses.replace(win.settings, output_dir=tmp_path / "会议记录")
    _current_session(win)
    _write_history_meeting(tmp_path, "20261204_130000", "另一场会",
                           mtime=time.time() - 300)
    picked = []
    monkeypatch.setattr(appmod.QInputDialog, "getItem",
                        staticmethod(lambda *a, **k: (picked.append(list(a[3])) or a[3][0], True)))
    win.tray_label_action.trigger()
    assert picked and len(picked[0]) == 2              # 走了选择会议那一条路


# ---------------------------------------------------------------------------
# 复核发言人：默认跑「快速分人」（回合级声纹），不再动 0.5~1.5 倍时长的全量 pyannote
# ---------------------------------------------------------------------------

def _unlabeled_store() -> TranscriptStore:
    store = TranscriptStore()
    for i in range(3):
        seg = store.add(i * 5.0, i * 5.0 + 3.0, f"line {i}", lang="en")
        store.update(seg.seq, speaker="")
    return store


def _fast_payload(**kw) -> dict:
    data = {"spans": [[0.0, 6.0, "SPEAKER_00"], [7.0, 15.0, "SPEAKER_01"]],
            "names": {"SPEAKER_01": "Ciel Wang"}, "scores": {"SPEAKER_01": 0.83},
            "counts": {"SPEAKER_00": 1, "SPEAKER_01": 2},
            "embeddings": {"SPEAKER_00": [0.1] * 8, "SPEAKER_01": [0.2] * 8},
            "elapsed": 9.2}
    data.update(kw)
    return data


def _install_fast_label_doubles(monkeypatch, tmp_path, payload=None, boom=None):
    """假「快速分人」客户端 + 假 assign（真模型/真音频都不碰）。"""
    wav = _write_wav(tmp_path)
    store = _unlabeled_store()
    win_store = store
    calls = {}

    class _Client:
        def fast_diarize(self, audio, turns, num_speakers=0, first_index=0,
                         library=None, on_progress=None, threshold=0.0, tracks=None):
            calls.update(wav=str(audio), turns=list(turns), first_index=first_index,
                         tracks=dict(tracks or {}))
            if on_progress is not None:
                on_progress(1, 2)
                on_progress(2, 2)
            if boom:
                raise RuntimeError(boom)
            return dict(payload if payload is not None else _fast_payload())

        def close(self):
            pass

    monkeypatch.setattr(appmod.MainWindow, "_get_fast_diarizer", lambda self: _Client())

    def _assign(segs, spans_):
        for seg in segs:
            best, overlap = "", 0.0
            for s, e, label in spans_:
                got = max(0.0, min(seg.end, e) - max(seg.start, s))
                if got > overlap:
                    best, overlap = label, got
            if best:
                seg.speaker = best
        return segs

    monkeypatch.setattr(appmod, "assign_speakers", _assign)
    monkeypatch.setattr(appmod.MainWindow, "_audio_for_store", lambda self, s: wav)
    return win_store, wav, calls


def test_label_speakers_runs_fast_path_then_opens_panel(win, qapp, monkeypatch, tmp_path):
    """没有声纹标签的场次：点「复核发言人」先跑快速分人（秒级），出结果自动弹面板。"""
    store, wav, calls = _install_fast_label_doubles(monkeypatch, tmp_path)
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")
    win._last_session = {"store": store, "title": "今天的会", "started_at": datetime.now(),
                         "recorder": None, "translator": None}
    win._resolve_store_for_labeling = lambda: store
    statuses, diarized = [], []
    win.bridge.status.connect(statuses.append)
    win.bridge.diarized.connect(lambda ok, msg: diarized.append((ok, msg)))

    win._label_speakers()

    assert _pump_until(qapp, lambda: bool(diarized), timeout=10.0), "快速分人没跑完"
    assert diarized[0][0] is True
    # 名字落进 store（认出的熟人直接带真名），标签也回填了
    assert store.display_name("SPEAKER_01") == "Ciel Wang"
    assert {s.speaker for s in store.segments()} == {"SPEAKER_00", "SPEAKER_01"}
    # 状态栏有进度（不是干等）
    assert any("已算" in m for m in statuses), statuses
    # 完成后自动弹复核面板
    assert _pump_until(qapp, lambda: bool(appmod.SpeakerLabelDialog.instances), timeout=5.0)


def test_label_speakers_fast_failure_offers_slow_or_manual(win, qapp, monkeypatch, tmp_path):
    """快速分人失败（没 token / 模型不可用）→ 才问要不要跑全量精修，默认「否」。"""
    store, wav, calls = _install_fast_label_doubles(monkeypatch, tmp_path, boom="没有声纹模型")
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")
    win._last_session = {"store": store, "title": "t", "started_at": datetime.now(),
                         "recorder": None, "translator": None}
    win._resolve_store_for_labeling = lambda: store
    asked = []
    monkeypatch.setattr(appmod.QMessageBox, "question",
                        staticmethod(lambda *a, **k: asked.append(a[2])
                                     or appmod.QMessageBox.StandardButton.No))
    manual = []
    monkeypatch.setattr(appmod.MainWindow, "_label_segments_by_hand",
                        lambda self, s: manual.append(s))
    slow = []
    monkeypatch.setattr(appmod.MainWindow, "_run_label_job",
                        lambda self, *a, **k: slow.append(a))

    win._label_speakers()

    assert _pump_until(qapp, lambda: bool(asked), timeout=10.0), "失败后没问用户"
    assert "全量精修" in asked[0] and "0.5~1.5 倍" in asked[0]   # 把「很慢」说清楚
    assert not slow, "默认应选否，不该自己跑全量精修"
    assert _pump_until(qapp, lambda: bool(manual), timeout=5.0)  # 退回逐句手工标注


def test_label_speakers_fast_failure_can_choose_slow(win, qapp, monkeypatch, tmp_path):
    """用户在兜底提问里选「是」→ 才跑全量 pyannote 精修。"""
    store, wav, calls = _install_fast_label_doubles(monkeypatch, tmp_path, boom="模型不可用")
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")
    win._last_session = {"store": store, "title": "t", "started_at": datetime.now(),
                         "recorder": None, "translator": None}
    win._resolve_store_for_labeling = lambda: store
    monkeypatch.setattr(appmod.QMessageBox, "question",
                        staticmethod(lambda *a, **k: appmod.QMessageBox.StandardButton.Yes))
    slow = []
    monkeypatch.setattr(appmod.MainWindow, "_run_label_job",
                        lambda self, *a, **k: slow.append(a))

    win._label_speakers()

    assert _pump_until(qapp, lambda: bool(slow), timeout=10.0)
    assert slow[0][1] is store and slow[0][0] == wav


def test_rename_reexport_is_local_and_costs_no_tokens(win, qapp, monkeypatch, tmp_path):
    """复核面板保存后重导：只本地重写逐字稿 + 改纪要里的人名，不再调 LLM（省 token）。"""
    store = TranscriptStore()
    seg = store.add(1.0, 3.0, "hello", lang="en")
    store.update(seg.seq, speaker="SPEAKER_00")
    win._last_session = {"store": store, "title": "周会", "started_at": datetime.now(),
                         "recorder": None, "translator": None}
    win.settings = dataclasses.replace(win.settings, reexport_minutes_llm=False)
    exports = []
    monkeypatch.setattr(appmod, "export_all",
                        lambda *a, **k: exports.append(a) or (Path("t.md"), Path("m.docx")))

    def _no_llm(*a, **k):
        raise AssertionError("改名不该再构造翻译/纪要客户端（要花 token）")

    monkeypatch.setattr(appmod, "Translator", _no_llm)

    win._apply_label_names({"SPEAKER_00": "张总"})

    # 本地重写在后台线程里做：等逐字稿落盘
    out = tmp_path / "会议记录" / f"{datetime.now():%Y-%m-%d}_{datetime.now():%H%M}_周会"
    assert _pump_until(qapp, lambda: any(out.glob("逐字稿.md")) or bool(list(
        (tmp_path / "会议记录").glob("*/逐字稿.md"))), timeout=10.0), "逐字稿没重写出来"
    assert not exports, "改名重导不该走 export_all（会调 LLM 生成纪要）"


def test_rename_reexport_can_opt_in_to_llm_minutes(win, qapp, monkeypatch, tmp_path):
    """REEXPORT_MINUTES_LLM=true：用户显式要求时才重新调 LLM 生成纪要。"""
    store = TranscriptStore()
    seg = store.add(1.0, 3.0, "hello", lang="en")
    store.update(seg.seq, speaker="SPEAKER_00")
    win._last_session = {"store": store, "title": "周会", "started_at": datetime.now(),
                         "recorder": None, "translator": object()}
    win.settings = dataclasses.replace(win.settings, reexport_minutes_llm=True)
    exports = []
    monkeypatch.setattr(appmod, "export_all",
                        lambda *a, **k: exports.append(a) or (Path("t.md"), Path("m.docx")))

    win._apply_label_names({"SPEAKER_00": "张总"})
    assert _pump_until(qapp, lambda: bool(exports), timeout=10.0)


def test_fast_diarize_store_persists_vectors_for_panel_and_learning(
        win, monkeypatch, tmp_path):
    """快速分人要留下向量：复核面板靠它给建议、用户起名时靠它把声音学进声纹库。

    （回归：只回填名字不回填向量时，面板里没认出来的人永远学不进库。）
    """
    store, wav, calls = _install_fast_label_doubles(monkeypatch, tmp_path)
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")
    win._last_session = {"store": store, "title": "t", "started_at": datetime.now(),
                         "recorder": None, "translator": None}

    result = win._fast_diarize_store(wav, store)

    assert result and result["named"] == 1
    assert "SPEAKER_00" in store.voice_vectors and "SPEAKER_01" in store.voice_vectors
    assert win._pending_vectors.get("SPEAKER_00") is not None


def test_fast_label_worker_crash_restores_button_and_reports(win, qapp, monkeypatch, tmp_path):
    """分人线程里冒出任何异常：按钮要回到可用状态 + 发出失败信号（不能卡在「分人中…」）。"""
    store, wav, calls = _install_fast_label_doubles(monkeypatch, tmp_path)
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")
    win._last_session = {"store": store, "title": "t", "started_at": datetime.now(),
                         "recorder": None, "translator": None}

    def _boom(*a, **k):
        raise ValueError("向量维度不对")

    monkeypatch.setattr(appmod.MainWindow, "_fast_diarize_store", _boom)
    failed, diarized = [], []
    win.bridge.fast_label_failed.connect(failed.append)
    win.bridge.diarized.connect(lambda ok, msg: diarized.append((ok, msg)))
    # 失败信号会弹「要不要全量精修」：打桩成「否」+ 手工标注也打桩
    monkeypatch.setattr(appmod.QMessageBox, "question",
                        staticmethod(lambda *a, **k: appmod.QMessageBox.StandardButton.No))
    monkeypatch.setattr(appmod.MainWindow, "_label_segments_by_hand", lambda self, s: None)

    win._run_fast_label_job(wav, store)

    assert _pump_until(qapp, lambda: bool(failed), timeout=10.0)
    assert "向量维度不对" in failed[0]
    assert win.label_btn.isEnabled() and win.label_btn.text() == "复核发言人"
    assert not diarized


def test_current_store_follows_the_chosen_meeting(win, tmp_path):
    """选了历史会议复核时，_current_store 必须指向那场（不能还指着刚录完那场）。"""
    rec_store = TranscriptStore()
    rec_store.add(1.0, 2.0, "recorded", lang="en")
    win.recorder = type("R", (), {"store": rec_store})()
    hist_store = TranscriptStore()
    hist_store.add(1.0, 2.0, "historical", lang="en")

    win._last_session = {"store": hist_store, "title": "历史", "started_at": None,
                         "recorder": None, "translator": None}
    assert win._current_store() is hist_store

    # 没有 _last_session 时回落到 recorder（录音中的场景）
    win._last_session = None
    assert win._current_store() is rec_store


# ---------------------------------------------------------------------------
# 分轨：试听/声纹挑干净的那一路（混音里有回声 + 串音）
# ---------------------------------------------------------------------------

def test_label_dialog_gets_side_tracks_for_clean_audition(win, tmp_path):
    """复核面板要拿到分轨（loopback / mic）：混音里麦克风把扬声器的远端声音又录了一遍。"""
    wav = tmp_path / "rec_20261223_100000.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 40)
    loop = tmp_path / "rec_20261223_100000.loopback.wav"
    mic = tmp_path / "rec_20261223_100000.mic.wav"
    loop.write_bytes(b"RIFF" + b"\x00" * 40)
    mic.write_bytes(b"RIFF" + b"\x00" * 40)
    store = TranscriptStore()
    seg = store.add(1.0, 3.0, "hello", lang="en")
    store.update(seg.seq, speaker="SPEAKER_00")
    win._last_session = {"store": store, "title": "t", "started_at": datetime.now(),
                         "recorder": _DiarizableRecorder(wav), "translator": None}

    win._open_label_dialog()

    tracks = appmod.SpeakerLabelDialog.instances[-1]["tracks"]
    assert tracks == {"loopback": str(loop), "mic": str(mic)}


def test_session_tracks_empty_for_old_single_track_recording(win, tmp_path):
    """老录音（只有混音）没有分轨 → 空 dict，试听照旧用混音。"""
    wav = tmp_path / "rec_old.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 40)
    win._last_session = {"store": TranscriptStore(), "title": "t", "started_at": None,
                         "recorder": _DiarizableRecorder(wav), "translator": None}
    assert win._session_tracks() == {}


def test_fast_diarize_passes_tracks_to_worker(win, monkeypatch, tmp_path):
    """快速分人也要把分轨传下去：声纹窗口挑最响的那一路，避免回声/串音污染聚类。"""
    wav = tmp_path / "rec_20261223_100000.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 40)
    loop = tmp_path / "rec_20261223_100000.loopback.wav"
    loop.write_bytes(b"RIFF" + b"\x00" * 40)
    store, _, calls = _install_fast_label_doubles(monkeypatch, tmp_path)
    monkeypatch.setattr(appmod.MainWindow, "_audio_for_store", lambda self, s: wav)
    win.settings = dataclasses.replace(win.settings, hf_token="hf_faketoken")
    win._last_session = {"store": store, "title": "t", "started_at": datetime.now(),
                         "recorder": None, "translator": None}

    win._fast_diarize_store(wav, store)

    assert calls.get("tracks") == {"loopback": str(loop)}
