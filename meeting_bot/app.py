# -*- coding: utf-8 -*-
"""主窗口：开始/结束录制、说话人改名、状态显示。"""
from __future__ import annotations

import dataclasses
import logging
import re
import sys
import threading
from datetime import datetime
from pathlib import Path
from string import Template

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon, QPixmap
from PyQt6.QtWidgets import (QAbstractItemView, QApplication, QFrame, QHBoxLayout,
                             QInputDialog, QLabel, QLineEdit, QMainWindow, QMenu,
                             QMessageBox,
                             QPushButton, QSizePolicy, QSystemTrayIcon,
                             QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from .audio_clip import ClipPlayer, find_tracks
from .capture import AudioCapture, CaptureError
from .config import (PROJECT_ROOT, ConfigError, Settings, load_settings,
                     secrets_source)
from .export import export_all, meeting_dir, patch_minutes_names, write_transcript
from .logging_setup import setup_logging
from .subtitle import SubtitleWindow
from .speaker_dialog import SpeakerLabelDialog
from .segment_label_dialog import SegmentLabelDialog
from .transcript import (Journal, TranscriptStore, journal_finished, journal_meta,
                         load_journal, write_footer)
from .translator import Translator
# 声纹库只依赖 numpy（几十毫秒）：可以在顶层 import；真正的 pyannote 模型在
# voiceprints 内部惰性加载，不拖慢窗口出现。
from .voiceprints import VoiceprintLibrary, compute_speaker_embeddings

logger = logging.getLogger(__name__)


# 重型依赖延迟导入：顶层 import 会连带加载 pyannote/torch/faster-whisper，
# 实测让「双击快捷方式」到窗口出现的耗时从 ~1 秒涨到 13 秒以上（用户会以为没启动）。
# 这里留模块级占位名，首次真正需要时由 _ensure_heavy() 填充；测试 monkeypatch
# 这些名字（非 None）时不会被覆盖。
Recorder = None            # type: ignore[assignment]
Diarizer = None            # type: ignore[assignment]
assign_speakers = None     # type: ignore[assignment]
_heavy_lock = threading.Lock()


def _ensure_heavy(preload_diarize: bool = True) -> None:
    """填充重型依赖（Recorder → faster-whisper/silero；Diarizer → pyannote/torch）。

    实测 ``import recorder`` 要 6 秒左右（torch/faster-whisper/silero），所以窗口
    出现后会先调一次预热（见 MainWindow._preload_engine），点开始时不再等这 6 秒。
    """
    global Recorder, Diarizer, assign_speakers
    with _heavy_lock:
        if Recorder is None:
            from .recorder import Recorder as _Recorder
            Recorder = _Recorder
        if preload_diarize:
            if Diarizer is None:
                from .diarization import Diarizer as _Diarizer
                Diarizer = _Diarizer
            if assign_speakers is None:
                from .speaker_assign import assign_speakers as _assign_speakers
                assign_speakers = _assign_speakers


def _resolve_diarize_tools():
    """取 (Diarizer 类, assign_speakers 函数)，必要时惰性加载 .diarization。

    只加载 diarization 模块（torch/pyannote），不连带 recorder/faster-whisper ——
    会后标注发生在录制结束之后，不该顺带把识别模型再拖进来。

    ⚠️ 主进程**不要**再用它拿 assign_speakers（那会把 pyannote 拖进 Qt 进程，
    实测段错误）；子进程标注走 :func:`_resolve_assign`。
    """
    global Diarizer, assign_speakers
    if Diarizer is None or assign_speakers is None:
        from .diarization import Diarizer as _Diarizer
        from .speaker_assign import assign_speakers as _assign_speakers
        if Diarizer is None:
            Diarizer = _Diarizer
        if assign_speakers is None:
            assign_speakers = _assign_speakers
    return Diarizer, assign_speakers


def _resolve_assign():
    """只取 assign_speakers（纯 numpy 逻辑，不 import torch/pyannote）。

    标注已跑在子进程，主进程只需要「把 spans 套到句子上」这一步。之前图省事
    复用了 :func:`_resolve_diarize_tools`，结果每次标注都会在主进程 import
    pyannote —— Qt 进程内加载它会段错误，且会与预热线程抢 import 锁（实测测试
    卡死 / 偶发崩溃）。
    """
    global assign_speakers
    if assign_speakers is None:
        from .speaker_assign import assign_speakers as _assign_speakers
        assign_speakers = _assign_speakers
    return assign_speakers


def _read_audio(path: Path):
    """读整场录音 wav → (float32 单声道波形, 采样率)。

    soundfile 惰性导入：只在会后标注时加载，不拖慢窗口启动。
    """
    import soundfile as sf
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) > 1:      # 意外立体声：取左声道（录制侧只写单声道）
        audio = audio[:, 0]
    return audio, int(sample_rate)



def probe_groq(api_key: str, timeout: float = 6.0) -> tuple[str, str, bool]:
    """探测 Groq 是否可用：返回 (state, 文案, 是否可重试)。

    必须走**和真实识别完全相同的 SDK 链路**（openai + httpx）：早期用 urllib 探测，
    它发的 User-Agent 是 "Python-urllib/3.x"，会被 Groq 的 WAF 当成爬虫直接 403，
    而真正识别（openai SDK）完全正常 —— 于是自检误报「地区限制，请开代理」。

    - 成功 → ("ok", 可用)
    - 401  → key 无效（确定性错误，重试无意义）
    - 403  → 真的被拒绝（地区/权限）
    - 其它 → 网络/服务问题（可重试）
    """
    import openai

    client = openai.OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        timeout=timeout,
        max_retries=0,
    )
    try:
        client.models.list()          # 最轻量的鉴权+连通性检查
        return "ok", "云端识别（Groq）可用，字幕延迟约 3~5 秒。", False
    except openai.AuthenticationError:
        return ("error",
                "GROQ_API_KEY 无效或已过期：当前使用本地识别。"
                "到 console.groq.com 重新生成 key 并更新配置。", False)
    except openai.PermissionDeniedError:
        return ("warn",
                "云端识别被拒绝（HTTP 403）：如果开了代理，请改用全局/TUN 模式；"
                "否则当前回退本地识别（延迟 30~55 秒）。", True)
    except Exception as e:            # 网络/超时/5xx
        return ("warn",
                f"无法连接云端识别服务（{type(e).__name__}）："
                "请检查网络或代理；当前回退本地识别（延迟 30~55 秒）。", True)


MINING_PROMPT = """你是会议术语挖掘助手。从下面的会议逐字稿中，提取可能影响语音识别
准确率的术语：产品名、公司/客户名、人名、行业缩写、专有名词。
要求：1) 每个术语一行，只输出术语本身，不要编号/解释/空行；2) 2~16 个字符；
3) 中英文都行（英文缩写保留原样）；4) 宁缺毋滥，没有就输出空。
逐字稿：
{transcript}"""


def _log_translator_usage(translator) -> None:
    """把本会话翻译 token 用量写进日志（接口回报 usage 才有数；不参与任何逻辑）。"""
    summary = getattr(translator, "usage_summary", None)
    if not callable(summary):
        return
    try:
        usage = summary()
    except Exception:
        return
    logger.info("翻译 token 用量：请求 %s 次，输入 %s，输出 %s，合计 %s",
                usage.get("requests"), usage.get("prompt_tokens"),
                usage.get("completion_tokens"), usage.get("total_tokens"))


def mine_terms(translator, transcript_md: str) -> list[str]:
    """LLM 读逐字稿 → 术语列表（已去重、清洗）。任何失败返回 []。"""
    from .translator import TranslationError
    try:
        raw = translator._chat([
            {"role": "system", "content": "你是会议术语挖掘助手，只输出术语列表。"},
            {"role": "user", "content": MINING_PROMPT.format(
                transcript=transcript_md[-12000:])},
        ], max_tokens=600)
    except (TranslationError, Exception):
        return []
    seen, out = set(), []
    for line in raw.splitlines():
        term = line.strip().strip("-·*1234567890. )(")
        if 2 <= len(term) <= 16 and term not in seen:
            seen.add(term)
            out.append(term)
    return out[:50]


def _to_floats(value):
    """子进程回传的向量是 list[float]；统一成 numpy 数组（比对用）。"""
    import numpy as np
    return np.asarray(value, dtype=np.float32)


def _fmt_hms(seconds: float) -> str:
    """秒 → 00:00:00（标记面板显示声纹首末时间）。"""
    s_int = max(0, int(seconds))
    return f"{s_int // 3600:02d}:{s_int % 3600 // 60:02d}:{s_int % 60:02d}"


def app_icon() -> QIcon:
    """应用图标：窗口与桌面快捷方式共用 assets/app.ico。"""
    return QIcon(str(PROJECT_ROOT / "assets" / "app.ico"))


# ---------------------------------------------------------------------------
# 暗色主题（与 assets/app.ico 的蓝青渐变呼应）
# ---------------------------------------------------------------------------
BG = "#1B1E2B"             # 主背景：深蓝黑
SURFACE = "#232839"        # 卡片 / 输入框 / 表格底
BORDER = "#343B4F"         # 常规描边
BORDER_STRONG = "#5A6478"  # 次按钮描边
TEXT = "#E8EAF2"           # 正文
MUTED = "#8B93A7"          # 次要文字
ACCENT_A = "#2A7DE1"       # 主色（渐变起点 / 选中色）
ACCENT_B = "#1FB6B8"       # 主色（渐变终点）
DISABLED = "#3A4052"       # 禁用灰化
PILL_BG = "#2A2F42"        # 配置胶囊底
PILL_FG = "#A8C7F0"        # 配置胶囊字
FONT_FAMILY = "Microsoft YaHei UI"

RECORDING_DIR = ".recording"     # <output_dir>/.recording/：边录边落盘的工作区（git 忽略）

# 会后离线说话人标注：初版产物已出，标注在后台补，用户可以继续用电脑
OFFLINE_DIARIZE_STATUS = ("正在会后标注说话人"
                          "（约 0.5~1.5 倍会议时长，可继续用电脑）")
OFFLINE_DIARIZED_DONE = "说话人标注完成，已更新逐字稿"
OFFLINE_NO_AUDIO = "[提示] 未保存录音（SAVE_AUDIO=false），跳过会后说话人标注"
# 快速认人（会后 1~3 分钟出结果）：不跑全量 pyannote 聚类，用发言回合的声纹向量
# 在线聚类 + 认熟人。FAST_DIARIZE=false 时退回「先导出无名字产物，再后台跑全量标注」。
FAST_DIARIZE_TIMEOUT = 900.0          # 兜底超时（89 分钟的会实测 2.6 分钟）
FAST_DIARIZE_STATUS = "正在快速识别发言人（约 1~3 分钟，纪要会直接带名字）…"
# 复核发言人式的「现场等结果」：回合级声纹（批量 + 常驻子进程）实测 16 分钟的会
# 首次 25 秒（含模型加载）、之后 10 秒；逐句进度直接刷在状态栏上
FAST_LABEL_STATUS = "正在分出说话人（回合级声纹，通常 10~60 秒）…"
FAST_LABEL_PROGRESS = "正在分出说话人… 已算 {done}/{total} 段声纹"
FAST_LABEL_DONE = "说话人已分出：{speakers} 人（认出熟人 {named} 位），正在打开复核面板…"
FAST_DIARIZE_DONE = "发言人已识别：{speakers} 人（认出熟人 {named} 位）"
# 结束后转入后台时发的托盘气泡（窗口已收起，这是用户唯一看得见的进度提示）
# 认人只能到「相似度够高」为止；剩下的人必须人耳听一句才能确定（面板里有 ▶ 试听）
PENDING_SPEAKERS_HINT = "还有 {count} 位发言人没确认：点「复核发言人」听一段录音就能认人"
BACKGROUND_HINT = ("正在后台整理逐字稿和会议纪要（快速认人约 1~3 分钟），"
                   "完成后会再提示你。点托盘图标可打开窗口。")
# 声纹计算的硬上限：模型要下载 / 网络卡住 / CPU 太慢时，绝不能拖着不导出产物。
# 冷启动（import torch + 加载 wespeaker + 每人 ≤60 秒音频）实测 20 秒内，留足余量。
VOICEPRINT_TIMEOUT = 120.0

WINDOW_TITLE = "会议翻译助手"
WINDOW_TITLE_RECORDING = "会议翻译助手 · 录音中"
# 密钥仍是 .env 明文时启动给一条轻提示（不弹窗、不打断）
PLAINTEXT_SECRETS_HINT = ("提示：密钥存放在 .env 明文文件中，"
                          "可运行 setup_env.py 迁到 Windows 凭据管理器")

# 托盘常驻（CLOSE_TO_TRAY=true，默认）：关闭窗口只是把界面收起来 —— 录音、会后
# 整理、说话人标注继续在后台跑；真正的退出只在托盘菜单里（见 MainWindow._tray_quit）。
TRAY_TOOLTIP = "会议翻译助手"
TRAY_RECORDING_HINT = "录音继续中，点托盘图标可恢复窗口"
TRAY_QUIT_CONFIRM = ("退出将中止正在进行的后台任务（录音/标注/纪要生成）。"
                     "确定退出吗？")
# 托盘退出时等 recorder.stop() 收尾的上限（秒）：等不到就放弃（收尾线程是 daemon）
QUIT_STOP_TIMEOUT = 10.0

_AUDIO_PILL = {
    "both": "音频 · 自动双路",
    "speaker": "音频 · 仅系统声音",
    "mic": "音频 · 仅麦克风",
}

DARK_QSS = Template("""
QMainWindow, QWidget#central {
    background-color: $BG;
}
QWidget {
    color: $TEXT;
    font-family: "$FONT";
    font-size: 10.5pt;
}
QLabel {
    background: transparent;
    color: $TEXT;
}
QLabel#brand_title {
    font-size: 16pt;
    font-weight: bold;
}
QLabel#brand_sub {
    font-size: 9pt;
    color: $MUTED;
}
QLabel[role="pill"] {
    background-color: $PILL_BG;
    color: $PILL_FG;
    border-radius: 10px;
    padding: 4px 10px;
    font-size: 9pt;
}
QLabel#status {
    font-weight: bold;
    color: #FFFFFF;
}
QLabel#elapsed {
    font-size: 9pt;
    color: $MUTED;
}
QLabel#cloud_banner {
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 9.5pt;
}
QLabel#cloud_banner[state="warn"] {
    background-color: #3A2F1E;
    color: #FFCF7A;
    border: 1px solid #6B5628;
}
QLabel#cloud_banner[state="error"] {
    background-color: #3A2024;
    color: #FF9AA2;
    border: 1px solid #6B2F36;
}
QLabel#cloud_banner[state="ok"] {
    background-color: #1E3A2E;
    color: #8FE3B0;
    border: 1px solid #2C5A45;
}
QLabel#footer_hint {
    font-size: 8.5pt;
    color: $MUTED;
}
QFrame#card {
    background-color: $SURFACE;
    border: 1px solid $BORDER;
    border-radius: 8px;
}
QLineEdit {
    background-color: $SURFACE;
    border: 1px solid $BORDER;
    border-radius: 6px;
    padding: 10px 12px;
    color: $TEXT;
    selection-background-color: $ACCENT_A;
    selection-color: #FFFFFF;
}
QLineEdit:focus {
    border: 1px solid $ACCENT_A;
}
QPushButton[role="primary"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 $ACCENT_A, stop:1 $ACCENT_B);
    border: none;
    border-radius: 8px;
    padding: 12px;
    color: #FFFFFF;
    font-weight: bold;
}
QPushButton[role="primary"]:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #3B8DEE, stop:1 #2FC9CB);
}
QPushButton[role="primary"]:pressed {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2368BC, stop:1 #18999B);
}
QPushButton[role="primary"]:disabled {
    background: $DISABLED;
    color: #79819A;
}
QPushButton[role="secondary"] {
    background: transparent;
    border: 1px solid $BORDER_STRONG;
    border-radius: 8px;
    padding: 12px;
    color: $TEXT;
}
QPushButton[role="secondary"]:hover {
    border: 1px solid $ACCENT_B;
    color: #FFFFFF;
}
QPushButton[role="secondary"]:pressed {
    border: 1px solid $ACCENT_A;
    background-color: rgba(42, 125, 225, 0.14);
}
QPushButton[role="secondary"]:disabled {
    border: 1px solid $DISABLED;
    color: #6C7488;
}
QTableWidget {
    background-color: $SURFACE;
    alternate-background-color: #262C3D;
    border: 1px solid $BORDER;
    border-radius: 6px;
    gridline-color: $BORDER;
    color: $TEXT;
    selection-background-color: $ACCENT_A;
    selection-color: #FFFFFF;
}
QTableWidget::item {
    padding: 4px 8px;
}
QTableWidget::item:selected {
    background-color: $ACCENT_A;
    color: #FFFFFF;
}
QHeaderView::section {
    background-color: #1F2433;
    border: none;
    border-bottom: 1px solid $BORDER;
    color: $MUTED;
    padding: 6px 8px;
    font-weight: bold;
}
QTableCornerButton::section {
    background-color: #1F2433;
    border: none;
}
QMenu {
    background-color: $SURFACE;
    border: 1px solid $BORDER;
    border-radius: 6px;
    padding: 4px;
}
/* 弹窗（选会议/填人数等 QInputDialog）：主窗口是暗色，弹窗必须同步，
   否则浅色 QLabel 文字落在系统浅色弹窗上完全看不清（实测反馈） */
QDialog {
    background-color: $BG;
}
QDialog QLabel {
    color: $TEXT;
}
QInputDialog {
    background-color: $BG;
}
QInputDialog QLabel {
    color: $TEXT;
    font-size: 10pt;
}
QComboBox {
    background-color: $SURFACE;
    color: $TEXT;
    border: 1px solid $BORDER;
    border-radius: 6px;
    padding: 5px 10px;
    min-height: 20px;
}
QComboBox QAbstractItemView {
    background-color: $SURFACE;
    color: $TEXT;
    border: 1px solid $BORDER;
    selection-background-color: $ACCENT_A;
    selection-color: #FFFFFF;
}
QSpinBox {
    background-color: $SURFACE;
    color: $TEXT;
    border: 1px solid $BORDER;
    border-radius: 6px;
    padding: 4px 8px;
}
QMenu::item {
    padding: 6px 18px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: $ACCENT_A;
    color: #FFFFFF;
}
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: $BORDER_STRONG;
    border-radius: 5px;
    min-height: 24px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
""").substitute(BG=BG, SURFACE=SURFACE, BORDER=BORDER, BORDER_STRONG=BORDER_STRONG,
                TEXT=TEXT, MUTED=MUTED, ACCENT_A=ACCENT_A, ACCENT_B=ACCENT_B,
                DISABLED=DISABLED, PILL_BG=PILL_BG, PILL_FG=PILL_FG, FONT=FONT_FAMILY)


# 术语分隔符：中英文逗号、顿号、分号都认（用户随手敲的，别要求记格式）
TERM_SEPARATORS = re.compile(r"[,，、;；]+")


def merge_asr_prompt(base: str, terms: str) -> str:
    """本场术语 + .env 的 ASR_PROMPT → 识别提示词（术语在前，逗号连接）。

    - 按中英文逗号/顿号/分号切分、去首尾空白、丢空项；
    - 大小写不敏感去重（用户重复写、或写了 .env 里已有的词时只留一次，术语在前优先）；
    - **术语为空时原样返回 base**（行为与线上完全一致，不多加一个空格）；
    - base 用逗号重新拼接只在有术语时才发生：既保证顺序稳定，也不会让空术语改变提示词。
    """
    user_terms = [t.strip() for t in TERM_SEPARATORS.split(terms or "") if t.strip()]
    if not user_terms:
        return base or ""
    merged: list[str] = []
    seen: set[str] = set()
    for term in user_terms + [t.strip() for t in (base or "").split(",") if t.strip()]:
        key = term.lower()
        if key in seen:
            continue
        seen.add(key)
        merged.append(term)
    return ", ".join(merged)


def _secrets_source_is_env() -> bool:
    """密钥是否来自 .env 明文（读取失败一律当作不是，绝不因提示而崩溃）。"""
    try:
        return secrets_source() == ".env"
    except Exception:
        return False


def asr_pill_text(settings: Settings) -> str:
    """识别徽章：groq → 云端；其余（local）→ 本地 + whisper 模型名。"""
    provider = (getattr(settings, "asr_provider", "local") or "local").strip().lower()
    if provider == "groq":
        return "识别 · Groq 云端"
    model = (getattr(settings, "whisper_model", "") or "small").strip()
    return f"识别 · 本地 {model}"


def audio_pill_text(settings: Settings) -> str:
    """音频徽章：both / speaker / mic → 中文可读文案（未知值原样透出）。"""
    source = (getattr(settings, "audio_source", "both") or "both").strip().lower()
    return _AUDIO_PILL.get(source, f"音频 · {source}")


def translate_pill_text(settings: Settings) -> str:
    """翻译徽章：展示模型名，去掉 deepseek- 前缀（胶囊空间有限）。"""
    model = (getattr(settings, "translate_model", "") or "未配置").strip()
    if model.lower().startswith("deepseek-"):
        model = model[len("deepseek-"):]
    return f"翻译 · {model}"


def _notice_line(msg: str) -> str:
    """托盘气泡正文：取「第一行带路径的产物信息」，没有就取第一行。

    气泡只有几十个字宽，多行提示会被截断；产物路径（逐字稿/纪要）是用户最需要
    看到的（知道去哪儿找文件），所以优先挑带路径分隔符的那一行。
    """
    lines = [ln.strip() for ln in (msg or "").splitlines() if ln.strip()]
    for line in lines:
        if "/" in line or "\\" in line:
            return line
    return lines[0] if lines else ""


def _pill(text: str) -> QLabel:
    """配置胶囊：只读小徽章（样式见 DARK_QSS 的 QLabel[role="pill"]）。"""
    lab = QLabel(text)
    lab.setProperty("role", "pill")
    lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lab.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    return lab


def brand_pixmap(size: int = 48) -> QPixmap:
    """品牌行图标：assets/app.ico 的 48px 缩略。

    注意高 DPI：QIcon.pixmap(size) 内部已经按屏幕缩放返回 ``size * dpr`` 的物理像素
    并设好 devicePixelRatio，这里**不能再手动乘 dpr** —— 否则逻辑尺寸翻倍，
    48px 的 QLabel 只能显示左上 1/4（曾在 2x 缩放屏上实测到此问题）。
    """
    return app_icon().pixmap(size, size)


class RecorderBridge(QObject):
    """把工作线程的事件桥接到 Qt 主线程（线程安全）。"""
    segment = pyqtSignal(object)
    # 译文填充后的原地更新（两阶段显示第二阶段）：与 segment 分开，
    # 面板按 seg.seq 找到原块替换，不新增块。
    update = pyqtSignal(object)
    status = pyqtSignal(str)
    finished = pyqtSignal(bool, str)
    # 崩溃恢复结果（后台线程 → GUI 线程；恢复期间不能阻塞界面）
    recovered = pyqtSignal(bool, str)
    # 会后离线说话人标注结果（后台线程 → GUI 线程）：ok, 提示文案
    diarized = pyqtSignal(bool, str)
    # 声纹库认出的「熟人」建议（后台线程 → GUI 线程）：{label: (姓名, 分数)}
    # 单独一个信号而不是塞进 diarized：认人要弹模态框问用户，必须由主线程做
    speaker_suggestions = pyqtSignal(object)
    # 云端识别自检结果（state, 提示文案, 是否可重试）
    cloud_status = pyqtSignal(str, str, bool)
    # 复核发言人：快速分人失败（后台线程 → GUI 线程）→ 问要不要改跑全量精修
    fast_label_failed = pyqtSignal(str)


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings):
        super().__init__()
        self.settings = settings
        self.setWindowTitle("会议翻译助手")
        self.recorder: Recorder | None = None
        # 显示模式默认取 .env 的 SUBTITLE_MODE；用户右键切换过的值由窗口内
        # QSettings 记住并优先使用（见 SubtitleWindow.__init__）
        self.subtitle = SubtitleWindow(
            getattr(self.settings, "subtitle_mode", "bilingual"))
        self.bridge = RecorderBridge()
        self.bridge.segment.connect(self._on_segment)
        self.bridge.update.connect(self._on_update)
        self.bridge.status.connect(self._on_status)
        self.bridge.finished.connect(self._on_finished)
        self.bridge.recovered.connect(self._on_recovered)
        self.bridge.diarized.connect(self._on_diarized)
        self.bridge.speaker_suggestions.connect(self._on_speaker_suggestions)
        self.bridge.cloud_status.connect(self._on_cloud_status)
        self.bridge.fast_label_failed.connect(self._on_fast_label_failed)
        # CLOSE_TO_TRAY=false 的退出路径不走 _quit_app，这里再兜一层：进程退之前把
        # 分人子进程收掉（否则它会把正在算的请求跑完、一直占 CPU/内存）
        app = QApplication.instance()
        if app is not None:
            try:
                app.aboutToQuit.connect(self._close_fast_diarizer)
            except Exception:
                pass
        # 声纹库（本地 声纹库.json）：会后认「熟人」，改名即学习。IO 异常由库自己吞掉。
        self._voiceprints = VoiceprintLibrary()
        # 试听（标记面板里「▶ 听一段」）：一个播放器复用；面板打开时预载切片并开好
        # 输出流，点下去就出声（切片在内存里，没有临时文件）
        self._clip_player = ClipPlayer()
        # 快速分人的常驻子进程（模型只加载一次，之后每次复核只算向量）
        self._fast_diarizer = None
        self._reset_voiceprints()
        # 关窗触发收尾时置 True：导出完成后由 _on_finished 直接退出应用
        # （只有 CLOSE_TO_TRAY=false 的旧语义会走到这里）
        self._quit_after_stop = False
        # 托盘「退出」已确认：排队中的 finished/diarized 回槽不再弹窗、不再发气泡
        self._quitting = False
        # 「录制继续中」的托盘气泡只发一次（窗口恢复后重置，下次收起还能再提示）
        self._tray_hint_shown = False
        # 窗口是否是「被刻意收进托盘」的（结束后转后台 / 开会时关窗）。收尾完成时据此
        # 决定弹对话框还是只发托盘气泡——不能用 isVisible()：那在离屏/未 show 时也是 False。
        self._hidden_to_tray = False

        central = QWidget()
        central.setObjectName("central")
        lay = QVBoxLayout(central)
        lay.setContentsMargins(20, 18, 20, 16)
        lay.setSpacing(12)

        # ---- 品牌行：48px 图标 + 「会议翻译助手」标题 / 副标题 ----
        brand = QHBoxLayout()
        brand.setSpacing(12)
        self.icon_label = QLabel()
        self.icon_label.setObjectName("brand_icon")
        self.icon_label.setFixedSize(48, 48)
        pix = brand_pixmap(48)
        if not pix.isNull():
            self.icon_label.setPixmap(pix)
        brand.addWidget(self.icon_label, 0, Qt.AlignmentFlag.AlignVCenter)

        head = QVBoxLayout()
        head.setSpacing(2)
        self.brand_title = QLabel("会议翻译助手")
        self.brand_title.setObjectName("brand_title")
        self.brand_sub = QLabel("实时翻译字幕 · 会后自动纪要")
        self.brand_sub.setObjectName("brand_sub")
        head.addWidget(self.brand_title)
        head.addWidget(self.brand_sub)
        brand.addLayout(head, 0)
        brand.addStretch(1)
        lay.addLayout(brand)

        # ---- 配置胶囊：三个只读徽章（识别 / 音频 / 翻译），随 .env 变化 ----
        pills = QHBoxLayout()
        pills.setSpacing(8)
        self.pill_asr = _pill(asr_pill_text(self.settings))
        self.pill_audio = _pill(audio_pill_text(self.settings))
        self.pill_translate = _pill(translate_pill_text(self.settings))
        for pill in (self.pill_asr, self.pill_audio, self.pill_translate):
            pills.addWidget(pill)
        pills.addStretch(1)
        lay.addLayout(pills)

        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText("会议名称（用于文件命名，可留空）")
        # 默认用「年-月-日 时:分」预填；用户没手动改过时，点开始时刷新成实际开始时间
        self._title_edited = False
        self.title_input.textEdited.connect(self._mark_title_edited)
        self.title_input.setText(datetime.now().strftime("%Y-%m-%d %H:%M"))
        lay.addWidget(self.title_input)

        # 本场术语/热词：只影响本次录制的识别提示词（不写回 .env，下次启动为空）
        self.terms_input = QLineEdit()
        self.terms_input.setPlaceholderText(
            "术语/热词（可选，逗号分隔，例：过敏门诊, 复合药房, Jebel Ali）")
        lay.addWidget(self.terms_input)

        # ---- 按钮行：主（渐变）/ 次（描边），等高 44px ----
        row = QHBoxLayout()
        row.setSpacing(10)
        self.start_btn = QPushButton("开始记录")
        self.start_btn.setProperty("role", "primary")
        self.start_btn.setFixedHeight(44)
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_btn = QPushButton("结束并生成纪要")
        self.stop_btn.setProperty("role", "secondary")
        self.stop_btn.setFixedHeight(44)
        self.stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_btn.setEnabled(False)
        # 「标注说话人」独立动作：会后（或重启后对上一场）随时可重跑，可指定人数
        self.label_btn = QPushButton("复核发言人")
        self.label_btn.setProperty("role", "secondary")
        self.label_btn.setFixedHeight(44)
        self.label_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.label_btn.setToolTip(
            "复核发言人：先选一场会议（当前场次或任意历史会议）→ 每位参会者一张卡，"
            "点「▶ 听一段」放那场的录音确认是谁；填一次名字整场一起改，这个声音也学进声纹库")
        self.label_btn.setEnabled(False)
        row.addWidget(self.start_btn, 1)
        row.addWidget(self.stop_btn, 1)
        row.addWidget(self.label_btn, 0)
        lay.addLayout(row)

        # ---- 状态卡片：状态文本（加粗白）+ 录制计时 ----
        card = QFrame()
        card.setObjectName("card")
        card_lay = QVBoxLayout(card)
        card_lay.setContentsMargins(14, 12, 14, 12)
        card_lay.setSpacing(6)
        # 密钥来源轻提示：凭据管理器优先；仍是 .env 明文时只在启动状态栏说一句
        self._secrets_hint = (PLAINTEXT_SECRETS_HINT
                              if _secrets_source_is_env() else "")
        status_text = "就绪"
        if self._secrets_hint:
            status_text = chr(10).join((status_text, self._secrets_hint))
        self.status = QLabel(status_text)
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        # 长报错（含不可断行的文件路径）会把 sizeHint 撑到几千像素 → 窗口超屏。
        # Ignored 让宽度由布局决定（自动换行），标签自己不再"要求"宽度。
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.elapsed_label = QLabel("就绪")
        self.elapsed_label.setObjectName("elapsed")
        card_lay.addWidget(self.status)
        card_lay.addWidget(self.elapsed_label)
        lay.addWidget(card)

        # ---- 云端识别自检提示条：启动时后台探测 Groq 可用性，结果在这里常驻提示 ----
        self.cloud_banner = QLabel("")
        self.cloud_banner.setObjectName("cloud_banner")
        self.cloud_banner.setWordWrap(True)
        self.cloud_banner.setVisible(False)
        self.cloud_banner.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.cloud_banner.setSizePolicy(QSizePolicy.Policy.Ignored,
                                        QSizePolicy.Policy.Preferred)
        cloud_row = QHBoxLayout()
        cloud_row.setSpacing(8)
        cloud_row.addWidget(self.cloud_banner, 1)
        self.recheck_btn = QPushButton("重新检测")
        self.recheck_btn.setProperty("role", "secondary")
        # 不写死高度：次按钮 QSS 的 padding 是 12px，sizeHint 高 40px，
        # 写死 30px 会把「重新检测」四个字竖向裁掉（实测过）
        self.recheck_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.recheck_btn.setVisible(False)
        self.recheck_btn.clicked.connect(self._recheck_cloud)
        cloud_row.addWidget(self.recheck_btn, 0, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(cloud_row)

        self.speaker_hint = QLabel(
            "说话人命名：会议结束后点「标注说话人」→ 这里会出现 SPEAKER_00/01 →\n"
            "双击「名字」列输入姓名即可（整场回填 + 存入声纹库，下次自动认人）")
        self.speaker_hint.setObjectName("footer_hint")
        self.speaker_hint.setWordWrap(True)
        self.speaker_hint.setSizePolicy(QSizePolicy.Policy.Ignored,
                                        QSizePolicy.Policy.Preferred)
        lay.addWidget(self.speaker_hint)

        self.speaker_table = QTableWidget(0, 2)
        self.speaker_table.setHorizontalHeaderLabels(["声纹标签", "名字"])
        self.speaker_table.setAlternatingRowColors(True)
        self.speaker_table.setShowGrid(False)
        self.speaker_table.verticalHeader().setVisible(False)
        self.speaker_table.horizontalHeader().setStretchLastSection(True)
        self.speaker_table.setMinimumHeight(110)   # 小屏留出余量（窗口最小高度别超过 768 逻辑屏的 90%）
        lay.addWidget(self.speaker_table, 1)

        self.footer_hint = QLabel(
            "关闭窗口会收进托盘，录音 / 会后整理继续在后台进行；"
            "托盘图标可恢复窗口或退出")
        self.footer_hint.setObjectName("footer_hint")
        self.footer_hint.setWordWrap(True)
        lay.addWidget(self.footer_hint)

        self.setCentralWidget(central)
        self.setStyleSheet(DARK_QSS)
        self._fit_to_screen()

        self.start_btn.clicked.connect(self._start)
        self.stop_btn.clicked.connect(self._stop)
        self.label_btn.clicked.connect(self._label_speakers)
        self.speaker_table.itemChanged.connect(self._rename_speaker)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh_speakers)
        self._timer.start(5000)

        # 录制计时：每秒刷新「已录制 mm:ss · 语句 N 条」（仅录制中刷新，空闲显示「就绪」）
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.timeout.connect(self._refresh_elapsed)
        self._elapsed_timer.start(1000)
        self._refresh_elapsed()

        self.setWindowIcon(app_icon())
        # 后台预热引擎：窗口已出现，用户还在看界面时就把 6 秒的 import 做完
        threading.Thread(target=self._preload_engine, daemon=True).start()
        # 崩溃恢复：只在「启动那一刻」快照待恢复日志，再推迟到下一轮事件循环询问。
        # 若把扫描放到定时器回调里，用户很快点了「开始记录」时，本场刚建的日志会被
        # 误判成「上次未完成会议」并弹模态框（实测会卡住自动化测试）。
        self._pending_journals = self._scan_pending_journals()
        QTimer.singleShot(0, self._check_recovery)
        # 云端自检：Groq 在国内直连常被 403 地区封禁 → 界面常驻提醒开代理
        QTimer.singleShot(300, self._start_cloud_check)
        # 上一场如果没标注（或上次提前关程序），启动即允许补标注
        QTimer.singleShot(400, self._enable_label_for_last_recording)
        # 托盘放在最后：菜单槽会读写 start_btn / stop_btn / subtitle，必须等它们就绪
        self._setup_tray()

    # ------------------------------------------------------------------
    # 系统托盘：关窗 ≠ 退出（后台继续录音 / 整理 / 标注）
    # ------------------------------------------------------------------

    def _setup_tray(self) -> None:
        """系统托盘：把「关窗」与「退出」解耦（关窗只收起界面，后台任务照旧跑）。"""
        self.tray_menu = QMenu(self)
        self.tray_show_action = self.tray_menu.addAction("打开主窗口")
        self.tray_show_action.triggered.connect(self._show_window)
        self.tray_stop_action = self.tray_menu.addAction("结束并生成纪要")
        self.tray_stop_action.triggered.connect(self._tray_stop)
        # 「标注说话人」由后续任务实现：实现好 _label_speakers_last_session 即自动接线，
        # 还没实现就置灰（点一个什么都不做的菜单项比置灰更糟）
        self.tray_label_action = self.tray_menu.addAction("复核发言人（听声音）")
        label_handler = getattr(self, "_label_speakers_last_session", None)
        if callable(label_handler):
            self.tray_label_action.triggered.connect(label_handler)
        else:
            self.tray_label_action.setEnabled(False)
        self.tray_quit_action = self.tray_menu.addAction("退出")
        self.tray_quit_action.triggered.connect(self._tray_quit)

        # 图标用同一份 ico：窗口 / 托盘 / 快捷方式视觉一致
        self.tray = QSystemTrayIcon(self.windowIcon(), self)
        self.tray.setToolTip(TRAY_TOOLTIP)
        self.tray.setContextMenu(self.tray_menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

    def _on_tray_activated(self, reason) -> None:
        """单击 / 双击托盘图标 → 还原主窗口（收进托盘后点得回来）。"""
        if reason in (QSystemTrayIcon.ActivationReason.Trigger,
                      QSystemTrayIcon.ActivationReason.DoubleClick):
            self._show_window()

    def _show_window(self) -> None:
        """把窗口从托盘里放回来（置前并激活）。"""
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def showEvent(self, e) -> None:
        """窗口重新出现（点托盘 / 点任务栏）：重新武装「录制继续中」的托盘提示。"""
        self._tray_hint_shown = False
        self._hidden_to_tray = False
        super().showEvent(e)

    def _tray_notify(self, title: str, msg: str) -> None:
        """托盘气泡：窗口收起来之后唯一「看得见」的提示通道（不可用则静默跳过）。"""
        tray = getattr(self, "tray", None)
        if tray is None or not msg or self._quitting:
            return
        try:
            if not tray.isVisible():      # 无系统托盘（远程会话 / 桌面 shell 重启）
                return
            tray.showMessage(title, msg)
        except Exception:
            pass          # 托盘异常也不能影响主流程：界面状态栏仍会更新

    def _hide_tray(self) -> None:
        """收掉托盘图标：避免进程退出后残留「幽灵图标」。"""
        tray = getattr(self, "tray", None)
        if tray is not None:
            tray.hide()

    def _is_recording(self) -> bool:
        """录制 / 收尾中：start 按钮禁用（_start 置位、_on_finished 复位）。"""
        return self.recorder is not None and not self.start_btn.isEnabled()

    def _refresh_elapsed(self) -> str:
        """录制计时行：录制中 → 「已录制 12:34 · 语句 23 条」，空闲 → 「就绪」。

        时间从 ``recorder.started_at`` 算（不是窗口创建时间），语句数取
        ``recorder.store.segments()`` 的长度。只由 QTimer 在 GUI 线程调用。
        """
        label = getattr(self, "elapsed_label", None)
        recorder = self.recorder
        if recorder is None or self.start_btn.isEnabled():
            text = "就绪"
        else:
            started = getattr(recorder, "started_at", None)
            seconds = 0 if started is None else max(
                0, int((datetime.now() - started).total_seconds()))
            store = getattr(recorder, "store", None)
            count = len(store.segments()) if store is not None else 0
            text = f"已录制 {seconds // 60:02d}:{seconds % 60:02d} · 语句 {count} 条"
        if label is not None:
            label.setText(text)
        return text

    def _tray_stop(self) -> None:
        """托盘「结束并生成纪要」：复用 _stop() 的后台收尾；空闲时无事可做。

        收尾中 stop_btn 已禁用 —— 再点一次不能再起一个 stop()（会重复补译 + 重复导出）。
        """
        if self._is_recording() and self.stop_btn.isEnabled():
            self._stop()

    def _tray_quit(self) -> None:
        """托盘「退出」：唯一真正的退出入口（先确认 → 收录音 → 收托盘 → quit）。

        退出会中止后台任务（录音 / 标注 / 纪要生成），所以必须显式确认；确认后先
        给录音一个收尾机会（最多 QUIT_STOP_TIMEOUT 秒），再收掉托盘图标并退出。
        """
        ret = QMessageBox.question(
            self, "退出确认", TRAY_QUIT_CONFIRM,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if ret != QMessageBox.StandardButton.Yes:
            return
        # 置位后：排队中的 finished / diarized 回槽不再弹窗、不再发气泡（正在退出）
        self._quitting = True
        if self._is_recording():
            self._stop_before_quit()
        self._quit_app()

    def _stop_before_quit(self) -> None:
        """退出前的录音收尾：stop() 放后台线程跑，GUI 最多等 QUIT_STOP_TIMEOUT 秒。

        等不到就放弃 —— 收尾线程与标注 / 纪要线程都是 daemon，退出不再被它们拖住
        （初版产物在导出成功时就已落盘，放弃的只是增强项）。
        """
        recorder = self.recorder
        if recorder is None:
            return

        def _safe_stop() -> None:
            try:
                recorder.stop()
            except Exception:
                pass          # 收尾失败也不能阻断退出（退出路径不能把用户锁死）

        worker = threading.Thread(target=_safe_stop, daemon=True)
        worker.start()
        worker.join(QUIT_STOP_TIMEOUT)

    def _quit_app(self) -> None:
        """退出应用：先收托盘 / 浮窗，避免残留图标与隐藏窗口把进程留住。"""
        logger.info("退出应用")
        try:
            self._clip_player.stop()      # 试听还在放：先停，别让音频设备拖着进程
            self._clip_player.close()     # 关掉输出流（播放线程是 daemon，也要主动收）
        except Exception:
            pass
        self._close_fast_diarizer()       # 快速分人子进程（模型几百 MB，别留在内存里）
        self._hide_tray()
        self.subtitle.hide()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    # ------------------------------------------------------------------
    # 崩溃恢复：边录边落盘（JSONL）+ 下次启动询问是否恢复
    # ------------------------------------------------------------------

    def _recording_dir(self) -> Path:
        """录制工作区：``<output_dir>/.recording/``（隐藏目录，已加进 .gitignore）。"""
        return Path(self.settings.output_dir) / RECORDING_DIR

    def _new_journal_store(self, title: str, session_id: str) -> TranscriptStore:
        """为本场录制新建「带日志的 store」。

        日志建不出来（磁盘只读 / 权限 / 目录异常）不得阻断录制：降级成无日志的
        store 照常录，只是丧失崩溃恢复能力（状态栏告警一次）。
        """
        try:
            path = self._recording_dir() / f"rec_{session_id}.jsonl"
            return TranscriptStore(journal=Journal(path, title=title or "未命名会议"))
        except OSError as e:
            self.bridge.status.emit(f"[警告] 无法创建录制日志（本次不支持崩溃恢复）：{e}")
            return TranscriptStore()

    def _finish_journal(self, store) -> None:
        """给本场日志写 footer 并关闭（导出成功后才调用）。

        只在导出成功后写：导出失败时保持「未完成」状态，下次启动还能再恢复一次。
        """
        journal = getattr(store, "journal", None)
        if journal is None:
            return
        try:
            journal.footer()
        except OSError:
            pass
        finally:
            journal.close()

    # ------------------------------------------------------------------
    # 云端识别自检（Groq）：启动时探测，结果常驻界面提示条
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 术语自动学习：会后挖掘 + 会前注入
    # ------------------------------------------------------------------

    def _glossary(self):
        """惰性创建术语库（首次访问才读文件）。"""
        lib = getattr(self, "_glossary_lib", None)
        if lib is None:
            from .glossary import GlossaryLibrary
            lib = GlossaryLibrary()
            self._glossary_lib = lib
        return lib

    def _auto_terms_text(self) -> str:
        """术语库 top N 拼成提示词片段（自动学习那部分；空库返回空串）。"""
        try:
            top = self._glossary().top(30)
        except Exception:
            return ""
        return "，".join(top)

    def _mine_terms_after_meeting(self, store, title: str) -> None:
        """会后后台挖掘术语：LLM 读逐字稿 → 候选术语 → 计入术语库（自动学习）。"""
        if not getattr(self.settings, "auto_terms", True):
            return
        translator = None
        session = getattr(self, "_last_session", None)
        if session is not None:
            translator = session.get("translator")
        if translator is None:
            return
        md = store.to_markdown(title, datetime.now())

        def work():
            try:
                candidates = mine_terms(translator, md)
                lib = self._glossary()
                lib.add_many(candidates)
                if lib.save() and candidates:
                    self.bridge.status.emit(
                        f"术语库已自动更新（+{len(candidates)} 个候选术语，下次会议自动启用）")
            except Exception:
                pass          # 学习失败不影响任何主流程

        threading.Thread(target=work, daemon=True).start()

    def _enable_label_for_last_recording(self) -> None:
        """启动时若发现上一场录音还没标注，启用「标注说话人」按钮。"""
        try:
            found = self._find_last_recording()
        except Exception:
            found = None
        if found and not self._is_recording():
            self.label_btn.setEnabled(True)
            self.label_btn.setToolTip(f"检测到上一场录音：{found[0].name}，可补标注")

    def _start_cloud_check(self) -> None:
        """后台探测云端识别可用性（不阻塞界面，约 1~5 秒）。"""
        threading.Thread(target=self._cloud_check_worker, daemon=True).start()

    def _cloud_check_worker(self) -> None:
        state, text, can_retry = self._probe_cloud()
        self.bridge.cloud_status.emit(state, text, can_retry)

    def _probe_cloud(self) -> tuple[str, str, bool]:
        """探测 Groq 可达性：返回 (state, 提示文案, 是否允许重试)。

        只在 groq 模式下探测；local 模式没有云端依赖，直接返回隐藏提示。
        """
        settings = self.settings
        provider = (getattr(settings, "asr_provider", "local") or "local")
        if provider == "deepgram":
            key = (getattr(settings, "deepgram_api_key", "") or "").strip()
            if not key:
                return ("error",
                        "未配置 DEEPGRAM_API_KEY：将回退到其他识别引擎（字幕可能变慢）。"
                        "到 console.deepgram.com 免费注册（送 $200 额度、不用绑卡），"
                        "把 key 填进配置后重启程序。", False)
            return "hidden", "", False        # Deepgram key 已配：不额外探测（省一个请求）
        if provider != "groq":
            return "hidden", "", False        # local / sensevoice：无云端依赖
        key = (getattr(settings, "groq_api_key", "") or "").strip()
        if not key:
            return ("error",
                    "未配置 GROQ_API_KEY：当前使用本地识别（较慢）。"
                    "想用低延迟云端识别：到 console.groq.com 免费注册，"
                    "把 key 填入配置后重启程序。", False)
        return probe_groq(key)

    def _on_cloud_status(self, state: str, text: str, can_retry: bool) -> None:
        """自检结果回到 GUI 线程：更新提示条（可重试时补一句操作提示）。"""
        if state == "hidden" or not text:
            self.cloud_banner.setVisible(False)
            self.recheck_btn.setVisible(False)
            return
        self.cloud_banner.setProperty("state", state)
        self.cloud_banner.setText(text)
        self.cloud_banner.setVisible(True)
        self.recheck_btn.setVisible(bool(can_retry))
        # 改了 state 属性必须重新 polish，QSS 才会套用新配色
        self.cloud_banner.style().unpolish(self.cloud_banner)
        self.cloud_banner.style().polish(self.cloud_banner)

    def _recheck_cloud(self) -> None:
        """「重新检测」入口：清掉旧提示后重新探测。"""
        self.cloud_banner.setVisible(False)
        self.recheck_btn.setVisible(False)
        self._start_cloud_check()

    def _scan_pending_journals(self) -> list[Path]:
        """启动时扫描「未完成」的录制日志（无 footer）。

        只统计**有实际内容**的日志（至少一条语句）：没有语句的残缺日志（点开始
        记录后立刻退出、或整场一句没识别出来）恢复出来也是空文件，弹窗询问只会
        让人困惑 → 直接归档成 .abandoned.jsonl。
        """
        pending: list[Path] = []
        try:
            for path in sorted(self._recording_dir().glob("rec_*.jsonl")):
                if not path.is_file() or journal_finished(path):
                    continue
                try:
                    has_segment = any('"t": "add"' in line or '"t":"add"' in line
                                      for line in path.read_text(encoding="utf-8").splitlines())
                except OSError:
                    continue
                if has_segment:
                    pending.append(path)
                else:
                    self._abandon_journal(path)
        except OSError:
            return []
        return pending

    def _check_recovery(self) -> None:
        """询问是否恢复启动快照里的未完成会议（只问一次，且不含本场录制）。"""
        pending = list(getattr(self, "_pending_journals", []))
        self._pending_journals = []
        if not pending:
            return
        path = pending[0]
        title, started_at = journal_meta(path)
        when = f"{started_at:%Y-%m-%d %H:%M}" if started_at else "时间未知"
        ret = QMessageBox.question(
            self, "检测到未完成的会议",
            f"检测到上次会议未正常结束（{title or path.stem} · {when}）。\n是否恢复并生成纪要？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if ret != QMessageBox.StandardButton.Yes:
            self._abandon_journal(path)
            return
        self.status.setText(f"正在恢复上次会议（{title or path.stem}）…")
        # 回放 + 纪要生成可能几秒到几十秒（要调翻译接口）：放后台线程，GUI 不冻结
        threading.Thread(target=self._recover_journal, args=(path,), daemon=True).start()

    def _abandon_journal(self, path: Path) -> None:
        """用户选择不恢复：改名成 .abandoned.jsonl，之后启动不再提示（原文件保留可找回）。"""
        try:
            if path.exists():
                path.rename(path.with_suffix(".abandoned.jsonl"))
        except FileNotFoundError:
            pass                      # 已被归档/被清理：不是问题，别报警
        except OSError as e:
            self.status.setText(f"[警告] 无法归档未完成日志：{e}")

    def _recover_journal(self, path: Path) -> None:
        """后台恢复：回放日志 → 重建 store → 导出逐字稿/纪要 → 写 footer。

        翻译接口不可用（未配置 / 构造失败）降级为占位纪要，逐字稿照常产出 ——
        恢复的价值主要在会议内容本身，不能因为纪要模型挂了就整场丢掉。
        """
        try:
            title, started_at, store = load_journal(path)
            try:
                translator = Translator(self.settings)
            except Exception:
                translator = None          # 降级：export_all 会写占位纪要
            transcript_path, minutes_path = export_all(
                store, self.settings, title or path.stem, started_at,
                translator=translator)
            write_footer(path)             # 恢复完成：标记已落盘，下次启动不再询问
            self.bridge.recovered.emit(
                True, f"已恢复上次会议：\n逐字稿：{transcript_path}\n纪要：{minutes_path}")
        except Exception as e:
            self.bridge.recovered.emit(False, f"恢复失败：{e}")

    def _on_recovered(self, ok: bool, msg: str) -> None:
        """恢复结果回到 GUI 线程：更新状态栏 + 提示（弹框只能在主线程）。"""
        self.status.setText("已恢复上次会议" if ok else "恢复失败")
        if ok:
            QMessageBox.information(self, "恢复完成", msg)
        else:
            QMessageBox.critical(self, "恢复失败", msg)

    def _probe_capture(self) -> AudioCapture | None:
        """按 .env 的 AUDIO_SOURCE（默认 both）探测一次设备，成功返回可复用的实例。

        构造 ``AudioCapture`` 只解析设备、不打开音频流，因此探测不会占住设备；
        实例直接交给 ``Recorder`` 复用，避免「录到一半才发现设备不可用」。
        设备不可用（被占用 / 无麦克风 / 无 WASAPI）→ 弹框并返回 ``None``。
        """
        source = getattr(self.settings, "audio_source", "both") or "both"
        try:
            return AudioCapture(source=source)
        except CaptureError as e:
            QMessageBox.critical(self, "启动失败", f"音频源不可用：{e}")
            return None

    def _start(self):
        """开始录制：设备探测留在 GUI 线程（快），重型引擎初始化 + 录制放后台线程。

        Recorder 首次导入要加载 faster-whisper/av/torch（实测 3~13 秒），在 GUI
        线程里做会让窗口「点了没反应」；这里只切按钮状态并提示，初始化在后台完成。
        """
        capture = self._probe_capture()
        if capture is None:
            return
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._set_recording_state(True)
        self._reset_voiceprints()
        self.status.setText("正在准备识别引擎…")
        if not self._title_edited:
            self.title_input.setText(datetime.now().strftime("%Y-%m-%d %H:%M"))
        title = self.title_input.text().strip()
        # 术语在 GUI 线程读完（控件只能在主线程碰），再换成「本场配置」：其余字段原样，
        # 只把 asr_prompt 换成合并结果。术语为空 → 直接沿用 self.settings（零行为变化）。
        terms = self.terms_input.text()
        base_prompt = getattr(self.settings, "asr_prompt", "") or ""
        merged_prompt = merge_asr_prompt(base_prompt, terms)
        if getattr(self.settings, "auto_terms", True):
            merged_prompt = merge_asr_prompt(merged_prompt, self._auto_terms_text())
        # 纠错表挂到本场配置上（Recorder 的 _apply_learned_corrections 从这取）
        from .glossary import CorrectionTable
        try:
            setattr(run_settings, "_correction_table", CorrectionTable())
        except Exception:
            pass
        run_settings = self.settings
        if merged_prompt != base_prompt:
            run_settings = dataclasses.replace(self.settings, asr_prompt=merged_prompt)

        def _boot():
            try:
                _ensure_heavy(run_settings.diarize_enabled)
                translator = Translator(run_settings)
            except Exception as e:
                self.bridge.finished.emit(False, f"启动失败：{e}")
                return
            diarizer = None
            if run_settings.diarize_enabled:
                try:
                    diarizer = Diarizer(run_settings)
                except Exception as e:
                    # 预期内（未配 HF_TOKEN）与非预期（模型下载/网络异常）一律降级继续：
                    # Qt 槽内异常外冒会直接终止进程（qFatal），不能让它冒出去。
                    self._warn_diarizer_unavailable(e)
            try:
                session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
                store = self._new_journal_store(title, session_id)
                self.recorder = Recorder(
                    run_settings, session_id=session_id, capture=capture,
                    translator=translator,
                    diarizer=diarizer,
                    audio_source=getattr(run_settings, "audio_source", "both"),
                    store=store)
                self.recorder.on_segment(self.bridge.segment.emit)
                self.recorder.on_update(self.bridge.update.emit)
                self.recorder.on_status(self.bridge.status.emit)
            except Exception as e:
                self.bridge.finished.emit(False, f"启动失败：{e}")
                return
            # 只记引用，audio/started_at 在 start() 之后才存在 → 用的时候再取
            self._last_session = {"store": store, "title": title,
                                  "recorder": self.recorder, "translator": translator}
            self.bridge.status.emit("开始录制（等待语音…）")
            logger.info("录制线程启动：session=%s（标题长度 %d 字）", session_id, len(title))
            self.recorder.start(title)

        threading.Thread(target=_boot, daemon=True).start()

    def _fit_to_screen(self) -> None:
        """初始窗口尺寸钳制到屏幕可用区域（高 DPI/小屏时不再超出屏幕）。"""
        want_w, want_h = 600, 680
        screen = self.screen()
        if screen is not None:
            avail = screen.availableGeometry()
            want_w = max(420, min(want_w, int(avail.width() * 0.9)))
            want_h = max(380, min(want_h, int(avail.height() * 0.9)))
            self.resize(want_w, want_h)
            self.move(avail.x() + (avail.width() - want_w) // 2,
                      avail.y() + max(0, (avail.height() - want_h) // 2))
        else:
            self.resize(want_w, want_h)

    def _preload_engine(self) -> None:
        """后台预热重型依赖：把「点开始记录」的等待从 ~6 秒压到 ~1 秒。"""
        try:
            _ensure_heavy(self.settings.diarize_enabled)
            # 预热 silero VAD（加载 ONNX，约 0.2 秒）：只放在预热阶段，
            # 不进点击路径，否则测试里（依赖被打桩时）会白等模型加载
            from .vad import UtteranceBuffer
            UtteranceBuffer()
        except Exception:
            pass          # 预热失败不影响使用：首次点击时还会再试一次

    def _mark_title_edited(self, _text: str = "") -> None:
        """用户手动改过会议名：之后不再用时间自动覆盖。"""
        self._title_edited = True

    def _warn_diarizer_unavailable(self, e: Exception) -> None:
        QMessageBox.warning(self, "说话人功能不可用", f"{e}\n\n将继续记录，但无法区分说话人。")

    def _sync_subtitle_names(self) -> None:
        """把「名字解析器」接到字幕浮窗上（幂等）：块头行实时走 store.display_name。

        recorder 每场录制新建（store 随之新建），所以不能只在构造窗口时设一次：
        在每条语句到达时懒同步，改名时再同步一次。两处都在 GUI 线程，改 Qt
        属性安全。
        """
        store = getattr(self.recorder, "store", None)
        if store is not None:
            self.subtitle.name_resolver = store.display_name

    def _on_segment(self, seg):
        self._sync_subtitle_names()        # 新块的头行也按最新名字渲染
        name = self.recorder.store.display_name(seg.speaker)
        self.subtitle.show_segment(seg, name)

    def _on_update(self, seg):
        """译文到达（第二阶段）：交给面板按 seq 原地替换，不新增块。"""
        self._sync_subtitle_names()
        name = self.recorder.store.display_name(seg.speaker)
        self.subtitle.update_segment(seg, name)

    def _on_status(self, msg):
        # 超长报错（含不可断行的文件路径）只显示前 160 字：避免刷屏，也避免把窗口撑宽
        text = str(msg or "")
        if len(text) > 160:
            text = text[:160] + "…"
        self.status.setText(text)

    def _refresh_speakers(self):
        # 命名指引：有标签就隐藏，没有就显示（放在最前，不受后面提前返回影响）
        if getattr(self, "speaker_hint", None) is not None:
            self.speaker_hint.setVisible(
                not self.recorder or not self.recorder.store.speakers())
        if not self.recorder:
            return
        # 用户正在单元格里打字时跳过本轮：重设 item 会把编辑框文本清空（实测
        # 输入 "张三" → 变空串），下一次提交就成了「把名字清掉」，还会把改名
        # 事件广播成空名字。宁可晚 5 秒刷新，也不能吃掉用户正在输入的字。
        if self.speaker_table.state() == QAbstractItemView.State.EditingState:
            return
        self.speaker_table.blockSignals(True)
        speakers = self.recorder.store.speakers()
        self.speaker_table.setRowCount(len(speakers))
        for i, sp in enumerate(speakers):
            self.speaker_table.setItem(i, 0, QTableWidgetItem(sp.label))
            self.speaker_table.setItem(i, 1, QTableWidgetItem(sp.name))
        self.speaker_table.blockSignals(False)

    def _rename_speaker(self, item):
        """表格里改名字：写 store → 回填整场已显示的字幕 → 广播给 recorder。

        三件事的顺序有讲究：先落 store（后面两步都以它为准），再重渲染字幕
        （用户立刻看到「整场都改成新名字」），最后广播改名事件 —— 那是人工确认
        过的声纹标签归属，声纹学习（A2）要拿它当正样本。
        """
        if item.column() != 1 or not self.recorder:
            return
        label_item = self.speaker_table.item(item.row(), 0)
        if label_item is None:
            return
        label, name = label_item.text(), item.text()
        store = self.recorder.store
        before = store.display_name(label)
        store.set_speaker_name(label, name)
        if store.display_name(label) == before:
            # itemChanged 也会因「程序性重设 / 只改格式」触发：名字没变就别白刷新，
            # 更别给声纹学习喂重复样本
            return
        # ① 已显示的块立刻换名字（只重渲染头行：正文、块数、滚动位置都不动）
        self._sync_subtitle_names()
        refresh = getattr(self.subtitle, "refresh_names", None)
        if callable(refresh):
            refresh()
        # ② 改名 = 「这个声纹标签就是这个人」，交给 recorder 广播（只广播，不做逻辑）
        emit = getattr(self.recorder, "emit_speaker_renamed", None)
        if callable(emit):
            emit(label, name)
        # ③ 声纹学习：新名字入库；若与本次自动匹配的建议不同，还要剔除那条误样本
        self._learn_rename(label, name)

    def _enter_background(self) -> None:
        """结束录制后收起界面：字幕浮窗关掉，主窗口收进托盘，整理在后台静默进行。

        字幕浮窗一旦停止录制就再也没有新字幕 —— 留在桌面上只会挡住别的工作；
        主窗口收起后，快速认人 / 生成纪要 / 写文件全在后台线程跑，完成时只用
        托盘气泡提示（不弹模态框抢焦点）。

        只在 GUI 线程调用（``_stop()`` 开头）。没有托盘（远程会话 / 桌面 shell 重启）
        时**不**收主窗口：否则用户连怎么叫回来都不知道。
        """
        try:
            self.subtitle.hide()
        except Exception:
            pass          # 浮窗异常不能影响收尾主流程
        if not getattr(self.settings, "background_after_stop", True):
            return
        tray = getattr(self, "tray", None)
        visible = getattr(tray, "isVisible", None)
        if tray is None or not (visible() if callable(visible) else True):
            return
        self._hidden_to_tray = True
        self.hide()
        logger.info("界面收进托盘（后台整理中）：窗口已隐藏")
        self._tray_notify("会议已结束", BACKGROUND_HINT)

    def _stop(self):
        if not self.recorder:
            return
        logger.info("用户点了「结束」：开始收尾（补译 + 生成纪要）")
        self.stop_btn.setEnabled(False)
        self.status.setText("正在收尾（补译 + 生成纪要）…")
        # 先收起界面再开线程：用户点完「结束」就腾出桌面（后台静默整理）
        self._enter_background()
        # Qt 控件只能在 GUI 线程访问：标题在主线程取值、recorder 取快照，
        # finish() 线程内不再触碰任何控件，也不再动态查 self.recorder。
        title_hint = self.title_input.text().strip()
        recorder = self.recorder

        def finish():
            # recorder.stop() 也必须在 try 内（审查 New-6）：收尾失败（采集/标注线程
            # 异常等）若在 try 之外冒出，finished 信号永不发射 —— UI 卡在「正在收尾…」
            # 且两个按钮全禁用，用户既等不到结果也无法重试。与 export_all 共用兜底：
            # 任何异常都收敛成 finished(False, …) → 槽内恢复按钮 + 弹失败提示。
            try:
                recorder.stop()
                title = title_hint or recorder.title or "未命名会议"
                started_at = recorder.started_at or datetime.now()
                # 导出前先快速认人（1~3 分钟）：这样逐字稿**和纪要**一次成型就带人名，
                # 不必等会后那轮 75 分钟的 pyannote 再重导一遍（重导还要再调一次 LLM）
                self._fast_identify_result = self._fast_identify(recorder)
                transcript_path, minutes_path = export_all(
                    recorder.store, self.settings, title, started_at,
                    translator=recorder.translator)
                _log_translator_usage(recorder.translator)
                # 导出成功 = 本场已完整落盘：写 footer 关账，下次启动不再提示恢复
                self._finish_journal(recorder.store)
                self.bridge.finished.emit(True,
                    f"已生成：\n逐字稿：{transcript_path}\n纪要：{minutes_path}")
            except Exception as e:
                self.bridge.finished.emit(False, f"导出失败：{e}")
                return
            # 会后自动学习：从逐字稿挖掘术语（后台线程，不影响任何流程）
            try:
                self._mine_terms_after_meeting(recorder.store, title)
            except Exception:
                pass
                return        # 初版产物都没出：不再做会后标注（改不了产物）
            # 初版产物已落盘 → 再起后台线程补说话人（失败只告警，产物保持原样）
            self._maybe_offline_diarize(recorder, title, started_at)

        threading.Thread(target=finish, daemon=True).start()

    # ------------------------------------------------------------------
    # 会后离线说话人标注：初版产物出完 → 整场音频跑 pyannote → 覆盖导出
    # ------------------------------------------------------------------

    def _offline_diarize_allowed(self) -> bool:
        """是否该跑会后标注：需要 HF token，且实时/离线开关至少一个开着。

        开会上实时标注通常是关掉的（.env 里 DIARIZE_ENABLED=false，太慢），所以
        真正的开关是 OFFLINE_DIARIZE（默认 true）；没有 token 就没有模型，直接跳过。
        """
        settings = self.settings
        if not (getattr(settings, "hf_token", "") or "").strip():
            return False
        return bool(getattr(settings, "diarize_enabled", False)
                    or getattr(settings, "offline_diarize", True))

    def _maybe_offline_diarize(self, recorder, title: str, started_at: datetime) -> None:
        """初版产物已导出 → 起 daemon 线程补标注（不阻塞 GUI、不阻塞用户）。

        只在 finish() 线程里调用：此时 recorder 已 stop、录音文件已封口。
        """
        if getattr(self, "_fast_identify_result", None):
            # 快速认人已经分好说话人（且认出了熟人）：不必再花 1 倍会议时长跑全量
            # pyannote。要精修可把 FAST_DIARIZE 关掉，或在界面上手动重跑「标注说话人」。
            self.bridge.status.emit(FAST_DIARIZE_DONE.format(**self._fast_identify_result))
            return
        if not self._offline_diarize_allowed():
            return
        audio = getattr(recorder, "audio_path", None)
        try:
            has_audio = audio is not None and Path(audio).is_file()
        except OSError:
            has_audio = False
        if not has_audio:
            self.bridge.status.emit(OFFLINE_NO_AUDIO)
            return
        # 先报状态再起线程：标注要跑几十分钟，用户得知道产物还会再更新一次
        self.bridge.status.emit(OFFLINE_DIARIZE_STATUS)
        # daemon：程序退出时直接放弃标注（产物是增强项，不值得拦住退出）
        threading.Thread(target=self._offline_diarize_worker,
                         args=(recorder, Path(audio), title, started_at),
                         daemon=True).start()

    # ------------------------------------------------------------------
    # 说话人标注（独立动作）：可随时重跑、可指定人数、重启后能补上一场
    # ------------------------------------------------------------------

    def _find_last_recording(self) -> tuple[Path, Path] | None:
        """找最近一场的 (wav, jsonl)：用于「重启后补标注」。没有则 None。"""
        try:
            wavs = sorted(self._recording_dir().glob("rec_*.wav"),
                          key=lambda p: p.stat().st_mtime, reverse=True)
        except OSError:
            return None
        for wav in wavs:
            journal = self._pair_journal(wav)
            if journal is None:
                continue
            try:
                if any('"t": "add"' in line or '"t":"add"' in line
                       for line in journal.read_text(encoding="utf-8").splitlines()):
                    return wav, journal
            except OSError:
                continue
        return None

    def _label_speakers(self) -> None:
        """主入口：**复核 / 标注发言人**（选会议 → 分人 → 一位一张卡 → 听声音填名字）。

        流程：
        1. 本场已有声纹标签（SPEAKER_xx）→ 直接开复核面板；
        2. 还没有 → 跑**快速分人**（回合级声纹 + 常驻子进程，通常 10~60 秒，状态栏带
           进度），出结果自动弹面板；
        3. 快速分人不出来（没配 HF_TOKEN / 模型不可用 / 失败）→ 才问要不要改跑
           **全量精修**（pyannote，0.5~1.5 倍会议时长），或退回逐句手工标注。
        """
        store = self._resolve_store_for_labeling()
        if store is None:
            return
        segs = store.segments()
        if not segs:
            self.status.setText("这场没有逐字稿内容，无法标注")
            return
        if self._has_speaker_labels(store):
            self._open_label_dialog()
            return
        audio = self._audio_for_store(store)
        if audio is None:
            self.status.setText("找不到这场会议的录音，只能用逐句标注")
            self._label_segments_by_hand(store)
            return
        if bool(getattr(self.settings, "fast_diarize", True)):
            self._run_fast_label_job(audio, store)
            return
        self._ask_full_label(store, audio)

    def _run_fast_label_job(self, audio: Path, store) -> None:
        """后台跑快速分人（回合级声纹，10~60 秒）：界面不卡，状态栏带进度。"""
        self._pending_label_store = store
        self.label_btn.setEnabled(False)
        self.label_btn.setText("分人中…")
        self.status.setText(FAST_LABEL_STATUS)
        session = getattr(self, "_last_session", None) or {}
        title = session.get("title") or "未命名会议"
        started_at = session.get("started_at") or datetime.now()

        def worker() -> None:
            msg = "快速分人失败（可能缺 HF_TOKEN / 声纹模型不可用）"
            try:
                result = self._fast_diarize_store(audio, store)
            except Exception as e:            # 兜底：任何异常都得让按钮回来
                logger.exception("快速分人线程异常")
                result = None
                msg = f"快速分人出错：{e}"
            if not result:
                self.bridge.fast_label_failed.emit(msg)
                return
            try:
                # 逐字稿本地重写（零 token）；纪要只就地换人名，不重新调 LLM
                self._reexport_local(store, title, started_at)
            except Exception as e:
                logger.warning("快速分人后重导失败：%s", e)
            self.bridge.diarized.emit(True, FAST_LABEL_DONE.format(**result))

        threading.Thread(target=worker, name="fast-label", daemon=True).start()

    def _on_fast_label_failed(self, msg: str) -> None:
        """GUI 线程：快速分人失败 → 问要不要改跑全量精修（很慢），或逐句标注。"""
        try:
            self.label_btn.setText("复核发言人")
            self.label_btn.setEnabled(True)
        except AttributeError:
            pass
        self.status.setText(msg)
        store = getattr(self, "_pending_label_store", None)
        if store is None:
            return
        audio = self._audio_for_store(store)
        if audio is None:
            self._label_segments_by_hand(store)
            return
        self._ask_full_label(store, audio, reason=msg)

    def _ask_full_label(self, store, audio: Path, reason: str = "") -> None:
        """兜底：问要不要跑全量 pyannote 精修（0.5~1.5 倍会议时长），否则逐句标注。"""
        head = f"{reason}\n\n" if reason else ""
        answer = QMessageBox.question(
            self, "按声纹标注发言人",
            head + "要改用**全量精修**（pyannote 聚类）吗？\n\n"
            "精修很慢：约会议时长的 0.5~1.5 倍（16 分钟的会要 8~24 分钟），"
            "后台运行，完成后会自动弹出命名面板。\n"
            "选「否」＝ 对照逐字稿逐句手工指定发言人（马上开始）。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            session = getattr(self, "_last_session", None) or {}
            title = session.get("title") or "未命名会议"
            started_at = session.get("started_at") or datetime.now()
            self._run_label_job(audio, store, title, started_at, None,
                                session.get("translator"))
            return
        self._label_segments_by_hand(store)

    def _has_speaker_labels(self, store) -> bool:
        """本场是否已由声纹分出说话人（有 SPEAKER_xx 标签即算）。"""
        return any((sp.label or "").strip() for sp in store.speakers())

    def _audio_for_store(self, store) -> Path | None:
        """找这场会议对应的 wav（当前会话优先，其次按日志文件名 / mtime 配对）。"""
        session = getattr(self, "_last_session", None) or {}
        guess = getattr(session.get("recorder"), "audio_path", None)
        if guess and Path(guess).is_file():
            return Path(guess)
        journal = getattr(store, "journal", None)
        if journal is None:
            return None
        wav = Path(journal.path).with_suffix(".wav")
        if wav.is_file():
            return wav
        # 日志与音频文件名可能差几秒：取 mtime 最接近的录音（_pair_journal 的反向匹配）
        try:
            mtime = Path(journal.path).stat().st_mtime
        except OSError:
            return None
        best: tuple[float, Path] | None = None
        try:
            candidates = list(self._recording_dir().glob("rec_*.wav"))
        except OSError:
            return None
        for cand in candidates:
            paired = self._pair_journal(cand)
            if paired is None or Path(paired).resolve() != Path(journal.path).resolve():
                continue
            try:
                delta = abs(cand.stat().st_mtime - mtime)
            except OSError:
                continue
            if best is None or delta < best[0]:
                best = (delta, cand)
        return best[1] if best else None

    def _label_segments_by_hand(self, store) -> None:
        """兜底：对照逐字稿逐句指定发言人（不依赖声纹）。"""
        known = [sp.name or sp.label for sp in store.speakers()]
        known = [n for n in dict.fromkeys(known) if n]
        dlg = SegmentLabelDialog(store.segments(), known_names=known, parent=self,
                                 display_resolver=store.display_name)
        if not dlg.exec():
            return
        self._apply_manual_speakers(store, dlg.assignments)

    def _labeling_candidates(self) -> list[dict]:
        """可以拿来「复核发言人」的会议：当前场次（若有）排最前，后面是**所有**历史场次。

        历史场次的 store 等到真选中了再读（一场几百 KB，全部载入没必要）。
        “当前场次” = ``_last_session``（刚录完的那场，或上一次选中的历史场次）。
        """
        out: list[dict] = []
        session = getattr(self, "_last_session", None) or {}
        cur_store = session.get("store")
        cur_jsonl = getattr(getattr(cur_store, "journal", None), "path", None)
        if cur_store is not None and cur_store.segments():
            speakers = cur_store.speakers()
            started = session.get("started_at")
            out.append({
                "store": cur_store,
                "jsonl": Path(cur_jsonl) if cur_jsonl else None,
                "title": session.get("title") or "未命名会议",
                "when": started.strftime("%m-%d %H:%M") if started else "",
                "segments": len(cur_store.segments()),
                "labels": len(speakers),
                "named": sum(1 for sp in speakers if (sp.name or "").strip()),
                "current": True,
            })
        for p in self._list_past_recordings():
            if cur_jsonl is not None:
                try:
                    if Path(p["jsonl"]).resolve() == Path(cur_jsonl).resolve():
                        continue           # 当前场次已经列在最前面
                except OSError:
                    pass
            out.append({"store": None, "jsonl": p["jsonl"], "wav": p["wav"],
                        "title": p["title"], "when": p["when"],
                        "segments": p["segments"], "labels": p["labels"],
                        "named": p["named"], "current": False})
        return out

    @staticmethod
    def _candidate_label(index: int, item: dict) -> str:
        """选择框里一行：标题 · 时间 · 句数 · 说话人标注进度（当前场次标尾巴上）。"""
        if item.get("labels"):
            state = f"声纹 {item.get('named', 0)}/{item['labels']} 位已命名"
        else:
            state = "未分说话人"
        tail = " · ← 当前场次" if item.get("current") else ""
        return (f"{index + 1}. {item['title']} · {item['when']} · "
                f"{item['segments']} 句 · {state}{tail}")

    def _choose_meeting_for_labeling(self) -> dict | None:
        """让用户选要复核的会议（只有一场就直接用它，不弹窗）。"""
        candidates = self._labeling_candidates()
        if not candidates:
            self.status.setText("没有可复核的会议记录（先录一场会议）")
            return None
        if len(candidates) == 1:
            return candidates[0]
        labels = [self._candidate_label(i, c) for i, c in enumerate(candidates)]
        chosen, ok = QInputDialog.getItem(
            self, "复核发言人", "选择要复核的会议（当前场次排第一）：",
            labels, 0, False)
        if not ok or not chosen:
            return None
        try:
            return candidates[labels.index(str(chosen))]
        except ValueError:
            return None

    def _load_labeling_candidate(self, pick: dict):
        """把选中的会议变成「当前会话」并返回它的 store（读不出来 → None）。"""
        store = pick.get("store")
        if store is not None:
            return store
        try:
            title, started_at, store = load_journal(pick["jsonl"], attach_journal=True)
        except Exception as e:
            self.status.setText(f"读取会议记录失败：{e}")
            return None
        self._last_session = {"store": store, "title": title,
                              "started_at": started_at or datetime.now(),
                              "recorder": None, "translator": None}
        logger.info("复核发言人：选中历史会议 %s（%s 句）", title, len(store.segments()))
        return store

    def _resolve_store_for_labeling(self):
        """要复核的 store：让用户选一场会议（当前场次或任意历史场次）。"""
        pick = self._choose_meeting_for_labeling()
        if pick is None:
            return None
        return self._load_labeling_candidate(pick)

    def _apply_manual_speakers(self, store, assignments: dict[int, str]) -> None:
        """手工标注结果：写 store/日志 → 回填字幕 → 异步重导产物。"""
        if not assignments:
            self.status.setText("没有改动")
            return
        by_seq = {s.seq: s for s in store.segments()}
        for seq, name in assignments.items():
            seg = by_seq.get(seq)
            if seg is None:
                continue
            seg.speaker = name
            store.register_label(name)
            if getattr(store, "journal", None) is not None:
                store.update(seq, speaker=name)
        self._sync_subtitle_names()
        refresh = getattr(self.subtitle, "refresh_names", None)
        if callable(refresh):
            refresh()
        self._refresh_speakers()
        self.status.setText(f"已标注 {len(assignments)} 句的发言人，产物正在更新…")
        if not self.isVisible():
            self._tray_notify("发言人已标注", f"{len(assignments)} 句已更新")
        self._re_export_current(len(assignments))

    def _re_export_current(self, changed: int = 0) -> None:
        """把当前 store 重新导出（本地版：重写逐字稿 + 纪要里就地换人名，零 token）。"""
        store = self._current_store()
        session = getattr(self, "_last_session", None)
        if store is None or session is None:
            return
        self._reexport_local(store, session.get("title") or "未命名会议",
                             session.get("started_at") or datetime.now())

    def _auto_label_speakers(self) -> None:
        """可选：按声音自动聚类分组（慢），完成后会自动打开标注窗口改名。"""
        self._label_speakers_auto()

    def _label_speakers_last_session(self) -> None:
        """托盘菜单「复核发言人（听声音）」：和主界面按钮同一条路（可挑历史场次）。"""
        self._label_speakers()

    def _label_speakers_auto(self) -> None:
        """老的自动聚类流程（选会议 → 人数 → 子进程标注 → 面板）。"""
        session = getattr(self, "_last_session", None)
        audio_guess = getattr(session.get("recorder"), "audio_path", None) if session else None
        if audio_guess and Path(audio_guess).is_file():
            recorder = session["recorder"]
            audio_path, store = Path(audio_guess), session["store"]
            title = session.get("title") or getattr(recorder, "title", "") or "未命名会议"
            started_at = getattr(recorder, "started_at", None) or datetime.now()
            num = self._ask_speaker_count()
            if num is None:
                return
            self._run_label_job(audio_path, store, title, started_at, num,
                                (session or {}).get("translator"))
            return
        past = [p for p in self._list_past_recordings() if p.get("wav") is not None]
        if not past:
            self.status.setText("没有可标注的录音（需要先录一场会议）")
            return
        labels = [f"{i + 1}. {p['title']} · {p['when']} · {p['segments']} 句"
                  + (" · 已标声纹" if p["labels"] else " · 未标注")
                  for i, p in enumerate(past)]
        chosen, ok = QInputDialog.getItem(self, "选择会议",
                                          "选择要自动分组的会议：", labels, 0, False)
        if not ok or not chosen:
            return
        try:
            idx = labels.index(str(chosen))
        except ValueError:
            return
        pick = past[idx]
        try:
            title, started_at, store = load_journal(pick["jsonl"], attach_journal=True)
        except Exception as e:
            self.status.setText(f"读取会议记录失败：{e}")
            return
        self._last_session = {"store": store, "title": title,
                              "started_at": started_at or datetime.now(),
                              "recorder": None, "translator": None}
        num = self._ask_speaker_count()
        if num is None:
            return
        self._run_label_job(pick["wav"], store, title,
                            started_at or datetime.now(), num, None)

    def _ask_speaker_count(self) -> int | None:
        """提问人数（0=自动）；取消返回 None。"""
        num, ok = QInputDialog.getInt(
            self, "说话人数量", "本场有几个人说话？（0 = 自动检测）", 0, 0, 12)
        return int(num) if ok else None

    def _run_label_job(self, audio_path, store, title, started_at, num,
                       translator) -> None:
        self.label_btn.setEnabled(False)
        self.label_btn.setText("标注中…")
        self.status.setText("正在标注说话人（约 0.5~1.5 倍会议时长，可关闭窗口后台继续）…")
        threading.Thread(target=self._label_worker,
                         args=(audio_path, store, title, started_at,
                               num or None, translator),
                         daemon=True).start()

    def _list_past_recordings(self) -> list[dict]:
        """历史会议清单（日志里有逐字稿内容的场次，按时间倒序）。

        以**日志**为准列（而不是以 wav 为准）：关掉 SAVE_AUDIO、或录音被移走的场次
        也能选来复核发言人，只是面板里没有试听按钮；反而当半途崩掉的空壳日志
        （名字里带 abandoned）不列。
        """
        out: list[dict] = []
        try:
            entries = sorted(self._recording_dir().glob("rec_*.jsonl"),
                             key=lambda p: p.stat().st_mtime, reverse=True)
        except OSError:
            return out
        for journal in entries:
            if "abandoned" in journal.name:
                continue
            try:
                j_title, j_started, j_store = load_journal(journal)
            except (OSError, ValueError):
                continue
            segs = j_store.segments()
            if not segs:
                continue                    # 空场次（没识别出任何句子）不列
            speakers = j_store.speakers()
            out.append({"wav": self._pair_wav(journal), "jsonl": journal,
                        "title": j_title or journal.stem,
                        "when": (j_started.strftime("%m-%d %H:%M") if j_started else ""),
                        "started": j_started,
                        "segments": len(segs), "labels": len(speakers),
                        "named": sum(1 for sp in speakers if (sp.name or "").strip())})
        # 按**会议开始时间**倒序（文件 mtime 会被事后改动打乱：重新标注、拷备份）
        out.sort(key=lambda r: r.get("started") or datetime.min, reverse=True)
        return out

    def _pair_wav(self, journal: Path) -> Path | None:
        """找日志配对的 wav：同名优先，其次 mtime 最接近且在 5 分钟内。

        （`_pair_journal` 的反向；历史版本日志与音频各取 datetime.now()，
        同名会差 1 秒，长会里两边 mtime 还能差 1 分钟。）"""
        exact = journal.with_suffix(".wav")
        if exact.is_file():
            return exact
        try:
            mtime = journal.stat().st_mtime
        except OSError:
            return None
        best, best_gap = None, float("inf")
        try:
            for wav in self._recording_dir().glob("rec_*.wav"):
                try:
                    gap = abs(wav.stat().st_mtime - mtime)
                except OSError:
                    continue
                if gap < best_gap:
                    best, best_gap = wav, gap
        except OSError:
            return None
        return best if best is not None and best_gap <= 300 else None

    def _pair_journal(self, wav: Path) -> Path | None:
        """找 wav 配对的日志：先按同名；找不到就取 mtime 最接近的日志（5 分钟内）。

        历史版本里日志与音频分别取 datetime.now()，同名会差 1 秒；而长会里 wav
        的 mtime 是「录音结束时刻」、日志是「最后事件时刻」，两者可能差 1 分钟
        （实测 85 分钟会议差了 60 秒）→ 取最接近者，并给 5 分钟上限防误配。
        """
        exact = wav.with_suffix(".jsonl")
        if exact.is_file():
            return exact
        try:
            mtime = wav.stat().st_mtime
        except OSError:
            return None
        best, best_gap = None, float("inf")
        try:
            for j in self._recording_dir().glob("rec_*.jsonl"):
                try:
                    gap = abs(j.stat().st_mtime - mtime)
                except OSError:
                    continue
                if gap < best_gap:
                    best, best_gap = j, gap
        except OSError:
            pass
        return best if best is not None and best_gap <= 300 else None

    def _run_diarizer_subprocess(self, audio_path: Path, num_speakers: int | None,
                                 timeout: float,
                                 extra_args: list[str] | None = None) -> dict:
        """在独立进程里跑标注（Qt 进程内加载 pyannote 会段错误，实测崩溃）。

        ``extra_args``：透传给子进程的参数（快速模式的 ``--fast`` / ``--spans`` /
        ``--first-index`` 从这里进）。

        返回 {"spans": [...], "embeddings": {...}}；失败抛 RuntimeError（带原因）。
        """
        import json
        import os
        import subprocess
        import sys
        import tempfile

        out = Path(tempfile.mkstemp(suffix=".json", prefix="diarize_")[1])
        cmd = [sys.executable, "-m", "meeting_bot.diarize_worker",
               "--wav", str(audio_path), "--out", str(out)]
        if num_speakers:
            cmd += ["--num-speakers", str(int(num_speakers))]
        cmd += list(extra_args or [])
        env = dict(os.environ)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout, env=env)
            if not out.is_file():
                raise RuntimeError(
                    (proc.stderr or b"").decode("utf-8", "replace")[-300:] or "子进程无输出")
            data = json.loads(out.read_text(encoding="utf-8"))
            if not data.get("ok"):
                raise RuntimeError(data.get("error") or "标注子进程失败")
            return data
        finally:
            try:
                out.unlink()
            except OSError:
                pass

    def _label_worker(self, audio_path: Path, store, title: str,
                      started_at: datetime, num_speakers: int | None,
                      translator=None) -> None:
        """后台：wav → 子进程标注 → 回填 store（写回日志）→ 声纹认人 → 覆盖产物。"""
        suggestions = None
        try:
            data = self._run_diarizer_subprocess(audio_path, num_speakers,
                                                 timeout=self._diarize_timeout(audio_path))
            spans = [(float(a), float(b), str(lbl)) for a, b, lbl in data.get("spans") or []]
            assign = _resolve_assign()
            changed: list[int] = []
            for seg in store.segments():
                before = seg.speaker
                assign([seg], spans)
                if seg.speaker != before:
                    changed.append(seg.seq)
            # 回写日志：崩溃恢复/再次导出时标注不丢
            if getattr(store, "journal", None) is not None:
                for seg in store.segments():
                    if seg.seq in changed:
                        store.update(seg.seq, speaker=seg.speaker)
            for seg in store.segments():
                if seg.speaker:
                    store.register_label(seg.speaker)
            embeddings = {
                str(k): _to_floats(v) for k, v in (data.get("embeddings") or {}).items()}
            # 向量落进会议日志：以后打开这场会议仍能「按声纹认人 / 学习」
            for label, vector in embeddings.items():
                store.record_voice_vector(label, vector)
            suggestions = self._collect_voiceprints_from(store, embeddings)
            export_all(store, self.settings, title, started_at,
                       translator=translator or self._journal_translator(store))
        except Exception as e:
            self.bridge.diarized.emit(False, f"[警告] 说话人标注失败（产物保持原样）：{e}")
            return
        if suggestions is not None:
            self.bridge.speaker_suggestions.emit(suggestions)
        self.bridge.diarized.emit(True, OFFLINE_DIARIZED_DONE)

    @staticmethod
    def _diarize_timeout(audio_path: Path) -> float:
        """子进程超时：标注约 1.5 倍音频时长，给 3 倍上限（最少 10 分钟）。"""
        try:
            import soundfile as sf
            info = sf.info(str(audio_path))
            dur = float(info.frames) / max(1, int(info.samplerate))
            return max(600.0, dur * 3.0)
        except Exception:
            return 3600.0

    def _journal_translator(self, store):
        session = getattr(self, "_last_session", None)
        if session and session.get("store") is store:
            return session.get("translator")
        return None

    def _get_fast_diarizer(self):
        """常驻「快速分人」子进程客户端（懒创建：模型只在真要用时加载一次）。"""
        client = getattr(self, "_fast_diarizer", None)
        if client is None:
            from .diarize_client import FastDiarizer
            # token 必须显式传：密钥可能只在 Windows 凭据管理器里（环境变量里没有），
            # 子进程拿不到 token 就加载不了声纹模型 → 每次快速分人都失败回落。
            client = FastDiarizer(token=str(getattr(self.settings, "hf_token", "") or ""))
            self._fast_diarizer = client
        return client

    def _close_fast_diarizer(self) -> None:
        """收掉快速分人子进程（幂等，可在退出路径重复调用）。"""
        client, self._fast_diarizer = getattr(self, "_fast_diarizer", None), None
        closer = getattr(client, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:
                pass

    def _fast_diarize_store(self, audio: Path, store, *, num_speakers: int = 0,
                            status_prefix: str = FAST_LABEL_STATUS,
                            progress_fmt: str = FAST_LABEL_PROGRESS) -> dict | None:
        """**快速分说话人**：发言回合 → 声纹向量（批量）→ 聚类 + 认熟人。

        这是「复核发言人 / 标注说话人」的默认路子，替代原来每次都要跑的全量 pyannote
        （0.5~1.5 倍会议时长：16 分钟的会要 8~24 分钟）。快的三件事：

        1. **回合级**而不是全量聚类：VAD 已经把发言回合切好了，一个回合基本只有一个人
           在说 → 一个回合只算一条声纹向量（先把回合里最长的那段剪成 3 秒）；
        2. **批量前向 + 常驻子进程**：16 段一起前向 141ms/段（逐条 500ms/段），而且
           模型在子进程里只加载一次（冷启动 20+ 秒只在第一次付）；
        3. **按长度分桶**：只剪不补（补零会把向量带偏），同桶等长才能批量 stack。

        实测（本机 CPU，16 分钟的会 / 94 回合 / 90 段窗口）：首次 25 秒、之后 9 秒。

        成功后：spans 回填进语句（写日志）、认出的名字落进 store、簇平均向量学进声纹库。
        失败返回 None（调用方退回全量标注 / 手工标注），绝不把人卡在这里。
        """
        settings = self.settings
        if not (getattr(settings, "hf_token", "") or "").strip():
            return None
        try:
            has_audio = audio is not None and Path(audio).is_file()
        except OSError:
            has_audio = False
        if not has_audio or store is None:
            return None
        from .fast_identify import build_turns

        turns = build_turns(store.segments())
        if not turns:
            return None
        library = None
        if self._voiceprint_on():
            try:
                library = self._voiceprints.export_people()
            except Exception:
                library = None
        first_index = self._next_speaker_index(store)
        self.bridge.status.emit(status_prefix)

        def _progress(done: int, total: int) -> None:
            try:
                self.bridge.status.emit(progress_fmt.format(done=done, total=total))
            except Exception:
                pass

        try:
            tracks = {label: str(path) for label, path in find_tracks(audio).items()}
            data = self._get_fast_diarizer().fast_diarize(
                Path(audio), turns, num_speakers=num_speakers,
                first_index=first_index, library=library, on_progress=_progress,
                tracks=tracks or None)
        except Exception as e:
            logger.warning("快速分人失败：%s", e)
            self.bridge.status.emit(f"[提示] 快速分人失败（不影响产物）：{e}")
            return None

        spans = [(float(a), float(b), str(lbl)) for a, b, lbl in data.get("spans") or []]
        names = {str(k): str(v) for k, v in (data.get("names") or {}).items() if v}
        if not spans:
            return None
        assign = _resolve_assign()
        changed: list[int] = []
        for seg in store.segments():
            before = seg.speaker
            assign([seg], spans)
            if seg.speaker != before:
                changed.append(seg.seq)
        if getattr(store, "journal", None) is not None:
            for seg in store.segments():
                if seg.seq in changed:
                    store.update(seg.seq, speaker=seg.speaker)
        for label, name in names.items():
            store.set_speaker_name(label, name)
        # 簇的平均向量先落进会议日志 + 本场内待用表：复核面板靠它给「疑似谁」建议，
        # 用户在面板里给没认出来的人起名时也是靠它把声音学进声纹库
        embeddings = {str(k): _to_floats(v)
                      for k, v in (data.get("embeddings") or {}).items()}
        for label, vector in embeddings.items():
            try:
                store.record_voice_vector(label, vector)
            except Exception as e:
                logger.warning("记录声纹向量失败（%s）：%s", label, e)
            try:
                self._pending_vectors.setdefault(label, vector)
            except Exception:
                pass
        # 学习：簇的平均向量比单句稳，直接入库（每人上限 20 条，自动丢最旧）
        learned = 0
        if self._voiceprint_on():
            for label, vector in embeddings.items():
                name = names.get(str(label))
                if not name:
                    continue
                try:
                    if self._voiceprints.add(name, vector):
                        learned += 1
                except Exception:
                    pass
            if learned:
                self._voiceprints.save()
        logger.info("快速分人完成：%s 句 → 回合 %s 个，用时 %s 秒，%s 位发言人（认出熟人 %s 位）",
                    len(store.segments()), len(turns), data.get("elapsed"),
                    len(store.speakers()), len(names))
        return {"speakers": len(store.speakers()), "named": len(names),
                "elapsed": data.get("elapsed"), "learned": learned}

    def _fast_identify(self, recorder) -> dict | None:
        """会后**快速认人**：导出前先分出说话人并认熟人（纪要一次成型就带人名）。

        为什么快：全量 pyannote 要 0.5~1.5 倍会议时长（50 分钟的会跑 75 分钟），而
        回合级声纹 + 批量向量 + 常驻子进程实测「16 分钟的会 25 秒 / 之后 9 秒」。
        成功后 spans 回填、名字落 store、簇向量入库；失败返回 None，后续仍走全量标注
        —— 认人是增强项，绝不能拖住产物。
        """
        if not bool(getattr(self.settings, "fast_diarize", True)):
            return None
        audio = getattr(recorder, "audio_path", None)
        store = getattr(recorder, "store", None)
        return self._fast_diarize_store(
            Path(audio) if audio else None, store,
            status_prefix=FAST_DIARIZE_STATUS,
            progress_fmt=FAST_LABEL_PROGRESS)

    @staticmethod
    def _next_speaker_index(store) -> int:
        """新标签起始编号 = 本场已有 SPEAKER_nn 的最大号 + 1（避免撞车合并错人）。"""
        best = -1
        for speaker in store.speakers():
            m = re.match(r"SPEAKER_(\d+)$", speaker.label or "")
            if m:
                best = max(best, int(m.group(1)))
        return best + 1

    def _offline_diarize_worker(self, recorder, audio_path: Path,
                                title: str, started_at: datetime) -> None:
        """会后自动标注：复用 _label_worker（子进程），失败只告警不改变产物。"""
        self._label_worker(audio_path, recorder.store, title, started_at, None,
                           getattr(recorder, "translator", None))

    def _on_diarized(self, ok: bool, msg: str) -> None:
        """标注结果回到 GUI 线程：只更新状态栏（不弹窗打断用户）。

        窗口若已收进托盘，再补一条托盘气泡：标注要跑几十分钟，用户多半已经忘了
        这回事，「逐字稿更新了」得让他看得见。
        """
        self.status.setText(msg)
        try:
            self.label_btn.setText("复核发言人")
            self.label_btn.setEnabled(True)
        except AttributeError:
            pass
        if not self.isVisible() and not getattr(self, "_quitting", False):
            self._tray_notify("说话人标注完成" if ok else "说话人标注失败",
                              _notice_line(msg))
        if ok and not getattr(self, "_label_dialog_scheduled", False):
            store = self._current_store()
            if store is not None and store.speakers():
                self._label_dialog_scheduled = True
                QTimer.singleShot(400, self._open_label_dialog)

    # ------------------------------------------------------------------
    # 说话人记忆（声纹库）：会后认「熟人」+ 改名即学习
    # ------------------------------------------------------------------

    def _voiceprint_on(self) -> bool:
        """声纹库开关（VOICEPRINT_ENABLED，默认开）。关掉 = 不认人也不学习。"""
        return bool(getattr(self.settings, "voiceprint_enabled", True))

    def _reset_voiceprints(self) -> None:
        """新一场会议：清掉上一场的待入库向量 / 已入库标记 / 自动匹配建议。

        不清的话，上一场残留的 SPEAKER_00 向量会在本场第一次改名时被当成
        「本场这个人的样本」写进库 —— 名字对、人却是另一个，等于往库里灌脏数据。
        """
        self._pending_vectors: dict[str, object] = {}
        self._adopted: dict[str, str] = {}
        self._suggestion_names: dict[str, str] = {}
        self._suggestion_scores: dict[str, float] = {}

    def _embed_with_deadline(self, audio, sample_rate, spans):
        """带硬超时地算声纹向量：模型下载卡住 / 网络不通时也要按时把产物交出去。

        daemon 线程是为了「超时就真的放弃」：线程池在解释器退出时会 join，
        卡住的下载会拖住整个程序退不出去；daemon 线程随进程一起消失。
        """
        box: dict[str, object] = {}
        token = getattr(self.settings, "hf_token", "")

        def work() -> None:
            try:
                box["value"] = compute_speaker_embeddings(
                    audio, sample_rate, spans, token=token)
            except Exception:        # 声纹是增强项：算不出来就当没有
                box["value"] = {}

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        worker.join(VOICEPRINT_TIMEOUT)
        value = box.get("value")
        return value if isinstance(value, dict) else {}

    def _collect_voiceprints_from(self, store, embeddings):
        """用子进程算好的声纹向量比对本地库（纯 numpy，进程内跑安全）。"""
        if not self._voiceprint_on():
            return None
        if not embeddings:
            return None
        threshold = float(getattr(self.settings, "voiceprint_threshold", 0.75) or 0.75)
        known = {sp.label for sp in store.speakers()}
        suggestions: dict[str, tuple[str, float]] = {}
        for label, vector in embeddings.items():
            label = str(label)
            if known and label not in known:
                continue
            self._pending_vectors[label] = vector
            try:
                hits = self._voiceprints.match(vector, threshold=threshold)
            except Exception:
                hits = []
            if hits:
                suggestions[label] = (str(hits[0][0]), float(hits[0][1]))
        return suggestions

    def _collect_voiceprints(self, store, audio, sample_rate, spans):
        """（标注线程）算本场声纹向量 → 比对本地库 → 返回 ``{label: (姓名, 分数)}``。

        完全跳过（开关关掉 / 模型不可用 / 没有人声段）返回 ``None``，没有熟人时返回
        ``{}``（空字典也要发回主线程：库里已有名字的标签还能靠这次学会样本）。
        跑在非 GUI 线程：只碰 numpy 与库实例，绝不碰 Qt 控件。
        """
        if not self._voiceprint_on():
            return None
        embeddings = self._embed_with_deadline(audio, sample_rate, spans)
        if not embeddings:
            return None
        threshold = float(getattr(self.settings, "voiceprint_threshold", 0.75) or 0.75)
        known = {sp.label for sp in store.speakers()}
        suggestions: dict[str, tuple[str, float]] = {}
        for label, vector in embeddings.items():
            label = str(label)
            if known and label not in known:      # 库里算出来的标签必须在本场存在
                continue
            # 向量先暂存：等用户确认 / 之后手动改名时入库（本场结束也不丢）
            self._pending_vectors[label] = vector
            try:
                hits = self._voiceprints.match(vector, threshold=threshold)
            except Exception:
                hits = []
            if hits:
                suggestions[label] = (str(hits[0][0]), float(hits[0][1]))
        return suggestions

    def _on_speaker_suggestions(self, suggestions) -> None:
        """（GUI 线程）会后声纹建议：已有名字的向量先入库，建议名留给标记面板预填。"""
        if not self._voiceprint_on():
            return
        store = getattr(getattr(self, "recorder", None), "store", None)
        if store is None:
            return
        known = {sp.label for sp in store.speakers()}
        wanted: dict[str, tuple[str, float]] = {}
        for label, value in dict(suggestions or {}).items():
            label = str(label)
            try:
                name, score = str(value[0]), float(value[1])
            except (TypeError, IndexError, ValueError):
                continue
            if label in known:
                wanted[label] = (name, score)
        changed = self._adopt_named(store)
        self._suggestion_names.update({l: n for l, (n, _s) in wanted.items()})
        if changed:
            self._voiceprints.save()
        # 面板由 _on_diarized 统一打开（含没有声纹建议的场次）；这里只做预填

    # ------------------------------------------------------------------
    # 标记面板：对照逐字稿内容给声纹起名（会议后人工标记）
    # ------------------------------------------------------------------

    def _current_store(self):
        """标记相关操作的 store：**以 _last_session 为准**（当前场次或选中的历史场次）。

        不能再优先 ``self.recorder.store``：录音结束后 recorder 引用还在，于是「本会话
        录过音 + 从选择框挑一场历史会议复核」时，面板/改名会落到刚录那场的 store 上。
        """
        session = getattr(self, "_last_session", None)
        if session and session.get("store") is not None:
            return session.get("store")
        rec = getattr(self, "recorder", None)
        return getattr(rec, "store", None) if rec is not None else None

    def _open_label_dialog(self) -> None:
        """打开**声纹命名面板**：一个声纹一张卡（声纹库匹配建议 + 示例发言 + 名字框）。

        向量来源：本次标注的内存结果优先，否则用会议日志里存下的向量（历史会议也能
        按声纹认人 / 学习）。没跑过声纹的场次打开也只会得到一个空面板，所以先从日志
        把向量浇进 ``_pending_vectors``。
        """
        self._label_dialog_scheduled = False
        try:
            self._open_label_dialog_body()
        except Exception as e:      # 槽函数抛异常在 PyQt6 里会把整个程序 abort
            self.status.setText(f"标记面板打开失败：{e}")

    def _open_label_dialog_body(self) -> None:
        store = self._current_store()
        if store is None:
            return
        labels = store.speakers()
        if not labels:
            return
        self._seed_vectors(store)
        self._refresh_suggestions(store)

        # 未命名的排前面：那是「系统没认出、最需要你听一句」的人；已命名的排后面
        # （也能听，顺手核对有没有标错）；同组内按说话多少降序 —— 话多的人标错代价最大
        def _order(sp):
            segs = [x for x in store.segments() if x.speaker == sp.label]
            return (1 if (sp.name or "").strip() else 0, -len(segs))

        data: list[dict] = []
        for sp in sorted(labels, key=_order):
            segs = [s for s in store.segments() if s.speaker == sp.label]
            samples = []
            for seg in segs[:3]:
                samples.append(f"{seg.text.strip()}")
                translated = (seg.translation or "").strip()
                if translated and translated != (seg.text or "").strip():
                    samples.append(f"　→ {translated}")
            first = segs[0].start if segs else 0.0
            last = segs[-1].end if segs else 0.0
            data.append({
                "label": sp.label,
                "name": sp.name or "",
                "samples": samples,
                "suggest": self._suggestion_names.get(sp.label, ""),
                "score": self._suggestion_scores.get(sp.label, 0.0),
                "count": len(segs),
                "span": f"{_fmt_hms(first)} → {_fmt_hms(last)}",
                # 试听用：这个人说过的所有语句区间（面板自己挑最长的一段）
                "clips": [(seg.start, seg.end) for seg in segs],
                # 其他人的时间区间：挑试听片段时避开，免得听着混进别人的声音
                "others": [(x.start, x.end) for x in store.segments()
                           if x.speaker and x.speaker != sp.label],
            })
        audio = self._session_audio_path()
        tracks = self._session_tracks(audio)
        logger.info("复核发言人面板：%d 位发言人，试听源=%s 分轨=%s",
                    len(data), audio or "（无录音，不显示试听）",
                    "/".join(sorted(tracks)) or "（无，用混音）")
        dlg = SpeakerLabelDialog(data, parent=self,
                                 known_names=self._voiceprints.people(),
                                 clip_source=audio or None,
                                 player=self._clip_player,
                                 tracks=tracks or None)
        try:
            accepted = dlg.exec()
        finally:
            self._clip_player.close()     # 面板关了就把音频设备还回去
            logger.info("复核发言人面板已关闭（试听后端=%s）",
                        getattr(self._clip_player, "backend", "") or "-")
        if accepted:
            self._apply_label_names(dlg.names)

    @staticmethod
    def _unnamed_speakers(store) -> int:
        """还有几位说话人没名字（这几位是声纹没敢认、需要人耳确认的）。"""
        if store is None:
            return 0
        try:
            return sum(1 for sp in store.speakers() if not (sp.name or "").strip())
        except Exception:
            return 0

    def _session_audio_path(self) -> str:
        """本场会议录音（wav）：试听要能听到"这个声音到底是谁"。

        两种来源：① 刚录完 —— recorder 落盘的文件还在；② 打开历史会议 —— 会议日志
        旁边的同名 wav（``rec_xxx.jsonl`` ↔ ``rec_xxx.wav``）。都没有就返回空串，
        标注面板会自动隐藏试听按钮（SAVE_AUDIO=false 的场次本来就没有音频）。
        """
        session = getattr(self, "_last_session", None) or {}
        recorder = session.get("recorder")
        audio = getattr(recorder, "audio_path", None) if recorder is not None else None
        if audio and Path(str(audio)).is_file():
            return str(audio)
        store = session.get("store")
        if store is not None:
            # 历史场次：日志同名的 wav，找不到就按 mtime 配对（老版本两边差 1 秒）
            wav = self._audio_for_store(store)
            if wav is not None:
                return str(wav)
        return ""

    def _session_tracks(self, audio: str = "") -> dict[str, str]:
        """本场录音的分轨（``{"loopback": ..., "mic": ...}``）；旧录音没有 → 空 dict。

        混音里有回声（麦克风把扬声器里放的远端声音又录了一遍）和串音（现场多人），
        试听要挑「这个说话人所在的那一路」才听得清 —— 见 audio_clip.pick_clean_pcm。
        """
        path = audio or self._session_audio_path()
        if not path:
            return {}
        try:
            return {label: str(track) for label, track in find_tracks(path).items()}
        except Exception as e:
            logger.warning("查找分轨失败：%s", e)
            return {}

    def _seed_vectors(self, store) -> None:
        """本场内存向量优先；缺失的从会议日志的 voice 记录里补（历史会议也能学习）。"""
        for label, vector in (getattr(store, "voice_vectors", {}) or {}).items():
            self._pending_vectors.setdefault(str(label), vector)

    def _refresh_suggestions(self, store) -> None:
        """用声纹库比对本场每个声纹，得出「疑似谁 + 相似度」（只对还不知道名字的）。"""
        if not self._voiceprint_on():
            return
        threshold = float(getattr(self.settings, "voiceprint_threshold", 0.75) or 0.75)
        named = {sp.label for sp in store.speakers() if (sp.name or "").strip()}
        for label, vector in (getattr(store, "voice_vectors", {}) or {}).items():
            label = str(label)
            if label in named or label in self._suggestion_names:
                continue
            try:
                hits = self._voiceprints.match(vector, threshold=threshold)
            except Exception:
                hits = []
            if hits:
                self._suggestion_names[label] = str(hits[0][0])
                self._suggestion_scores[label] = float(hits[0][1])

    def _apply_label_names(self, names: dict[str, str]) -> None:
        """面板确认：写 store → 声纹学习 → 回填字幕 → 异步重导产物（不调 LLM）。"""
        store = self._current_store()
        if not store or not names:
            return
        renames: dict[str, str] = {}
        for label, name in names.items():
            before = store.display_name(label)
            store.set_speaker_name(label, name)
            after = store.display_name(label)
            if after != before:
                renames[before] = after
                self._learn_rename(label, name)
        self._sync_subtitle_names()
        refresh = getattr(self.subtitle, "refresh_names", None)
        if callable(refresh):
            refresh()
        self._refresh_speakers()
        self._voiceprints.save()
        self.status.setText(f"已命名 {len(names)} 位说话人，逐字稿/纪要已更新")
        if not self.isVisible():
            self._tray_notify("说话人已命名", f"已命名 {len(names)} 位，产物已更新")
        session = getattr(self, "_last_session", None)
        if session is not None:
            self._reexport_local(
                store, session.get("title") or "未命名会议",
                session.get("started_at") or datetime.now(), renames=renames)

    def _reexport_local(self, store, title: str, started_at: datetime,
                        renames: dict[str, str] | None = None) -> None:
        """重导产物（**本地版、零 token**）：逐字稿本地重写 + 纪要里就地换人名。

        复核/改名是最高频动作，但以前每次都会 export_all → 又让 LLM 整篇重写纪要
        （等十几秒 + 几千 token，内容还可能变）。逐字稿本来就是本地渲染的，纪要只需
        把「发言人A → 张总」换掉 —— 改名不需要模型。

        两个保护：① 多个入口（改名 / 快速分人 / 逐句标注）可能同时触发重导 → 用锁
        串行化，别两个线程同时写同一个 docx；② REEXPORT_MINUTES_LLM=true 时如果
        LLM 失败会写出「纪要生成失败」占位 —— 那就把原纪要还回去（不能把能用的弄坏）。
        """
        def work() -> None:
            lock = getattr(self, "_reexport_lock", None)
            if lock is None:
                lock = threading.Lock()
                self._reexport_lock = lock
            with lock:
                try:
                    directory = meeting_dir(self.settings, title, started_at)
                    write_transcript(store, directory, title, started_at)
                    patched = bool(renames) and patch_minutes_names(
                        directory / "纪要.docx", renames or {})
                    if bool(getattr(self.settings, "reexport_minutes_llm", False)):
                        self._reexport_minutes_with_llm(store, directory, title,
                                                        started_at)
                        return
                    logger.info("本地重导完成：逐字稿已重写%s（未调 LLM）",
                                "，纪要人名已就地替换" if patched else "")
                except Exception as e:
                    logger.warning("本地重导失败：%s", e)

        threading.Thread(target=work, name="reexport-local", daemon=True).start()

    def _reexport_minutes_with_llm(self, store, directory: Path, title: str,
                                   started_at: datetime) -> None:
        """显式开启 REEXPORT_MINUTES_LLM 时：让 LLM 按新名字重写纪要（失败则保留旧件）。"""
        translator = self._journal_translator(store)
        if translator is None:
            try:
                if getattr(self.settings, "opencode_api_key", "").strip():
                    translator = Translator(self.settings)
            except Exception:
                translator = None
        if translator is None:
            return
        target = directory / "纪要.docx"
        backup = target.read_bytes() if target.is_file() else None
        export_all(store, self.settings, title, started_at, translator=translator)
        try:
            from docx import Document

            text = ("\n").join(p.text for p in Document(str(target)).paragraphs)
            if backup is not None and ("纪要生成失败" in text or "未生成纪要" in text):
                target.write_bytes(backup)      # LLM 失败：把原来能用的纪要还回去
                logger.warning("纪要重写失败（占位内容），已恢复原纪要")
        except Exception as e:
            logger.warning("校验重写后的纪要失败：%s", e)

    def _adopt_named(self, store) -> bool:
        """把「本场已有人名」的标签向量入库（自动应用 / 用户先前手动改名都算）。"""
        changed = False
        for speaker in store.speakers():
            if speaker.label and (speaker.name or "").strip():
                changed |= self._adopt_vector(speaker.label, speaker.name)
        return changed

    def _vector_of(self, label: str):
        """取本场某个声纹标签的向量：内存结果优先，其次会议日志里存下的。"""
        vector = self._pending_vectors.get(label)
        if vector is not None:
            return vector
        store = self._current_store()
        if store is None:
            return None
        return (getattr(store, "voice_vectors", {}) or {}).get(label)

    def _adopt_vector(self, label: str, name: str) -> bool:
        """本场这个 label 的向量 → 记到 name 名下（同名只记一次，改名则重记）。"""
        name = (name or "").strip()
        if not name or self._adopted.get(label) == name:
            return False
        vector = self._vector_of(label)
        if vector is None:                # 本场没算出这个 label 的向量（无音频 / 模型不可用）
            return False
        if not self._voiceprints.add(name, vector):
            return False
        self._adopted[label] = name
        return True

    def _learn_rename(self, label: str, name: str) -> None:
        """（GUI 线程）改名 = 人工确认「这个声纹标签就是这个人」→ 声纹库学习。

        两类信号：① 正样本——本场该 label 的向量记到新名字下（下次就能认出来）；
        ② 纠错——本次自动匹配建议的是**别人**，说明库里那条样本是误归属，剔除它
        （否则下次还会认错）。改名是用户动作、库操作只是内存 + 一个小 JSON（毫秒级），
        异常一律吞掉：不能因为「学不会」而让改名报错。
        """
        if not self._voiceprint_on():
            return
        name = (name or "").strip()
        suggested = self._suggestion_names.pop(label, "")
        adopted = self._adopted.get(label, "")
        # 该标签此前被记到过谁名下（自动匹配建议 / 本场已入库），而现在改成了别人：
        # 这些归属都是错的，得把那条样本从库里剔除（去重后各剔除一次）
        wrong = {other for other in (suggested, adopted) if other and other != name}
        try:
            changed = False
            vector = self._vector_of(label) if wrong else None
            if vector is not None:
                for other in sorted(wrong):
                    changed |= bool(self._voiceprints.penalize(other, vector))
                # 误样本已剔除：同一条向量重新记到新名字下（它是对的样本，只是记错了人）
                self._adopted.pop(label, None)
            if name:
                changed |= self._adopt_vector(label, name)
            if changed:
                self._voiceprints.save()
        except Exception as e:            # 改名本身已经生效，这里只提示一句
            self.status.setText(f"[警告] 声纹学习失败（改名已生效）：{e}")

    def _set_recording_state(self, active: bool) -> None:
        """录制状态同步到「主窗口标题」与「字幕浮窗右上角红点」。"""
        self.setWindowTitle(WINDOW_TITLE_RECORDING if active else WINDOW_TITLE)
        setter = getattr(self.subtitle, "set_recording", None)
        if callable(setter):
            setter(active)

    def _on_finished(self, ok: bool, msg: str):
        logger.info("收尾完成：ok=%s %s", ok, str(msg).replace("\n", " "))
        if not ok:
            logger.error("导出失败：%s", msg)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._set_recording_state(False)
        self.status.setText("完成" if ok else "导出失败")
        self._refresh_elapsed()          # 计时行立刻回到「就绪」（不必等下一秒的定时器）
        # 快速认人是在收尾线程里改的 store（人名、说话人标签）：回到 GUI 线程后
        # 把已显示的字幕头行也换成真名（否则窗口里还是 发言人A/B，跟纪要文件不一致）
        try:
            self._sync_subtitle_names()
            refresh = getattr(self.subtitle, "refresh_names", None)
            if callable(refresh):
                refresh()
            self._refresh_speakers()
        except Exception:
            pass
        if not self._quitting:
            # 窗口可见（用户就在界面前）：照旧弹框，产物路径一目了然；
            # 窗口已收进托盘（结束后转后台 / 开会中关过窗）：**不弹模态框** —— 它会
            # 直接跳到桌面最前面抢焦点，正是用户说的「别影响其他工作」。改用托盘气泡。
            if not self._hidden_to_tray:
                if ok:
                    QMessageBox.information(self, "完成", msg)
                else:
                    QMessageBox.critical(self, "导出失败", msg)
            elif msg:
                self._tray_notify("纪要已生成" if ok else "导出失败",
                                  _notice_line(msg))
        session = getattr(self, "_last_session", None)
        audio_guess = getattr(session.get("recorder"), "audio_path", None) if session else None
        if audio_guess and Path(audio_guess).is_file():
            self.label_btn.setEnabled(True)
        # 没认出来的人：主动告诉用户「去听一句就能确认」，否则那些 发言人A/B 永远
        # 躺在纪要里（认人是有上限的，最后一步得靠人耳）。
        pending = self._unnamed_speakers(session.get("store") if session else None)
        if pending and not self._quitting:
            hint = PENDING_SPEAKERS_HINT.format(count=pending)
            self.status.setText(hint)
            if self._hidden_to_tray:
                self._tray_notify("还有发言人没确认", hint)
        if self._quit_after_stop:
            # 关窗时选了「结束并保存后退出」（CLOSE_TO_TRAY=false）：导出完成即彻底退出
            self._quit_after_stop = False
            self._quit_app()

    def closeEvent(self, e):
        """关闭窗口：**总是** 收进托盘（录音 / 整理 / 标注继续在后台跑）。

        真正退出只有一条路：托盘菜单「退出」（见 _tray_quit）。开会时「关窗」的真实
        意图几乎都是「窗口挡住屏幕了」，而不是「这次会议不要了」。
        ``CLOSE_TO_TRAY=false`` 时恢复旧语义（关闭即退出，见 _close_with_exit）。
        """
        if getattr(self.settings, "close_to_tray", True):
            e.ignore()
            self._hidden_to_tray = True
            self.hide()
            if (self._is_recording() and not self._tray_hint_shown
                    and not self._quitting):
                self._tray_hint_shown = True
                self._tray_notify("录制继续中", TRAY_RECORDING_HINT)
            return
        self._close_with_exit(e)

    def _close_with_exit(self, e) -> None:
        """旧语义（CLOSE_TO_TRAY=false）：关闭主窗口 = 退出整个程序。

        录制中关窗：先确认；选「是」→ 后台结束录制、导出产物，完成后再退出，
        避免静默丢数据（导出在后台线程，GUI 不会冻结）。
        """
        if self._is_recording():
            finishing = not self.stop_btn.isEnabled()
            ret = QMessageBox.question(
                self, "退出确认",
                "正在生成纪要，退出会丢失本次结果。确定退出吗？" if finishing
                else "正在录制，退出会先结束录制并保存本次记录。确定退出吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if ret != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            if finishing:
                self._quit_app()
            else:
                self._quit_after_stop = True
                self._stop()          # 后台收尾 + 导出，完成后 _on_finished 退出
            e.ignore()
            return
        # 字幕浮窗是独立顶层窗口：hide 掉才会「最后一个窗口关完 → 进程退出」
        self.subtitle.hide()
        e.accept()


def main():
    """应用入口：创建窗口并进入事件循环（重型依赖由 _start 在后台惰性加载）。"""
    # 日志尽量早接上（在 QApplication 之前）：启动阶段崩也能抓到栈。
    # setup_logging 自己不抛异常：一个可写目录都找不到时返回 None（只是不写文件）。
    log_path = setup_logging()
    logging.getLogger(__name__).info("===== 启动 meeting-bot（日志：%s） =====",
                                     log_path or "无（目录不可写）")
    app = QApplication(sys.argv)
    try:
        settings = load_settings()
    except ConfigError as e:
        logging.getLogger(__name__).error("配置错误：%s", e)
        QMessageBox.critical(None, "配置错误", f"{e}\n\n请复制 .env.example 为 .env 并填写配置。")
        sys.exit(1)
    logging.getLogger(__name__).info(
        "配置：ASR_PROVIDER=%s WHISPER_MODEL=%s GROQ_ASR_MODEL=%s 输出目录=%s",
        settings.asr_provider, settings.whisper_model,
        getattr(settings, "groq_asr_model", ""), settings.output_dir)
    win = MainWindow(settings)
    win.show()
    rc = app.exec()
    # 这行只有「走完事件循环」才会写；日志里缺它 → 进程是被硬打断的（崩溃/被杀）
    logging.getLogger(__name__).info("===== 正常退出（rc=%s） =====", rc)
    sys.exit(rc)


if __name__ == "__main__":
    main()
