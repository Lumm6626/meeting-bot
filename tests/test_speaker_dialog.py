# -*- coding: utf-8 -*-
"""标记面板：示例发言展示 + 保存返回名字映射。"""
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from meeting_bot.speaker_dialog import SpeakerLabelDialog

_app = QApplication.instance() or QApplication([])


def test_dialog_prefills_suggest_and_returns_names():
    dlg = SpeakerLabelDialog([{
        "label": "SPEAKER_00",
        "name": "",
        "samples": ["要走流程，这个不能跳过。", "　→ This needs the proper process."],
        "suggest": "张总",
        "score": 0.86,
        "count": 12,
        "span": "00:01:02 → 00:21:45",
    }], known_names=["张总", "李四"])
    edit = dlg._inputs["SPEAKER_00"]
    assert edit.currentText() == "张总"     # 声纹匹配建议预填
    # 声纹库已知姓名都在候选里（可直接选，不用重打）
    items = [edit.itemText(i) for i in range(edit.count())]
    assert "张总" in items and "李四" in items
    edit.setCurrentText("李四")
    dlg._on_save()
    assert dlg.names == {"SPEAKER_00": "李四"}


def test_dialog_keeps_placeholder_name_unchanged():
    """没改名字（仍是 发言人A）不算命名 —— 否则会把「发言人A」当人名存进声纹库。"""
    dlg = SpeakerLabelDialog([{"label": "SPEAKER_00", "name": "", "samples": [],
                               "suggest": "", "score": 0, "count": 1, "span": ""}])
    combo = dlg._inputs["SPEAKER_00"]
    combo.setCurrentText("发言人A")
    dlg._on_save()
    assert dlg.names == {}


def test_dialog_shows_pretty_speaker_label():
    """卡片标题用「发言人A/B」（与逐字稿一致），不暴露 SPEAKER_00。"""
    from PyQt6.QtWidgets import QLabel

    dlg = SpeakerLabelDialog([{"label": "SPEAKER_01", "name": "", "samples": [],
                               "suggest": "", "score": 0, "count": 2, "span": ""}])
    texts = [w.text() for w in dlg.findChildren(QLabel)]
    assert any("发言人B" in t for t in texts)
    assert not any("SPEAKER_01" in t for t in texts)


def test_dialog_empty_names_omitted():
    dlg = SpeakerLabelDialog([{"label": "SPEAKER_01", "samples": [], "suggest": "",
                               "count": 3, "span": ""}])
    dlg._on_save()
    assert dlg.names == {}               # 没填名字不提交


def test_segment_dialog_orders_columns_original_before_translation():
    """标注窗口与导出格式一致：时间 / 发言人 / 原文 / 译文（原文在前）。"""
    from meeting_bot.segment_label_dialog import SegmentLabelDialog
    from meeting_bot.transcript import TranscriptStore

    st = TranscriptStore()
    seg = st.add(5.0, 9.0, "Good morning everyone.", lang="en")
    st.update(seg.seq, speaker="SPEAKER_00", translation="大家早上好。")
    dlg = SegmentLabelDialog(st.segments(), display_resolver=st.display_name)

    assert [dlg.table.horizontalHeaderItem(i).text() for i in range(4)] == \
        ["时间", "发言人", "原文", "译文"]
    assert dlg.table.item(0, 2).text() == "Good morning everyone."   # 原文在前
    assert dlg.table.item(0, 3).text() == "大家早上好。"              # 译文在后
    # 未命名声纹显示 发言人A（不是内部标签）
    assert dlg.table.cellWidget(0, 1).currentText() == "发言人A"
    # 没改动 → 不产生 assignment
    dlg._on_save()
    assert dlg.assignments == {}


def test_segment_dialog_rows_sorted_by_time():
    from meeting_bot.segment_label_dialog import SegmentLabelDialog
    from meeting_bot.transcript import TranscriptStore

    st = TranscriptStore()
    for t in (30.0, 5.0, 60.0):
        st.add(t, t + 2, f"line {int(t)}")
    dlg = SegmentLabelDialog(st.segments())
    times = [dlg.table.item(r, 0).text() for r in range(dlg.table.rowCount())]
    assert times == sorted(times), "行未按时间顺序排列"


# ---------------------------------------------------------------------------
# 试听：听着声音起名（标错人会把脏样本学进声纹库）
# ---------------------------------------------------------------------------

class _FakePlayer:
    """替身播放器：记下「预载了哪些切片」和「点了谁」，不碰真声卡。"""

    def __init__(self):
        self.prepared: dict = {}
        self.played: list[str] = []
        self.stopped = 0
        self.closed = 0
        self.playing = False
        self.last_error = ""

    def prepare(self, clips):
        self.prepared = dict(clips)

    def play(self, key):
        self.played.append(str(key))
        self.playing = True
        return True

    def stop(self):
        self.stopped += 1
        self.playing = False

    def close(self):
        self.closed += 1
        self.playing = False

    def is_playing(self):
        return self.playing


def _speaker(**kw):
    base = {"label": "SPEAKER_00", "name": "", "samples": [], "suggest": "",
            "score": 0.0, "count": 3, "span": "00:00:10 → 00:00:40"}
    base.update(kw)
    return base


def _wav(tmp_path, seconds=12.0, loud=True):
    """写一段 16k 单声道 wav。

    ``loud=True`` 写正弦波（有声音，真能听）；``loud=False`` 写纯静音（模拟录错设备）。
    """
    import math
    import struct
    import wave
    path = tmp_path / "meeting.wav"
    frames = int(seconds * 16000)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        if loud:
            data = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / 16000)))
                            for i in range(frames))
        else:
            data = b"\x00\x00" * frames
        w.writeframes(data)
    return path


def _play_button(dlg):
    from PyQt6.QtWidgets import QPushButton
    return [b for b in dlg.findChildren(QPushButton) if b.text().startswith("▶")]


def test_dialog_shows_audition_button_and_plays_clip(tmp_path):
    """有录音 + 有区间 → 出现「▶ 听一段」，面板打开就预载好，点击立刻播那一位。"""
    player = _FakePlayer()
    dlg = SpeakerLabelDialog([_speaker(clips=[(5.0, 8.0)])],
                             clip_source=str(_wav(tmp_path)), player=player)
    buttons = _play_button(dlg)
    assert len(buttons) == 1
    assert "00:05" in buttons[0].text()          # 按钮上标「从第几分几秒开始」
    # 面板打开时就把切片读进内存（点击时不再碰磁盘、不再解码）
    assert set(player.prepared) == {"SPEAKER_00"}
    assert player.prepared["SPEAKER_00"].seconds == pytest.approx(3.0, abs=0.02)
    buttons[0].click()
    assert player.played == ["SPEAKER_00"]


def test_dialog_audition_switches_speaker(tmp_path):
    """两位都能听：点 A 再点 B 就是切过去（一次只播一段）。"""
    player = _FakePlayer()
    dlg = SpeakerLabelDialog([_speaker(clips=[(5.0, 8.0)]),
                              _speaker(label="SPEAKER_01", clips=[(8.5, 11.5)])],
                             clip_source=str(_wav(tmp_path)), player=player)
    buttons = _play_button(dlg)
    assert len(buttons) == 2
    buttons[0].click()
    buttons[1].click()
    assert player.played == ["SPEAKER_00", "SPEAKER_01"]


def test_dialog_hides_audition_without_audio_or_clips(tmp_path):
    """没录音 / 没有区间 → 不显示试听按钮（别给假希望）。"""
    assert _play_button(SpeakerLabelDialog(
        [_speaker(clips=[(5.0, 8.0)])], clip_source=None, player=_FakePlayer())) == []
    assert _play_button(SpeakerLabelDialog(
        [_speaker(clips=[])], clip_source=str(_wav(tmp_path)),
        player=_FakePlayer())) == []


def test_dialog_cleanup_stops_and_closes_player(tmp_path):
    """关闭面板：停止播放 + 放掉音频设备（真播放器的临时 wav 清理见 test_audio_clip）。"""
    player = _FakePlayer()
    dlg = SpeakerLabelDialog([_speaker(clips=[(5.0, 8.0)])],
                             clip_source=str(_wav(tmp_path)), player=player)
    _play_button(dlg)[0].click()
    assert player.playing is True
    dlg.cleanup()
    assert player.stopped >= 1
    assert player.closed >= 1


def test_dialog_hint_resets_when_playback_ends(tmp_path):
    """播完把「正在播放…」收回来（不能一直挂着骗人）。"""
    from PyQt6.QtWidgets import QLabel

    player = _FakePlayer()
    dlg = SpeakerLabelDialog([_speaker(clips=[(5.0, 8.0)])],
                             clip_source=str(_wav(tmp_path)), player=player)
    _play_button(dlg)[0].click()
    assert any("正在播放" in w.text() for w in dlg.findChildren(QLabel))
    player.playing = False                 # 模拟播完
    dlg._sync_hint()
    assert not any("正在播放" in w.text() for w in dlg.findChildren(QLabel))
    assert any("已播完" in w.text() for w in dlg.findChildren(QLabel))


def test_dialog_hides_audition_for_broken_audio(tmp_path):
    """录音读不出来：不显示按钮（点了也没用），且面板照常打开不抛异常。"""
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"not a wav")
    dlg = SpeakerLabelDialog([_speaker(clips=[(1.0, 4.0)])],
                             clip_source=str(broken), player=_FakePlayer())
    assert _play_button(dlg) == []


def test_dialog_warns_instead_of_button_when_clip_is_silent(tmp_path):
    """整段录音静音（录错设备）：不给「点了肯定没声音」的按钮，直接写明原因。"""
    from PyQt6.QtWidgets import QLabel

    dlg = SpeakerLabelDialog([_speaker(clips=[(1.0, 4.0)])],
                             clip_source=str(_wav(tmp_path, loud=False)),
                             player=_FakePlayer())
    assert _play_button(dlg) == []
    assert any("几乎没有声音" in w.text() for w in dlg.findChildren(QLabel))


def test_dialog_skips_silent_window_for_a_loud_one(tmp_path):
    """最长的那段恰好落在静音区 → 换下一个候选窗口，别把静音当声音放。"""
    import math
    import struct
    import wave

    # 0~6 秒静音（最长窗口，但没声音），7.5~10.5 秒有声音（间隔 >1 秒，不会被拼成同一段）
    path = tmp_path / "half.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * (7 * 16000))
        w.writeframes(b"".join(
            struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / 16000)))
            for i in range(4 * 16000)))
    player = _FakePlayer()
    dlg = SpeakerLabelDialog([_speaker(clips=[(0.0, 6.0), (7.5, 10.5)])],
                             clip_source=str(path), player=player)
    buttons = _play_button(dlg)
    assert len(buttons) == 1
    assert "00:07" in buttons[0].text()             # 挑的是有声音的那一段（7.5~10.5 秒）


def test_dialog_reports_play_failure_reason(tmp_path):
    """播放器报错（设备打不开）：卡片上写明原因，不是默默无声。"""
    from PyQt6.QtWidgets import QLabel

    class _BrokenPlayer(_FakePlayer):
        def play(self, key):
            self.last_error = "播放器打不开（没有可用扬声器？）：Error 0x8889000A"
            return False

    dlg = SpeakerLabelDialog([_speaker(clips=[(5.0, 8.0)])],
                             clip_source=str(_wav(tmp_path)), player=_BrokenPlayer())
    _play_button(dlg)[0].click()
    texts = [w.text() for w in dlg.findChildren(QLabel)]
    assert any("播放失败" in t and "Error 0x8889000A" in t for t in texts)


def test_dialog_never_says_done_when_nothing_was_played(tmp_path):
    """核心回归：一个采样都没播出去，绝不能显示「已播完」（上一版就是这么骗人的）。"""
    from PyQt6.QtWidgets import QLabel

    class _DeadPlayer(_FakePlayer):
        def play(self, key):
            self.played.append(str(key))
            self.last_error = "输出流卡住了（设备开着却不消费数据）"
            return True

        def poll(self):
            return "error"

    dlg = SpeakerLabelDialog([_speaker(clips=[(5.0, 8.0)])],
                             clip_source=str(_wav(tmp_path)), player=_DeadPlayer())
    _play_button(dlg)[0].click()
    dlg._sync_hint()
    texts = [w.text() for w in dlg.findChildren(QLabel)]
    assert not any("已播完" in t for t in texts)
    assert any("播放失败" in t and "卡住" in t for t in texts)


def test_dialog_keeps_playing_hint_while_poll_says_playing(tmp_path):
    """poll() 说还在播 → 提示不能提前收回去。"""
    from PyQt6.QtWidgets import QLabel

    class _SlowPlayer(_FakePlayer):
        def poll(self):
            return "playing"

    dlg = SpeakerLabelDialog([_speaker(clips=[(5.0, 8.0)])],
                             clip_source=str(_wav(tmp_path)), player=_SlowPlayer())
    _play_button(dlg)[0].click()
    dlg._sync_hint()
    assert any("正在播放" in w.text() for w in dlg.findChildren(QLabel))


def test_dialog_says_done_only_when_poll_says_done(tmp_path):
    """poll() 说 done 才算播完；替身没 poll 时（老接口）才看 is_playing。"""
    from PyQt6.QtWidgets import QLabel

    class _DonePlayer(_FakePlayer):
        def poll(self):
            return "done"

    dlg = SpeakerLabelDialog([_speaker(clips=[(5.0, 8.0)])],
                             clip_source=str(_wav(tmp_path)), player=_DonePlayer())
    _play_button(dlg)[0].click()
    dlg._sync_hint()
    assert any("已播完" in w.text() for w in dlg.findChildren(QLabel))


def test_dialog_says_interrupted_instead_of_done_when_playback_stops_early(tmp_path):
    """poll() 既没报错也没播完（idle）= 播放被中断 → 不能说「已播完」（那还是在骗人）。"""
    from PyQt6.QtWidgets import QLabel

    class _IdlePlayer(_FakePlayer):
        def poll(self):
            return "idle"

    dlg = SpeakerLabelDialog([_speaker(clips=[(5.0, 8.0)])],
                             clip_source=str(_wav(tmp_path)), player=_IdlePlayer())
    _play_button(dlg)[0].click()
    dlg._sync_hint()
    texts = [w.text() for w in dlg.findChildren(QLabel)]
    assert not any("已播完" in t for t in texts)
    assert any("中断" in t for t in texts)


def test_dialog_clears_previous_speaker_hint_when_switching(tmp_path):
    """A 正在播时点 B：A 的「正在播放…」要收掉，不能永远挂着。"""
    from PyQt6.QtWidgets import QLabel

    class _PollingPlayer(_FakePlayer):
        def poll(self):
            return "playing"

    player = _PollingPlayer()
    dlg = SpeakerLabelDialog([_speaker(clips=[(5.0, 8.0)]),
                              _speaker(label="SPEAKER_01", clips=[(8.5, 11.5)])],
                             clip_source=str(_wav(tmp_path)), player=player)
    buttons = _play_button(dlg)
    buttons[0].click()
    assert sum(1 for w in dlg.findChildren(QLabel) if "正在播放" in w.text()) == 1
    buttons[1].click()
    assert sum(1 for w in dlg.findChildren(QLabel) if "正在播放" in w.text()) == 1


def test_dialog_failure_text_lands_on_the_clicked_speaker_only(tmp_path):
    """A 正在播时点 B 且 B 播不成：错误只能写在 B 的卡片上，A 的提示要被收掉。"""
    from PyQt6.QtWidgets import QLabel

    class _PickPlayer(_FakePlayer):
        def play(self, key):
            if key == "SPEAKER_01":
                self.last_error = "输出流卡住了（设备开着却不消费数据）"
                return False
            self.played.append(str(key))
            self.playing = True
            return True

        def poll(self):
            return "playing"

    player = _PickPlayer()
    dlg = SpeakerLabelDialog([_speaker(clips=[(5.0, 8.0)]),
                              _speaker(label="SPEAKER_01", clips=[(8.5, 11.5)])],
                             clip_source=str(_wav(tmp_path)), player=player)
    buttons = _play_button(dlg)
    buttons[0].click()
    assert "正在播放" in dlg._hints["SPEAKER_00"].text()
    buttons[1].click()
    assert not dlg._hints["SPEAKER_00"].text().startswith("正在播放")   # A 的挂起提示收掉
    assert "播放失败" in dlg._hints["SPEAKER_01"].text()
    assert "卡住" in dlg._hints["SPEAKER_01"].text()
    assert sum(1 for w in dlg.findChildren(QLabel) if "卡住" in w.text()) == 1


def test_dialog_explains_when_recording_is_unreadable(tmp_path):
    """有录音文件却一段都读不出来：面板要写明原因，不能默默没有试听按钮。"""
    from PyQt6.QtWidgets import QLabel

    bad = tmp_path / "truncated.wav"
    bad.write_bytes(b"\x00\x01\x02\x03" * 64)          # 不是能读的 wav
    dlg = SpeakerLabelDialog([_speaker(clips=[(1.0, 4.0)])],
                             clip_source=str(bad), player=_FakePlayer())
    assert _play_button(dlg) == []
    assert any("录音文件读不出来" in w.text() for w in dlg.findChildren(QLabel))


# ---------------------------------------------------------------------------
# 分轨（系统声音 / 麦克风）：混音里有回声+串音，试听要挑干净那一路
# ---------------------------------------------------------------------------

def _tone_file(path, level: int, seconds: float = 12.0, rate: int = 16000):
    import math
    import struct
    import wave
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(
            struct.pack("<h", int(level * math.sin(2 * math.pi * 220 * i / rate)))
            for i in range(int(seconds * rate))))
    return path


def test_dialog_auditions_from_the_clean_track(tmp_path):
    """有分轨时：远端说话人（只在 loopback 响）的试听切片取自 loopback，不带回声。"""
    mix = _wav(tmp_path)                                     # 混音（8421 样本的嗡嗡声）
    loop = _tone_file(tmp_path / "rec_x.loopback.wav", 12000)
    mic = _tone_file(tmp_path / "rec_x.mic.wav", 400)        # 只录到一点回声
    player = _FakePlayer()
    dlg = SpeakerLabelDialog([_speaker(clips=[(1.0, 4.0)])],
                             clip_source=str(mix), player=player,
                             tracks={"loopback": str(loop), "mic": str(mic)})
    assert len(_play_button(dlg)) == 1
    pcm = dlg._clip_pcm["SPEAKER_00"]
    assert pcm.loudness > 0.2, "载入的应当是 loopback 那一路（干净、响），不是混音/回声"
    assert pcm.seconds == pytest.approx(3.0, abs=0.05)


def test_dialog_prefers_the_other_track_for_in_room_speaker(tmp_path):
    """现场说话人（mic 响、loopback 静）→ 切片取自 mic。"""
    mix = _wav(tmp_path)
    loop = _tone_file(tmp_path / "rec_x.loopback.wav", 200)
    mic = _tone_file(tmp_path / "rec_x.mic.wav", 11000)
    dlg = SpeakerLabelDialog([_speaker(clips=[(1.0, 4.0)])],
                             clip_source=str(mix), player=_FakePlayer(),
                             tracks={"loopback": str(loop), "mic": str(mic)})
    pcm = dlg._clip_pcm["SPEAKER_00"]
    assert pcm.loudness > 0.2


def test_dialog_falls_back_to_mixed_when_no_clean_track_window(tmp_path):
    """每段里两路都响（一直有人重叠）：仍退回混音（至少有声音可听，不给空面板）。"""
    mix = _wav(tmp_path)
    loop = _tone_file(tmp_path / "rec_x.loopback.wav", 9000)
    mic = _tone_file(tmp_path / "rec_x.mic.wav", 8500)       # 差距不到 6dB → 不算干净
    dlg = SpeakerLabelDialog([_speaker(clips=[(1.0, 4.0)])],
                             clip_source=str(mix), player=_FakePlayer(),
                             tracks={"loopback": str(loop), "mic": str(mic)})
    assert len(_play_button(dlg)) == 1
    assert "SPEAKER_00" in dlg._clip_pcm


def test_dialog_avoids_windows_containing_other_speakers(tmp_path):
    """挑试听片段要避开「别人的时间段」—— 否则片段里混着另一个人的声音，听着分不清是谁。"""
    dlg = SpeakerLabelDialog([_speaker(
        clips=[(0.0, 6.0), (20.0, 24.0)],
        others=[(3.0, 6.0)],                  # 第一个窗口里有 3 秒是别人在说
    )], clip_source=str(_wav(tmp_path, seconds=30.0)), player=_FakePlayer())
    assert len(_play_button(dlg)) == 1
    window = dlg._clip_windows["SPEAKER_00"]
    assert window.start == 20.0, f"应当避开混进别人声音的窗口：{window}"


def test_dialog_uses_overlapping_window_when_nothing_is_clean(tmp_path):
    """整场都在抢话（每个候选窗口都混着别人）：还是得给一个能听的窗口，不能没有按钮。"""
    dlg = SpeakerLabelDialog([_speaker(
        clips=[(0.0, 6.0)], others=[(0.0, 6.0)],
    )], clip_source=str(_wav(tmp_path)), player=_FakePlayer())
    assert len(_play_button(dlg)) == 1
