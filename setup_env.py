# -*- coding: utf-8 -*-
"""首次配置向导：交互式填写 .env（翻译服务 / Groq 识别 / HuggingFace 说话人）。

用法：.venv\\Scripts\\python setup_env.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from meeting_bot.config import save_secret

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".env"

# 写入 .env 的注释提示（凭据管理器模式下敏感项留空 + 注释说明）
KEYRING_HINT = "已存入 Windows 凭据管理器"

PROVIDERS = {
    "1": {
        "name": "OpenCode Go（如果你有 pi / opencode 账号）",
        "base": "https://opencode.ai/zen/go/v1",
        "translate_model": "deepseek-v4-pro",
        "minutes_model": "deepseek-v4-pro",
    },
    "2": {
        "name": "DeepSeek 官方（platform.deepseek.com，便宜稳定）",
        "base": "https://api.deepseek.com/v1",
        "translate_model": "deepseek-chat",
        "minutes_model": "deepseek-chat",
    },
    "3": {
        "name": "自定义（任意 OpenAI 兼容接口，如通义/月之暗面/本地 Ollama）",
        "base": "",
        "translate_model": "deepseek-chat",
        "minutes_model": "deepseek-chat",
    },
}


def ask(prompt: str, default: str = "") -> str:
    hint = f"（默认 {default}）" if default else ""
    value = input(f"{prompt}{hint}: ").strip()
    return value or default


def main() -> int:
    print("=" * 60)
    print("会议翻译助手 · 首次配置")
    print("=" * 60)

    print("\n① 选择翻译服务（翻译只发送文字，不发送音频）：")
    for key, item in PROVIDERS.items():
        print(f"  {key}) {item['name']}")
    choice = ask("选择", "2")
    provider = PROVIDERS.get(choice, PROVIDERS["2"])

    base = provider["base"] or ask("接口地址 base_url（OpenAI 兼容，如 https://api.xxx.com/v1）")
    api_key = ask("翻译服务 API Key")
    if not api_key:
        print("\n❌ 没填 API Key，无法保存配置。请重新运行本向导。")
        return 1
    translate_model = ask("翻译模型名", provider["translate_model"])
    minutes_model = ask("纪要模型名", provider["minutes_model"] or translate_model)

    print("\n② 语音识别（谁把声音变成文字）：")
    print("  deepgram = 云端 Nova（推荐：注册送 $200≈700 小时，延迟 1~2 秒）")
    print("             https://console.deepgram.com → 注册 → API Keys")
    print("  groq     = 云端 whisper（免费层 100 次/天，延迟 1~3 秒）")
    print("             https://console.groq.com → API Keys → Create")
    print("  sensevoice = 本地识别（零成本、无配额、不出本机；要先下 229MB 模型）")
    asr = ask("识别方式 deepgram/groq/sensevoice", "deepgram").lower()
    if asr not in ("deepgram", "groq", "sensevoice"):
        asr = "deepgram"
    deepgram_key = groq_key = ""
    if asr == "deepgram":
        deepgram_key = ask("Deepgram API Key（直接回车则改用本地 sensevoice）")
        if not deepgram_key:
            asr = "sensevoice"
    elif asr == "groq":
        groq_key = ask("Groq API Key（gsk_ 开头，直接回车则改用本地 sensevoice）")
        if not groq_key:
            asr = "sensevoice"
    if asr == "sensevoice":
        print("  用本地 SenseVoice：稍后安装脚本会下模型（229MB，走 hf-mirror）")
    fallback = "deepgram,sensevoice" if asr == "groq" else "sensevoice"
    if asr == "sensevoice":
        fallback = ""

    print("\n③ 说话人区分 / 声纹认人（可选，需要 HuggingFace 账号）：")
    print("  不填也能用（只是逐字稿里没有「谁说的」）。要填的话：")
    print("  1) 注册 huggingface.co → Settings → Access Tokens → 新建 token(hf_ 开头)")
    print("  2) 在模型页点 Agree 接受协议（三个都要点）：")
    print("     https://huggingface.co/pyannote/speaker-diarization-3.1")
    print("     https://huggingface.co/pyannote/segmentation-3.0")
    print("     https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM")
    hf_token = ask("HuggingFace token（hf_ 开头，直接回车跳过）")
    if hf_token:
        print("  已填：安装完成后「会后快速认人 + 复核发言人（听录音段确认）」就能用")
    # ---- 密钥写入 Windows 凭据管理器（三处：翻译 / Groq / HF）----
    # 空值也调用一次：清空旧凭据（删条目），避免「向导里留空、程序仍用旧 key」。
    secrets = (
        ("opencode_api_key", api_key),
        ("groq_api_key", groq_key),
        ("deepgram_api_key", deepgram_key),
        ("hf_token", hf_token),
    )
    keyring_ok = True
    for name, value in secrets:
        if value and not save_secret(name, value):
            keyring_ok = False
        elif not value:
            save_secret(name, value)      # 失败无所谓：本来就没有要写的值

    lines: list[str] = []
    if keyring_ok:
        lines.append("# 由 setup_env.py 生成；密钥已存入 Windows 凭据管理器（服务名 meeting-bot）")
        lines.append("# 本文件不再保存明文密钥，可安全备份（仍建议勿提交到 git）")
    else:
        lines.append("# 由 setup_env.py 生成；密钥只存在本机，勿提交到 git")
    lines.append(f"OPENCODE_BASE_URL={base}")
    if keyring_ok:
        lines += [f"# OPENCODE_API_KEY：{KEYRING_HINT}", "OPENCODE_API_KEY="]
    else:
        lines.append(f"OPENCODE_API_KEY={api_key}")
    lines += [
        f"TRANSLATE_MODEL={translate_model}",
        f"MINUTES_MODEL={minutes_model}",
        "WHISPER_MODEL=small",
        f"ASR_PROVIDER={asr}",
        f"ASR_FALLBACK={fallback}",
    ]
    for env_name, secret_value in (("GROQ_API_KEY", groq_key),
                                   ("DEEPGRAM_API_KEY", deepgram_key),
                                   ("HF_TOKEN", hf_token)):
        if keyring_ok:
            lines += [f"# {env_name}：{KEYRING_HINT}", f"{env_name}="]
        else:
            lines.append(f"{env_name}={secret_value}")
    lines += [
        # 开会时的实时标注很慢（CPU 跑不动实时），默认关；会后离线快速认人默认开
        "DIARIZE_ENABLED=false",
        f"OFFLINE_DIARIZE={'true' if hf_token else 'false'}",
        f"FAST_DIARIZE={'true' if hf_token else 'false'}",
        "VOICEPRINT_ENABLED=true",
        "AUDIO_SOURCE=both",
        "SAVE_AUDIO=true",
        "OUTPUT_DIR=会议记录",
        # 模型缓存都放本文件夹里（拷 U 盘/备份一起带走，也不占 C 盘）
        f"HF_HOME={ROOT / 'cache' / 'huggingface'}",
        f"TORCH_HOME={ROOT / 'cache' / 'torch'}",
        "# 国内网络下载 HuggingFace 模型走镜像（官方 CDN 常被墙）",
        "HF_ENDPOINT=https://hf-mirror.com",
    ]

    ENV.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if keyring_ok:
        print(f"\n✅ 配置已保存：{ENV}")
        print("   密钥已存入 Windows 凭据管理器（凭据管理器 → Windows 凭据 → meeting-bot）。")
    else:
        print(f"\n⚠️ 未能写入凭据管理器，密钥仍保存在 .env（请勿分享该文件）：{ENV}")
    print("   下一步：双击桌面「会议翻译助手」开始使用。")
    return 0

if __name__ == "__main__":
    sys.exit(main())
