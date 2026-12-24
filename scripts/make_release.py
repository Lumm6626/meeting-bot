# -*- coding: utf-8 -*-
"""打一个「发给同事就能装」的发布包（源码 + 一键安装脚本 + 中文使用说明）。

用法::

    python scripts/make_release.py                      # 小包（≈1MB，装的时候联网下依赖/模型）
    python scripts/make_release.py --with-models-seed   # 带模型种子（≈720MB，装的时候不用下模型）
    python scripts/make_release.py --with-wheels        # 带离线依赖（≈1.3GB，内网也能装）
    python scripts/make_release.py --out D:/某目录       # 指定输出目录（默认 <项目根>/dist）

产物::

    <out>/meeting-bot/            ← 整个文件夹（拷 U 盘 / 共享盘 / 企业微信）
    <out>/meeting-bot-发布包.zip   ← 同一个东西打成一个 zip（微信/邮件发这个）

包里有什么：git 里跟踪的全部源码（不含 .venv / cache / 会议记录 / 测试产物）+
    ``安装.bat``（就是 root 的 install.bat，改成中文文件名给同事双击）+
    ``使用说明.txt``（给不懂技术的同事看的）+ ``.env.example``。
同事那边只要：**装 Python 3.12 → 双击 安装.bat**（详见 使用说明.txt）。
"""
from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# 打进「模型种子」的东西：(源路径, 包内相对路径)
MODEL_SEEDS = (
    ("models/sense-voice", "models-seed/sense-voice"),
    ("cache/huggingface/hub/models--Systran--faster-whisper-small",
     "models-seed/huggingface/hub/models--Systran--faster-whisper-small"),
    ("cache/torch/pyannote", "models-seed/torch/pyannote"),
)


def _git_archive(dest: Path) -> None:
    """用 git archive 导出「当前 HEAD 跟踪的文件」（干净：不带未跟踪的垃圾）。"""
    tmp = Path(tempfile.mkstemp(suffix=".zip")[1])
    try:
        subprocess.run(["git", "-C", str(ROOT), "archive", "--format=zip",
                        "-o", str(tmp), "HEAD"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        with zipfile.ZipFile(tmp) as zf:
            zf.extractall(dest)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _zip_dir(src: Path, target: Path) -> None:
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(src.rglob("*")):
            if path.is_file():
                zf.write(path, Path(src.name) / path.relative_to(src))


def _download_wheels(package: Path) -> bool:
    """把 requirements.txt 的全部依赖下成 wheel（离线安装用；约 1.3GB，要几分钟）。"""
    wheels = package / "wheels"
    wheels.mkdir(parents=True, exist_ok=True)
    print("下载离线依赖 wheel（约 1.3GB）…")
    cmd = [sys.executable, "-m", "pip", "download", "-r", str(package / "requirements.txt"),
           "-d", str(wheels), "--only-binary=:all:",
           "--platform", "win_amd64", "--python-version", "3.12",
           "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("⚠ wheel 下载失败（不影响小包；装的时候会联网下）")
        shutil.rmtree(wheels, ignore_errors=True)
        return False
    total = sum(p.stat().st_size for p in wheels.iterdir() if p.is_file())
    print(f"离线依赖就绪：{len(list(wheels.iterdir()))} 个文件，{total // 1048576} MB")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成发布包")
    parser.add_argument("--out", default=str(ROOT / "dist"))
    parser.add_argument("--with-models-seed", action="store_true",
                        help="带上模型种子（SenseVoice + whisper-small + 声纹模型，约 720MB）")
    parser.add_argument("--with-wheels", action="store_true",
                        help="带上离线依赖 wheel（约 1.3GB，内网机器也能装）")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    package = out_dir / "meeting-bot"
    if package.exists():
        shutil.rmtree(package)
    package.mkdir(parents=True)

    print(f"导出源码（git HEAD）→ {package}")
    _git_archive(package)

    # 包里不带开发痕迹（测试 / 内部设计文档 / 探针图 / 任何声纹备份）
    for drop in ("tests", "packaging", "docs/superpowers",
                 "_brand_probe.png", "_icon_probe.png"):
        target = package / drop
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
    for stray in package.glob("声纹库*"):
        stray.unlink()

    # 给同事看的中文文件名（.bat 本身是 ASCII，文件名中文没问题）
    installer = package / "install.bat"
    if installer.is_file():
        shutil.copy2(installer, package / "安装.bat")
    guide = ROOT / "packaging" / "使用说明.txt"
    if guide.is_file():
        shutil.copy2(guide, package / "使用说明.txt")

    if args.with_models_seed:
        for src_rel, dst_rel in MODEL_SEEDS:
            src = ROOT / src_rel
            if not src.exists():
                print(f"⚠ 没有 {src_rel}，跳过（装的时候会联网下）")
                continue
            dst = package / dst_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            print(f"拷贝模型种子 {src_rel} → {dst_rel}")
            shutil.copytree(src, dst, dirs_exist_ok=True)

    if args.with_wheels:
        _download_wheels(package)

    # 清掉包里不该带的东西（防手滑：.env 里有明文 key、会议记录是别人的隐私）
    for junk in (".env", "声纹库.json", "术语库.json"):
        target = package / junk
        if target.is_file():
            target.unlink()
            print(f"（已从包里剔除 {junk}）")

    size_mb = sum(p.stat().st_size for p in package.rglob("*") if p.is_file()) // 1048576
    zip_path = out_dir / "meeting-bot-发布包.zip"
    print(f"打包 zip → {zip_path}")
    _zip_dir(package, zip_path)
    print(f"\n完成：\n  文件夹：{package}（{size_mb} MB）"
          f"\n  zip   ：{zip_path}（{zip_path.stat().st_size // 1048576} MB）")
    print("\n给同事的两步：① 装 Python 3.12（勾 Add to PATH）② 双击 安装.bat")
    return 0


if __name__ == "__main__":
    sys.exit(main())
