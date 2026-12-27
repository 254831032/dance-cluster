# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置（目录版 onedir，Windows）。

采用目录版（DanceCluster/DanceCluster.exe + _internal/）而不是单文件 onefile：
- 彻底避免运行时往 %TEMP%/_MEI* 解压被 Windows 存储感知或第三方清理软件误删；
- 启动无需每次解压 ~450MB，双击秒开且零 C 盘写入开销。

依赖的二进制都在构建前准备好：
  models/pose_landmarker_heavy.task   （CI 下载）
  .tools/bin/ffmpeg.exe, ffprobe.exe  （CI 下载）
"""
import os

import sys

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

datas = []
binaries = []

# 姿态模型（heavy / full / lite 三档，设置里可选）
for m in ("heavy", "full", "lite"):
    p = os.path.join("models", f"pose_landmarker_{m}.task")
    if os.path.exists(p):
        datas.append((p, "models"))

# AI 多轴脚本生成 ONNX 权重（切镜 / YOLO-Pose / TCN 校准头）
_sg_dir = os.path.join("models", "scriptgen")
if os.path.isdir(_sg_dir):
    for _fn in os.listdir(_sg_dir):
        if _fn.lower().endswith(".onnx"):
            datas.append((os.path.join(_sg_dir, _fn), "models/scriptgen"))

# ffmpeg / ffprobe
for exe in ("ffmpeg", "ffprobe"):
    for name in (exe, exe + ".exe"):
        p = os.path.join(".tools", "bin", name)
        if os.path.exists(p):
            datas.append((p, ".tools/bin"))
            break

# fpcalc (chromaprint) — 音频指纹，判「是否同一首 BGM」
for name in ("fpcalc.exe", "fpcalc"):
    p = os.path.join(".tools", "bin", name)
    if os.path.exists(p):
        datas.append((p, ".tools/bin"))
        break

# dancecluster 包内静态资源（funscript 脚本编辑器、vendor 3D 模拟器等）
for _sub in ("static", "vendor"):
    _root = os.path.join("dancecluster", _sub)
    if os.path.isdir(_root):
        for _dp, _, _fns in os.walk(_root):
            _rel = os.path.relpath(_dp, ".").replace("\\", "/")
            for _f in _fns:
                datas.append((os.path.join(_dp, _f), _rel))

# mediapipe 的原生库与数据
datas += collect_data_files("mediapipe")
binaries += collect_dynamic_libs("mediapipe")

# soundfile 自带 libsndfile；librosa 运行时 lazy_loader 需要 .pyi 存根与数据文件
datas += collect_data_files("soundfile")
binaries += collect_dynamic_libs("soundfile")
datas += collect_data_files("librosa", include_py_files=False)

# onnxruntime (CUDA/CPU ONNX 推理后端，外部自动复用本机 nvidia CUDA/cuDNN DLL)
try:
    datas += collect_data_files("onnxruntime")
    binaries += collect_dynamic_libs("onnxruntime")
except Exception:
    pass

# shazamio / shazamio_core（按需联网听歌识曲，含 Rust 原生扩展）
for _sh_pkg in ("shazamio", "shazamio_core"):
    try:
        _d, _b, _h = collect_all(_sh_pkg)
        datas += _d
        binaries += _b
    except Exception:
        pass

# pywebview 的 JS 资源 + 平台后端
datas += collect_data_files("webview", includes=["js/*.js", "js/lib/*.js"])
hiddenimports_webview = ["webview", "bottle", "proxy_tools"]
if sys.platform == "win32":
    hiddenimports_webview += ["webview.platforms.winforms", "webview.platforms.edgechromium"]
    for pkg in ("pythonnet", "clr_loader", "pystray", "bleak", "winrt"):
        try:
            d, b, h = collect_all(pkg)
            datas += d
            binaries += b
            hiddenimports_webview += h
        except Exception:
            pass
elif sys.platform == "darwin":
    hiddenimports_webview += ["webview.platforms.cocoa"]

hiddenimports = [
    "mediapipe.tasks.python.vision",
    "mediapipe.tasks.python.core",
    "mediapipe.tasks.python.components",
    "mediapipe.tasks.python.components.containers",
    "soundfile",
    "librosa",
    "numba",
    "flask",
    "waitress",
    "serial",
    "serial.tools.list_ports",
    "bleak",
    "bleak.backends.winrt",
    "jinja2",
    "werkzeug",
    "onnxruntime",
    "scipy.interpolate",
    "scipy.ndimage",
    "scipy.signal",
    "dancecluster.music_id",
    "dancecluster.constellation",
    "dancecluster.shrink",
    "dancecluster.trim",
    "requests",
    "shazamio",
    "shazamio_core",
    "aiohttp",
    "aiohttp_retry",
    "pydantic",
    "dancecluster.scriptgen",
    "dancecluster.scriptgen.runtime",
    "dancecluster.scriptgen.shot_detect",
    "dancecluster.scriptgen.tracker",
    "dancecluster.scriptgen.optical_flow",
    "dancecluster.scriptgen.hmr_helper",
    "dancecluster.scriptgen.kinematics",
    "dancecluster.scriptgen.root_solver",
    "dancecluster.scriptgen.calibrator",
    "dancecluster.scriptgen.audio_sync",
    "dancecluster.scriptgen.baker",
    "dancecluster.scriptgen.service",
    "dancecluster.scriptgen.pelvis_tracker",
] + hiddenimports_webview

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "PyQt5",
        "PyQt6",
        "PySide6",
        "PySide6_Essentials",
        "torch",
        "torchvision",
        "torchaudio",
        "nvidia",
        "ultralytics",
        "pytest",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DanceCluster",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DanceCluster",
)
