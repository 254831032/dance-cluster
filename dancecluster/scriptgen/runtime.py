"""CUDA / ONNX Runtime GPU 会话管理与 Windows CUDA DLL 自动预加载。"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_dll_initialized = False
_dll_lock = threading.Lock()
_session_cache: dict[tuple[str, bool], Any] = {}
_session_lock = threading.Lock()


def project_root() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parents[2]


def models_dir() -> Path:
    """存放 scriptgen 所需 ONNX 权重的目录（优先项目根 models/scriptgen）。"""
    env = os.environ.get("DANCECLUSTER_SCRIPTGEN_MODELS")
    if env:
        return Path(env)
    cand = project_root() / "models" / "scriptgen"
    if cand.exists():
        return cand
    # 开发模式下若从外部目录调用，回退源码根
    src_cand = Path(__file__).resolve().parents[2] / "models" / "scriptgen"
    return src_cand


def ensure_cuda_dll_paths() -> list[str]:
    """在 Windows 下自动发现并注册 pip 安装的 nvidia/*/bin 与 torch/lib DLL 路径。

    使机器仅安装 NVIDIA 显卡驱动而未装系统级 CUDA Toolkit 时，
    onnxruntime-gpu 的 CUDAExecutionProvider 依然可以直接加载成功。
    """
    global _dll_initialized
    added: list[str] = []
    if os.name != "nt":
        return added
    with _dll_lock:
        if _dll_initialized:
            return added
        _dll_initialized = True

        search_roots: list[Path] = []
        if getattr(sys, "frozen", False):
            if hasattr(sys, "_MEIPASS"):
                search_roots.append(Path(getattr(sys, "_MEIPASS")))
            search_roots.append(Path(sys.executable).resolve().parent)
            # 冻结单文件 exe 不内嵌 1.6GB 的 nvidia CUDA/cuDNN 运行库，自动复用主环境 DLL
            # 注意：严禁把独立的 .venv-gvhmr (cu124 / cuDNN 9.1) 混入主进程，否则会与主环境 cuDNN 9.29 发生符号冲突！
            for ext_sp in (
                os.environ.get("DANCECLUSTER_CUDA_SITE_PACKAGES", ""),
                r"E:\dance-native\.venv\Lib\site-packages",
            ):
                if ext_sp:
                    ep = Path(ext_sp)
                    if ep.is_dir():
                        search_roots.append(ep)
        for sp in sys.path:
            if not sp:
                continue
            p = Path(sp)
            if p.is_dir():
                search_roots.append(p)

        cand_dirs: list[Path] = []
        has_nvidia_cudnn = False
        for root in search_roots:
            nv_dir = root / "nvidia"
            if nv_dir.is_dir():
                found_here = []
                for sub in sorted(nv_dir.iterdir()):
                    b = sub / "bin"
                    if b.is_dir():
                        found_here.append(b)
                        if sub.name.lower() == "cudnn":
                            has_nvidia_cudnn = True
                if found_here:
                    cand_dirs.extend(found_here)
                    if has_nvidia_cudnn:
                        break
        # 仅在未找到 nvidia/cudnn/bin 时才回退 torch/lib，杜绝双版本 cudnn64_9.dll 混载
        if not has_nvidia_cudnn:
            for root in search_roots:
                torch_lib = root / "torch" / "lib"
                if torch_lib.is_dir():
                    cand_dirs.append(torch_lib)
                    break

        cur_path = os.environ.get("PATH", "")
        seen = {x.lower() for x in cur_path.split(os.pathsep) if x}
        prepend: list[str] = []
        for d in cand_dirs:
            ds = str(d.resolve())
            if ds.lower() not in seen:
                seen.add(ds.lower())
                prepend.append(ds)
                added.append(ds)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(ds)
                except OSError:
                    pass
        if prepend:
            os.environ["PATH"] = os.pathsep.join(prepend) + os.pathsep + cur_path
    return added


def _import_ort():
    ensure_cuda_dll_paths()
    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(directory="")
        except Exception:
            pass
    return ort


def get_available_providers() -> list[str]:
    try:
        ort = _import_ort()
        return list(ort.get_available_providers())
    except Exception:
        return []


def create_session(onnx_path: str | Path, prefer_cuda: bool = True):
    """创建并缓存 ONNX 推理会话（优先 CUDAExecutionProvider，自动降级 CPU）。"""
    p = Path(onnx_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"ONNX 模型不存在：{p}")
    key = (str(p), bool(prefer_cuda))
    with _session_lock:
        if key in _session_cache:
            return _session_cache[key]

        ort = _import_ort()
        if hasattr(ort, "set_default_logger_severity"):
            try:
                ort.set_default_logger_severity(3)
            except Exception:
                pass
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        avail = ort.get_available_providers()
        providers: list[Any] = []
        if prefer_cuda and "CUDAExecutionProvider" in avail:
            providers.append((
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            ))
        providers.append("CPUExecutionProvider")
        sess = ort.InferenceSession(str(p), sess_options=so, providers=providers)
        _session_cache[key] = sess
        return sess


def _probe_gpu_name() -> str:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=4, creationflags=_NO_WINDOW,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return ""


def hardware_status() -> dict:
    """查询当前机器 CUDA / ONNX Runtime / 权重模型就绪状态。"""
    ort_ver = ""
    providers: list[str] = []
    err = ""
    try:
        ort = _import_ort()
        ort_ver = getattr(ort, "__version__", "")
        providers = list(ort.get_available_providers())
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"

    mdir = models_dir()
    found_models: dict[str, bool] = {}
    for name in ("transnetv2.onnx", "yolo11n-pose.onnx", "yolov8n-pose.onnx", "tcn_calibrator.onnx"):
        found_models[name] = (mdir / name).is_file()

    return {
        "gpu": _probe_gpu_name(),
        "ort_version": ort_ver,
        "providers": providers,
        "cuda_ready": "CUDAExecutionProvider" in providers,
        "models_dir": str(mdir),
        "models": found_models,
        "error": err,
    }
