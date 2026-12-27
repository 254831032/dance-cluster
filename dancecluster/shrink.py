"""GPU 加速视频压缩引擎（基于 VideoShrink 思路原生 Python 实现，并修复原版全部已知缺陷）。

核心能力：
- 跨分辨率自适应码率：按 bpp（每像素每帧比特数）计算目标码率，4K/2K/1080p 主观画质一致；
- 自动硬件探测：NVENC AV1 → NVENC HEVC → NVENC H.264 → SVT-AV1 → x265 → x264；
- 相比原版 VideoShrink 修复的 7 项问题：
  1. HDR 透传修复：补齐条件分支避免 H.264 压 HDR 传参错位，并透传真实 PQ/HLG 色彩元数据；
  2. 取消任务立即终止：取消时绝不触发软解重试，立刻清理临时输出文件；
  3. 防体积膨胀保护：探测源视频实际码率，默认钳制目标码率不超过源视频 85%，并提示已达标文件；
  4. 容器音轨/字幕兼容：MP4 仅对安全音轨走 copy（其余自动转 AAC 192k），自动跳过无法转 mov_text 的图形字幕；
  5. 封面流安全识别：探测视频流时跳过 attached_pic 封面流；短片封面抽帧时间自适应；
  6. CPU 模式 CRF 映射修正：按画质档位（tiny..ultra）而非绝对 kbps 映射 CRF，修复 1080p 极高档降质；
  7. 64-bit FastStart 检测 + 无死锁管道读取（stdout/stderr 并行消费）+ 可选安全回收站替换原文件。
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from . import ffmpeg as ffmod

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

VIDEO_EXTS = {
    ".mp4", ".mkv", ".mov", ".avi", ".wmv", ".flv",
    ".m4v", ".ts", ".webm", ".mpg", ".mpeg", ".m2ts",
}

# MP4 容器可安全直拷（stream copy）的音频编码
_MP4_COPY_AUDIO_CODECS = {
    "aac", "mp3", "opus", "ac3", "eac3", "alac", "mp2", "dts",
}

# 图形类字幕无法转为 MP4 mov_text，输出 MP4 时必须跳过避免 ffmpeg 报错
_BITMAP_SUB_CODECS = {
    "hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub", "pgssub",
}


@dataclass(frozen=True)
class ShrinkPreset:
    key: str
    label: str
    bpp: float
    vmaf_hint: str
    cpu_crf: int
    desc: str


PRESETS: dict[str, ShrinkPreset] = {
    "tiny": ShrinkPreset("tiny", "极小", 0.016, "VMAF ~94", 28, "存档 / 手机观看，体积最小"),
    "small": ShrinkPreset("small", "小", 0.024, "VMAF ~95", 25, "省空间日常版"),
    "medium": ShrinkPreset("medium", "中 · 推荐", 0.034, "VMAF ~96-97", 22, "默认推荐，肉眼近乎无损"),
    "high": ShrinkPreset("high", "高", 0.046, "VMAF ~97-98", 20, "保留更多高频细节"),
    "ultra": ShrinkPreset("ultra", "极高", 0.062, "VMAF ~98+", 18, "接近母版画质"),
}

ENCODER_ORDER: list[tuple[str, str, str]] = [
    ("av1", "av1_nvenc", "NVENC AV1 (GPU)"),
    ("hevc", "hevc_nvenc", "NVENC HEVC (GPU)"),
    ("h264", "h264_nvenc", "NVENC H.264 (GPU)"),
    ("cpu-av1", "libsvtav1", "SVT-AV1 (CPU)"),
    ("cpu-hevc", "libx265", "x265 (CPU)"),
    ("cpu-h264", "libx264", "x264 (CPU)"),
]

_CAPS_LOCK = threading.Lock()
_CAPS_CACHE: dict | None = None


def _probe_single_encoder(ff_exe: str, codec: str) -> bool:
    """用 testsrc2 实测编码器可用性（避免部分驱动下 testsrc 对 av1_nvenc 误报）。"""
    cmd = [
        ff_exe, "-hide_banner", "-v", "error",
        "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=0.3",
        "-c:v", codec, "-an", "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=_NO_WINDOW,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _detect_gpu_name() -> str:
    if shutil.which("nvidia-smi") is None:
        return ""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8, creationflags=_NO_WINDOW,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return ""


def detect_encoders(force: bool = False) -> dict:
    """并行探测本机 GPU 与全部可用编码器（结果缓存，可 force=True 强制刷新）。"""
    global _CAPS_CACHE
    with _CAPS_LOCK:
        if _CAPS_CACHE is not None and not force:
            return dict(_CAPS_CACHE)

    ff_exe = ffmod.ffmpeg()
    fp_exe = ffmod.ffprobe()
    avail: dict[str, bool] = {}

    with ThreadPoolExecutor(max_workers=len(ENCODER_ORDER)) as ex:
        futs = {
            enc_id: ex.submit(_probe_single_encoder, ff_exe, codec)
            for enc_id, codec, _ in ENCODER_ORDER
        }
        gpu_fut = ex.submit(_detect_gpu_name)
        for enc_id, fut in futs.items():
            try:
                avail[enc_id] = bool(fut.result(timeout=25))
            except Exception:
                avail[enc_id] = False
        try:
            gpu_name = gpu_fut.result(timeout=10)
        except Exception:
            gpu_name = ""

    encoders = [
        {"id": enc_id, "codec": codec, "label": label, "available": avail.get(enc_id, False)}
        for enc_id, codec, label in ENCODER_ORDER
    ]
    best = next((e["id"] for e in encoders if e["available"]), None)
    best_label = next((e["label"] for e in encoders if e["id"] == best), "不可用")
    res = {
        "ffmpeg": ff_exe,
        "ffprobe": fp_exe,
        "gpu_name": gpu_name,
        "encoders": encoders,
        "best_encoder": best,
        "best_label": best_label,
        "presets": [asdict(p) for p in PRESETS.values()],
    }
    with _CAPS_LOCK:
        _CAPS_CACHE = dict(res)
    return res


def pick_encoder(caps: dict, want: str = "auto") -> dict | None:
    """按用户选择或自动优先级选取可用编码器。"""
    encs = caps.get("encoders") or []
    by_id = {e["id"]: e for e in encs if e.get("available")}
    w = (want or "auto").strip().lower()
    if w in by_id:
        return by_id[w]
    if w == "cpu":
        for cid in ("cpu-av1", "cpu-hevc", "cpu-h264"):
            if cid in by_id:
                return by_id[cid]
    for enc_id, _, _ in ENCODER_ORDER:
        if enc_id in by_id:
            return by_id[enc_id]
    return None


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str:
        return 0.0
    if "/" in rate_str:
        try:
            n_s, d_s = rate_str.split("/", 1)
            n, d = float(n_s), float(d_s)
            if d != 0 and n > 0:
                val = n / d
                return val if 1.0 <= val <= 240.0 else 0.0
        except Exception:
            return 0.0
    try:
        val = float(rate_str)
        return val if 1.0 <= val <= 240.0 else 0.0
    except Exception:
        return 0.0


def probe_video(path: str | Path) -> dict:
    """详细探测视频流、音轨、字幕、HDR 元数据与实际码率（自动跳过 attached_pic 封面流）。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"文件不存在：{p}")
    size_bytes = p.stat().st_size
    proc = subprocess.run(
        [
            ffmod.ffprobe(), "-v", "error",
            "-show_streams", "-show_format", "-of", "json", str(p),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, creationflags=_NO_WINDOW,
    )
    if proc.returncode != 0 or not proc.stdout:
        tail = (proc.stderr or "").strip().splitlines()[-3:]
        raise RuntimeError("ffprobe 解析失败：" + " / ".join(tail))

    root = json.loads(proc.stdout)
    fmt = root.get("format") or {}
    streams = root.get("streams") or []

    v_stream = None
    v_stream_idx = 0
    seen_v = 0
    a_streams: list[dict] = []
    sub_codecs: list[str] = []

    for st in streams:
        ctype = st.get("codec_type")
        if ctype == "video":
            disp = st.get("disposition") or {}
            is_pic = int(disp.get("attached_pic") or 0) == 1
            if not is_pic and v_stream is None:
                v_stream = st
                v_stream_idx = seen_v
            seen_v += 1
        elif ctype == "audio":
            a_streams.append(st)
        elif ctype == "subtitle":
            sub_codecs.append(str(st.get("codec_name") or "").lower())

    if v_stream is None:
        raise RuntimeError("未找到有效视频轨")

    duration = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    fps = _parse_fps(v_stream.get("avg_frame_rate")) or _parse_fps(v_stream.get("r_frame_rate")) or 30.0
    video_codec = str(v_stream.get("codec_name") or "").lower()
    pix_fmt = str(v_stream.get("pix_fmt") or "").lower()

    color_trc = str(v_stream.get("color_transfer") or "").lower()
    color_prim = str(v_stream.get("color_primaries") or "").lower()
    color_space = str(v_stream.get("color_space") or "").lower()
    is_hdr = color_trc in ("smpte2084", "arib-std-b67")

    field_order = str(v_stream.get("field_order") or "").lower()
    is_interlaced = field_order in ("tt", "bb", "tb", "bt")

    is_rotated = False
    tags = v_stream.get("tags") or {}
    if str(tags.get("rotate") or "0").strip() not in ("", "0"):
        is_rotated = True
    for sd in (v_stream.get("side_data_list") or []):
        sdt = str(sd.get("side_data_type") or "").lower()
        rot = sd.get("rotation")
        if "rotation" in sdt or (rot is not None and abs(float(rot)) > 0.1):
            is_rotated = True
            break

    audio_codecs = [str(a.get("codec_name") or "").lower() for a in a_streams]
    audio_bitrate_bps = 0
    for a in a_streams:
        try:
            audio_bitrate_bps += int(a.get("bit_rate") or 0)
        except Exception:
            pass
    if a_streams and audio_bitrate_bps <= 0:
        audio_bitrate_bps = 192_000 * len(a_streams)

    total_kbps = int(round((size_bytes * 8.0) / max(duration, 0.1) / 1000.0)) if duration > 0 else 0
    try:
        v_br = int(v_stream.get("bit_rate") or 0)
    except Exception:
        v_br = 0
    if v_br > 0:
        src_video_kbps = int(round(v_br / 1000.0))
    else:
        src_video_kbps = max(200, total_kbps - int(round(audio_bitrate_bps / 1000.0))) if total_kbps > 0 else 0

    has_text_subs = any(c not in _BITMAP_SUB_CODECS for c in sub_codecs)

    return {
        "path": str(p),
        "name": p.name,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "video_codec": video_codec,
        "video_stream_idx": v_stream_idx,
        "pix_fmt": pix_fmt,
        "duration": round(duration, 3),
        "size_bytes": size_bytes,
        "total_kbps": total_kbps,
        "src_video_kbps": src_video_kbps,
        "audio_codecs": audio_codecs,
        "audio_codec": audio_codecs[0] if audio_codecs else "",
        "audio_bitrate_kbps": int(round(audio_bitrate_bps / 1000.0)),
        "has_subs": bool(sub_codecs),
        "has_text_subs": has_text_subs,
        "sub_codecs": sub_codecs,
        "is_hdr": is_hdr,
        "color_transfer": color_trc,
        "color_primaries": color_prim,
        "color_space": color_space,
        "is_interlaced": is_interlaced,
        "is_rotated": is_rotated,
    }


def compute_target_plan(
    info: dict,
    preset_key: str = "medium",
    cap_to_source: bool = True,
    preserve_tracks: bool = True,
) -> dict:
    """计算目标码率、预估输出体积、节省比例以及是否「源已足够小」。"""
    preset = PRESETS.get(preset_key) or PRESETS["medium"]
    w = max(1, int(info.get("width") or 0))
    h = max(1, int(info.get("height") or 0))
    fps = float(info.get("fps") or 30.0)
    dur = float(info.get("duration") or 0.0)
    size_bytes = int(info.get("size_bytes") or 0)
    src_v_kbps = int(info.get("src_video_kbps") or 0)
    a_kbps = int(info.get("audio_bitrate_kbps") or 0) if preserve_tracks else 0

    bpp_kbps = max(400, int(round(w * h * fps * preset.bpp / 1000.0)))
    already_small = bool(src_v_kbps > 0 and src_v_kbps <= int(bpp_kbps * 1.05))

    if cap_to_source and src_v_kbps > 0:
        capped = max(400, int(round(src_v_kbps * 0.85)))
        target_kbps = min(bpp_kbps, capped)
    else:
        target_kbps = bpp_kbps

    if dur > 0:
        est_bytes = int(round(((target_kbps + a_kbps) * 1000.0 / 8.0) * dur * 1.02))
    else:
        est_bytes = size_bytes

    est_ratio = (est_bytes / size_bytes) if size_bytes > 0 else 1.0
    return {
        "preset": preset.key,
        "bpp_kbps": bpp_kbps,
        "target_kbps": target_kbps,
        "est_bytes": est_bytes,
        "est_ratio": round(est_ratio, 3),
        "already_small": already_small,
        "capped": bool(target_kbps < bpp_kbps),
    }


def is_mp4_faststart(path: str | Path) -> bool:
    """检查 MP4 顶层 box 中 moov 是否在 mdat 之前（完整支持 >4GB 的 64-bit box）。"""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            total = f.tell()
            pos = 0
            while pos + 8 <= total:
                f.seek(pos)
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                sz = int.from_bytes(hdr[:4], "big")
                typ = hdr[4:8].decode("latin1", errors="ignore")
                if typ == "moov":
                    return True
                if typ == "mdat":
                    return False
                if sz == 1:
                    ext = f.read(8)
                    if len(ext) < 8:
                        return False
                    sz = int.from_bytes(ext, "big")
                if sz < 8:
                    return False
                pos += sz
    except OSError:
        return False
    return False


def make_cover_jpeg(video_path: str | Path, duration: float) -> str | None:
    """抽一帧代表画面作为 MP4 内嵌封面（Windows 资源管理器无 AV1/HEVC 扩展也能显示缩略图）。"""
    at = min(30.0, max(0.2, duration * 0.05)) if duration > 0.5 else 0.0
    out_file = os.path.join(tempfile.gettempdir(), f"dc_shrink_cover_{uuid.uuid4().hex[:10]}.jpg")
    cmd = [
        ffmod.ffmpeg(), "-hide_banner", "-v", "error", "-y",
        "-ss", f"{at:.3f}", "-i", str(video_path),
        "-frames:v", "1", "-vf", "scale=640:-2:flags=lanczos", "-q:v", "3",
        out_file,
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
            creationflags=_NO_WINDOW,
        )
        if proc.returncode == 0 and os.path.isfile(out_file) and os.path.getsize(out_file) > 1000:
            return out_file
    except Exception:
        pass
    try:
        if os.path.exists(out_file):
            os.remove(out_file)
    except OSError:
        pass
    return None


def build_encode_args(
    info: dict,
    out_path: str,
    encoder_id: str,
    preset_key: str,
    target_kbps: int,
    preserve_tracks: bool = True,
    faststart: bool = True,
    embed_cover: bool = True,
    cover_jpeg: str | None = None,
    hw_decode: bool = True,
) -> list[str]:
    """构造修复全部边界情况的 FFmpeg 编码参数列表。"""
    preset = PRESETS.get(preset_key) or PRESETS["medium"]
    is_mp4 = out_path.lower().endswith(".mp4")
    is_nvenc = encoder_id in ("av1", "hevc", "h264")
    with_cover = bool(is_mp4 and embed_cover and cover_jpeg and os.path.isfile(cover_jpeg))

    # 10-bit / HDR / 隔行 / 旋转 / 罕见 4:4:4 源使用 CUDA 全 GPU 表面容易触发滤镜格式冲突，改用软解更稳
    pix_fmt = str(info.get("pix_fmt") or "")
    safe_cuda_decode = (
        hw_decode
        and is_nvenc
        and not info.get("is_hdr")
        and not info.get("is_interlaced")
        and not info.get("is_rotated")
        and "444" not in pix_fmt
        and "422" not in pix_fmt
    )

    kbps = max(400, int(target_kbps))
    maxr = int(round(kbps * 1.6))
    buf = int(round(kbps * 3.0))
    gop = str(max(24, int(round(float(info.get("fps") or 30.0) * 4))))

    args: list[str] = [
        ffmod.ffmpeg(), "-hide_banner", "-nostdin", "-y",
        "-progress", "pipe:1", "-loglevel", "error",
    ]
    if safe_cuda_decode:
        args += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]

    args += ["-i", str(info["path"])]
    if with_cover:
        args += ["-i", str(cover_jpeg)]

    # 显式映射主视频流（跳过源文件中可能存在的 attached_pic 封面流）
    v_idx = int(info.get("video_stream_idx") or 0)
    args += ["-map", f"0:v:{v_idx}"]

    if preserve_tracks:
        args += ["-map", "0:a?"]
        if info.get("has_subs"):
            if is_mp4:
                if info.get("has_text_subs"):
                    args += ["-map", "0:s?"]
            else:
                args += ["-map", "0:s?"]

    if with_cover:
        args += ["-map", "1:v:0"]

    # ---- 主视频流编码参数（使用 -c:v:0 避免覆盖封面流） ----
    if encoder_id == "av1":
        args += [
            "-c:v:0", "av1_nvenc", "-preset", "p7", "-rc", "vbr",
            "-b:v:0", f"{kbps}k", "-maxrate:v:0", f"{maxr}k", "-bufsize:v:0", f"{buf}k",
            "-spatial-aq", "1", "-temporal-aq", "1", "-g", gop,
        ]
    elif encoder_id == "hevc":
        args += [
            "-c:v:0", "hevc_nvenc", "-preset", "p7", "-rc", "vbr",
            "-b:v:0", f"{kbps}k", "-maxrate:v:0", f"{maxr}k", "-bufsize:v:0", f"{buf}k",
            "-spatial-aq", "1", "-aq-strength", "8", "-temporal-aq", "1", "-g", gop,
        ]
    elif encoder_id == "h264":
        args += [
            "-c:v:0", "h264_nvenc", "-preset", "p7", "-rc", "vbr",
            "-b:v:0", f"{kbps}k", "-maxrate:v:0", f"{maxr}k", "-bufsize:v:0", f"{buf}k",
            "-spatial-aq", "1", "-aq-strength", "8", "-g", gop,
        ]
    elif encoder_id == "cpu-av1":
        args += [
            "-c:v:0", "libsvtav1", "-crf", str(preset.cpu_crf),
            "-preset", "6", "-svtav1-params", "tune=0:film-grain=0",
        ]
    elif encoder_id == "cpu-hevc":
        args += [
            "-c:v:0", "libx265", "-crf", str(preset.cpu_crf),
            "-preset", "slow", "-x265-params", "log-level=error",
        ]
    else:
        args += [
            "-c:v:0", "libx264", "-crf", str(max(16, preset.cpu_crf - 2)),
            "-preset", "medium",
        ]

    # ---- HDR 色彩元数据透传（修复原版花括号缺失与 HLG 写死 PQ 的问题） ----
    if info.get("is_hdr"):
        trc = info.get("color_transfer") or "smpte2084"
        prim = info.get("color_primaries") or "bt2020"
        csp = info.get("color_space") or "bt2020nc"
        args += ["-color_primaries", prim, "-color_trc", trc, "-colorspace", csp]
        if encoder_id in ("av1", "hevc", "cpu-av1", "cpu-hevc"):
            args += ["-pix_fmt:v:0", "p010le"]

    # ---- 音轨：容器安全则直拷，否则自动转 AAC 192k ----
    if preserve_tracks and info.get("audio_codecs"):
        if is_mp4:
            all_safe = all(c in _MP4_COPY_AUDIO_CODECS for c in info["audio_codecs"])
            if all_safe:
                args += ["-c:a", "copy"]
            else:
                args += ["-c:a", "aac", "-b:a", "192k"]
        else:
            args += ["-c:a", "copy"]
    else:
        args += ["-an"]

    # ---- MP4 封面内嵌 ----
    if with_cover:
        args += ["-c:v:1", "mjpeg", "-disposition:v:1", "attached_pic"]

    # ---- 字幕 ----
    if preserve_tracks and info.get("has_subs"):
        if is_mp4:
            if info.get("has_text_subs"):
                args += ["-c:s", "mov_text"]
        else:
            args += ["-c:s", "copy"]

    args += ["-map_metadata", "0"]
    if preserve_tracks:
        args += ["-map_chapters", "0"]
    args += ["-max_muxing_queue_size", "4096"]

    if is_mp4:
        if encoder_id in ("hevc", "cpu-hevc"):
            args += ["-tag:v:0", "hvc1"]
        if faststart:
            args += ["-movflags", "+faststart"]

    args.append(out_path)
    return args


def _parse_time_str(t: str) -> float:
    parts = (t or "").strip().split(":")
    secs = 0.0
    for p in parts:
        try:
            secs = secs * 60.0 + float(p)
        except ValueError:
            return 0.0
    return secs


def send_to_recycle_bin(path: str | Path) -> bool:
    """Windows 下将文件安全移入系统回收站（绝不永久删除）。"""
    p = str(Path(path).resolve())
    if not os.path.exists(p):
        return False
    if os.name != "nt":
        return False

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", ctypes.c_void_p),
            ("wFunc", ctypes.c_uint),
            ("pFrom", ctypes.c_wchar_p),
            ("pTo", ctypes.c_wchar_p),
            ("fFlags", ctypes.c_ushort),
            ("fAnyOperationsAborted", ctypes.c_int),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", ctypes.c_wchar_p),
        ]

    FO_DELETE = 0x0003
    FOF_SILENT = 0x0004
    FOF_NOCONFIRMATION = 0x0010
    FOF_ALLOWUNDO = 0x0040
    FOF_NOERRORUI = 0x0400

    op = SHFILEOPSTRUCTW()
    op.wFunc = FO_DELETE
    op.pFrom = p + "\0\0"
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
    res = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    return res == 0 and not op.fAnyOperationsAborted


def _run_ffmpeg_encode(
    args: list[str],
    duration: float,
    on_progress: Callable[[dict], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[bool, str]:
    """执行一次 ffmpeg 编码：实时解析 -progress，并行消费 stderr 防死锁，支持随时取消。"""
    proc = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_NO_WINDOW,
    )

    err_lines: list[str] = []

    def _drain_stderr() -> None:
        try:
            assert proc.stderr is not None
            for line in proc.stderr:
                s = line.strip()
                if s:
                    err_lines.append(s)
                    if len(err_lines) > 40:
                        del err_lines[:20]
        except Exception:
            pass

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_err.start()

    # 独立取消监听线程：cancel_event 置位后立刻杀掉 ffmpeg（即使 pipe 阻塞）
    stop_watch = threading.Event()

    def _watch_cancel() -> None:
        if cancel_event is None:
            return
        while not stop_watch.is_set():
            if cancel_event.is_set():
                try:
                    if proc.poll() is None:
                        proc.kill()
                except Exception:
                    pass
                return
            stop_watch.wait(0.15)

    t_watch = threading.Thread(target=_watch_cancel, daemon=True)
    t_watch.start()

    cur_time_s = 0.0
    cur_speed = 0.0
    cur_bytes = 0
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                break
            if "=" not in raw:
                continue
            k, v = raw.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k == "out_time_us":
                try:
                    us = int(v)
                    if us >= 0:
                        cur_time_s = us / 1_000_000.0
                except ValueError:
                    pass
            elif k == "out_time" and cur_time_s <= 0:
                cur_time_s = _parse_time_str(v)
            elif k == "total_size":
                try:
                    cur_bytes = max(0, int(v))
                except ValueError:
                    pass
            elif k == "speed":
                try:
                    cur_speed = float(v.rstrip("x").strip())
                except ValueError:
                    pass
            elif k == "progress":
                pct = 100 if v == "end" else (
                    int(max(0, min(99, round(cur_time_s / duration * 100.0)))) if duration > 0 else 0
                )
                if on_progress is not None:
                    on_progress({
                        "percent": pct,
                        "speed": round(cur_speed, 2),
                        "out_bytes": cur_bytes,
                        "out_time": round(cur_time_s, 1),
                    })
        proc.wait()
    finally:
        stop_watch.set()
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
        t_err.join(timeout=2.0)

    if cancel_event is not None and cancel_event.is_set():
        return False, "已取消"
    if proc.returncode != 0:
        tail = "\n".join(err_lines[-8:])
        return False, f"ffmpeg 退出码 {proc.returncode}" + (f"\n{tail}" if tail else "")
    return True, ""


def verify_compressed_output(
    src_info: dict,
    out_path: str | Path,
    preserve_tracks: bool = True,
    require_smaller: bool = True,
) -> dict:
    """5 项自动验片护栏（任一项不通过直接抛出 RuntimeError，绝不触碰原文件）：
    1. 文件存在且有效视频流（宽/高 > 0）；
    2. 时长对齐（误差 <= max(2.0s, 原时长 2%)，防中途截断）；
    3. 音轨保留（开启保留音轨且原片有音轨时，新片必须有音轨）；
    4. 片尾 1 帧实解（验证尾部封装未损坏）；
    5. 体积确实小于原片（防止反向膨胀覆盖）。
    """
    op = Path(out_path).resolve()
    if not op.is_file():
        raise RuntimeError("压缩输出文件不存在")
    out_bytes = op.stat().st_size
    if out_bytes < 1024:
        raise RuntimeError("压缩输出文件过小或为空")

    src_bytes = int(src_info.get("size_bytes") or 0)
    if require_smaller and src_bytes > 0 and out_bytes >= src_bytes:
        raise RuntimeError(
            f"压缩后体积（{out_bytes / 1048576:.1f} MB）未小于原文件（{src_bytes / 1048576:.1f} MB），已自动保留原文件"
        )

    out_info = probe_video(op)
    if int(out_info.get("width") or 0) <= 0 or int(out_info.get("height") or 0) <= 0:
        raise RuntimeError("输出视频分辨率异常")

    src_dur = float(src_info.get("duration") or 0.0)
    out_dur = float(out_info.get("duration") or 0.0)
    if src_dur > 1.0:
        tol = max(0.5, src_dur * 0.02)
        if abs(out_dur - src_dur) > tol:
            raise RuntimeError(
                f"时长校验不通过：原片 {src_dur:.1f}s，新片 {out_dur:.1f}s（差异超过 {tol:.1f}s）"
            )

    if preserve_tracks and src_info.get("audio_codecs"):
        if not out_info.get("audio_codecs"):
            raise RuntimeError("音轨校验不通过：原片含音轨但新片丢失音轨")

    # 第 4 项：片尾 1 帧真实解码，排除封装尾损坏
    tail_ss = max(0.0, out_dur - 1.0) if out_dur > 1.2 else 0.0
    chk_cmd = [
        ffmod.ffmpeg(), "-hide_banner", "-v", "error",
        "-ss", f"{tail_ss:.3f}", "-i", str(op),
        "-frames:v", "1", "-f", "null", "-",
    ]
    proc = subprocess.run(
        chk_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        creationflags=_NO_WINDOW,
    )
    if proc.returncode != 0:
        tail_err = (proc.stderr or "").strip().splitlines()[-2:]
        raise RuntimeError("片尾帧解码校验失败：" + (" / ".join(tail_err) or f"exit {proc.returncode}"))

    return out_info


def replace_original_with_compressed(
    src_path: str | Path,
    compressed_path: str | Path,
    preserve_tracks: bool = True,
    require_smaller: bool = True,
) -> dict:
    """两段式安全替换：完成 5 项自动验片 → 老文件安全移入 Windows 回收站 → 压缩文件接管原名。"""
    src = Path(src_path).resolve()
    comp = Path(compressed_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"原文件不存在：{src}")
    if not comp.is_file():
        raise FileNotFoundError(f"压缩文件不存在：{comp}")
    if os.path.normcase(str(src)) == os.path.normcase(str(comp)):
        raise RuntimeError("源路径与压缩文件路径相同，无需替换")

    src_info = probe_video(src)
    verify_compressed_output(
        src_info,
        comp,
        preserve_tracks=preserve_tracks,
        require_smaller=require_smaller,
    )

    src_bytes = int(src_info["size_bytes"])
    out_bytes = comp.stat().st_size
    same_ext = src.suffix.lower() == comp.suffix.lower()
    target_path = src if same_ext else src.with_suffix(comp.suffix)

    if not same_ext and target_path.exists() and os.path.normcase(str(target_path)) != os.path.normcase(str(comp)):
        raise RuntimeError(f"目标路径已存在同名文件：{target_path.name}，已中止替换以防误覆盖")

    if not send_to_recycle_bin(src):
        raise RuntimeError("无法将原文件移入 Windows 回收站（可能正在被播放器占用），已保留双方文件")

    try:
        shutil.move(str(comp), str(target_path))
    except Exception as exc:
        raise RuntimeError(
            f"原文件已移入回收站，但重命名新文件失败（新文件仍完好保存在 {comp.name}）：{exc}"
        )

    return {
        "ok": True,
        "src_path": str(src),
        "compressed_path": str(comp),
        "final_path": str(target_path),
        "src_bytes": src_bytes,
        "out_bytes": out_bytes,
        "saved_bytes": max(0, src_bytes - out_bytes),
        "ext_changed": not same_ext,
    }


def allocate_output_path(src_path: str | Path, out_dir: str | None, container: str) -> Path:
    """生成不覆盖已有文件的输出路径（原名.compressed.mp4 / -1 / -2 ...）。"""
    src = Path(src_path).resolve()
    dst_dir = Path(out_dir).resolve() if (out_dir and str(out_dir).strip()) else src.parent
    dst_dir.mkdir(parents=True, exist_ok=True)
    ext = container.lstrip(".").lower()
    stem = src.stem
    cand = dst_dir / f"{stem}.compressed.{ext}"
    idx = 1
    while cand.exists():
        cand = dst_dir / f"{stem}.compressed-{idx}.{ext}"
        idx += 1
    return cand


def shrink_one(
    info: dict,
    *,
    encoder_id: str,
    preset_key: str = "medium",
    container: str = "mp4",
    out_dir: str | None = None,
    preserve_tracks: bool = True,
    faststart: bool = True,
    embed_cover: bool = True,
    cap_to_source: bool = True,
    skip_if_small: bool = False,
    replace_source: bool = False,
    on_progress: Callable[[dict], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """压缩单个视频文件，返回结构化结果。"""
    src_path = Path(info["path"]).resolve()
    ext = "mkv" if str(container).lower() == "mkv" else "mp4"
    plan = compute_target_plan(info, preset_key, cap_to_source=cap_to_source, preserve_tracks=preserve_tracks)

    if skip_if_small and plan["already_small"]:
        return {
            "ok": True,
            "skipped": True,
            "reason": "源视频码率已低于目标档位，已跳过",
            "src_path": str(src_path),
            "out_path": str(src_path),
            "src_bytes": int(info["size_bytes"]),
            "out_bytes": int(info["size_bytes"]),
            "target_kbps": plan["target_kbps"],
            "seconds": 0.0,
            "replaced": False,
        }

    # 先写到同目录临时文件，成功校验后再落最终目标路径，绝不留下半成品
    final_out = allocate_output_path(src_path, None if replace_source else out_dir, ext)
    tmp_out = final_out.parent / f".{final_out.stem}.{uuid.uuid4().hex[:8]}.shrinking.{ext}"

    cover_jpeg: str | None = None
    if ext == "mp4" and embed_cover:
        cover_jpeg = make_cover_jpeg(src_path, float(info.get("duration") or 0.0))

    t0 = time.monotonic()
    ok = False
    err = ""
    try:
        args = build_encode_args(
            info=info,
            out_path=str(tmp_out),
            encoder_id=encoder_id,
            preset_key=preset_key,
            target_kbps=plan["target_kbps"],
            preserve_tracks=preserve_tracks,
            faststart=faststart,
            embed_cover=embed_cover,
            cover_jpeg=cover_jpeg,
            hw_decode=True,
        )
        ok, err = _run_ffmpeg_encode(
            args,
            duration=float(info.get("duration") or 0.0),
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
        # 仅在未取消且用了 CUDA 硬解失败时回退软件解码重试一次（修复原版取消后仍重试 Bug）
        used_hw = "-hwaccel" in args
        if not ok and used_hw and not (cancel_event is not None and cancel_event.is_set()):
            try:
                if tmp_out.exists():
                    tmp_out.unlink()
            except OSError:
                pass
            args_sw = build_encode_args(
                info=info,
                out_path=str(tmp_out),
                encoder_id=encoder_id,
                preset_key=preset_key,
                target_kbps=plan["target_kbps"],
                preserve_tracks=preserve_tracks,
                faststart=faststart,
                embed_cover=embed_cover,
                cover_jpeg=cover_jpeg,
                hw_decode=False,
            )
            ok, err = _run_ffmpeg_encode(
                args_sw,
                duration=float(info.get("duration") or 0.0),
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
    finally:
        if cover_jpeg:
            try:
                os.remove(cover_jpeg)
            except OSError:
                pass

    elapsed = round(time.monotonic() - t0, 1)
    if not ok or not tmp_out.is_file() or tmp_out.stat().st_size < 1024:
        try:
            if tmp_out.exists():
                tmp_out.unlink()
        except OSError:
            pass
        return {
            "ok": False,
            "skipped": False,
            "cancelled": bool(cancel_event is not None and cancel_event.is_set()),
            "error": err or "编码输出为空",
            "src_path": str(src_path),
            "out_path": "",
            "src_bytes": int(info["size_bytes"]),
            "out_bytes": 0,
            "target_kbps": plan["target_kbps"],
            "seconds": elapsed,
            "replaced": False,
        }

    # 基础输出完整性校验
    out_bytes = tmp_out.stat().st_size
    replaced = False
    if replace_source:
        # 复用 5 项严格验片护栏，全部通过后才移入回收站并替换原文件
        try:
            verify_compressed_output(
                info,
                tmp_out,
                preserve_tracks=preserve_tracks,
                require_smaller=True,
            )
        except Exception as exc:
            try:
                tmp_out.unlink()
            except OSError:
                pass
            return {
                "ok": False,
                "skipped": False,
                "cancelled": False,
                "error": f"验片未通过，已保留原文件：{exc}",
                "src_path": str(src_path),
                "out_path": "",
                "src_bytes": int(info["size_bytes"]),
                "out_bytes": 0,
                "target_kbps": plan["target_kbps"],
                "seconds": elapsed,
                "replaced": False,
            }

        same_ext = src_path.suffix.lower() == f".{ext}"
        target_replaced = src_path if same_ext else src_path.with_suffix(f".{ext}")
        if send_to_recycle_bin(src_path):
            try:
                shutil.move(str(tmp_out), str(target_replaced))
                final_out = target_replaced
                replaced = True
            except Exception as exc:
                # 极少数情况移动失败则保留在 final_out
                shutil.move(str(tmp_out), str(final_out))
                err = f"原文件已入回收站但回写原名失败，新文件保存在 {final_out.name}：{exc}"
        else:
            shutil.move(str(tmp_out), str(final_out))
            err = "移入回收站失败，已改为保留原文件并输出为新文件"
    else:
        shutil.move(str(tmp_out), str(final_out))

    fs_ok = is_mp4_faststart(final_out) if ext == "mp4" else False
    return {
        "ok": True,
        "skipped": False,
        "cancelled": False,
        "warning": err,
        "src_path": str(src_path),
        "out_path": str(final_out),
        "src_bytes": int(info["size_bytes"]),
        "out_bytes": out_bytes,
        "ratio": round(out_bytes / max(1, int(info["size_bytes"])), 3),
        "target_kbps": plan["target_kbps"],
        "seconds": elapsed,
        "faststart_ok": fs_ok,
        "replaced": replaced,
    }


def collect_video_files(paths: list[str], exclude_compressed: bool = True) -> list[str]:
    """展开传入的文件或文件夹路径列表，去重并过滤非视频文件。"""
    out: list[str] = []
    seen: set[str] = set()
    for raw in (paths or []):
        p = Path(str(raw))
        if p.is_file():
            if p.suffix.lower() in VIDEO_EXTS:
                key = os.path.normcase(str(p.resolve()))
                if key not in seen:
                    seen.add(key)
                    out.append(str(p.resolve()))
        elif p.is_dir():
            for fp in sorted(p.rglob("*")):
                if not fp.is_file():
                    continue
                if fp.suffix.lower() not in VIDEO_EXTS:
                    continue
                if exclude_compressed and ".compressed." in fp.name.lower():
                    continue
                if ".shrinking." in fp.name.lower():
                    continue
                key = os.path.normcase(str(fp.resolve()))
                if key not in seen:
                    seen.add(key)
                    out.append(str(fp.resolve()))
    return out
