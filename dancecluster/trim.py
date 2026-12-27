"""原生视频裁剪引擎（替代并升级 E:\\VideoDiff\\VideoTrim.ps1，修复原版全部缺陷）。

相比原版 VideoTrim.ps1 修复与升级的 9 项关键能力：
1. 真实关键帧对齐检测：用 ffprobe 探测目标切点 ±0.05s 内是否存在真实关键帧，不再假设「整数秒=关键帧」，避免无损流拷贝造成黑屏、音画不同步或半秒误差；
2. 无音轨视频安全：使用 `-map 0:v:0 -map 0:a:0?`，并复用 shrink.probe_video 跳过 attached_pic 封面流，不再因无音轨崩溃；
3. 取消任务立即终止：取消时绝不误触发 CPU libx264 回退，立刻清理临时文件；
4. 跨分辨率/HDR/编码器自适应：不再写死 h264_nvenc + yuv420p（突破 H.264 4096px 上限支持 5K/8K，保留 10-bit HDR 色彩元数据，MP4 强制 faststart）；
5. 音画精准同步：重编码路径采用精确入点 + AAC 192k 重编音频消除帧边界偏移，流拷贝路径保持零重编；
6. 支持片头 + 片尾裁剪：兼容批量切片头 N 秒，同时支持切片尾 M 秒与前端播放器可视化选点；
7. 关联 Funscript 自动同步平移：裁剪片头/片尾时自动按实际切点平移并插值裁剪所有关联多轴脚本，同时在「源脚本备份」中保留只读原稿；
8. 校验前置与输出体检：先验证时长再建 `.bak`，输出文件经流/时长/音轨/尾帧校验后才原子替换原文件；完全兼容原版 `<原名>.bak<后缀>` 备份与一键还原；
9. 实时进度解析与无死锁管道：通过 ffmpeg `-progress pipe:1` 实时上报百分比与倍率速度。
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from . import ffmpeg as ffmod
from . import funscript, scripts, shrink

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

_FILMSTRIP_LOCK = threading.Lock()
_FILMSTRIP_CACHE: OrderedDict[tuple, bytes] = OrderedDict()
_KF_LOCK = threading.Lock()
_KF_CACHE: OrderedDict[tuple, list[float]] = OrderedDict()

TRIM_MODES = ("smart", "reencode", "copy")
TRIM_PRESETS = {
    "fast": {"nvenc": "p1", "x264": "veryfast", "x265": "veryfast", "svtav1": "8", "cq": 22, "crf": 21, "label": "最快 (p1)"},
    "balanced": {"nvenc": "p4", "x264": "medium", "x265": "medium", "svtav1": "6", "cq": 19, "crf": 19, "label": "均衡 · 推荐 (p4)"},
    "quality": {"nvenc": "p6", "x264": "slow", "x265": "slow", "svtav1": "4", "cq": 16, "crf": 17, "label": "最高画质 (p6)"},
}


def bak_path_for(video_path: str | Path) -> Path:
    """兼容 VideoTrim.ps1 命名规范：<stem>.bak<ext>。"""
    v = Path(video_path)
    return v.parent / f"{v.stem}.bak{v.suffix}"


def script_trim_bak_dir(video_path: str | Path) -> Path:
    """裁剪前的同级脚本快照目录（用于「用 .bak 还原」时一并恢复原时间轴）。"""
    v = Path(video_path)
    return v.parent / scripts.BACKUP_DIR / v.stem / "_trim_pre"


def find_nearest_keyframe(video_path: str | Path, target_sec: float, window_before: float = 2.0, window_after: float = 0.5) -> float | None:
    """用 ffprobe 探测 target_sec 附近真实视频关键帧时间（秒）；未找到返回 None。"""
    if target_sec <= 0.001:
        return 0.0
    fp_exe = ffmod.ffprobe()
    lo = max(0.0, target_sec - window_before)
    hi = target_sec + window_after
    cmd = [
        fp_exe,
        "-v", "error",
        "-read_intervals", f"{lo:.3f}%{hi:.3f}",
        "-select_streams", "v:0",
        "-skip_frame", "nokey",
        "-show_entries", "frame=best_effort_timestamp_time,pts_time",
        "-of", "csv=p=0",
        str(video_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            creationflags=_NO_WINDOW,
        )
        if proc.returncode != 0:
            return None
        pts_list: list[float] = []
        for line in proc.stdout.splitlines():
            for part in line.strip().split(","):
                part = part.strip()
                if not part or part == "N/A":
                    continue
                try:
                    pts_list.append(float(part))
                    break
                except ValueError:
                    continue
        if not pts_list:
            return None
        # 返回距离 target_sec 最近的关键帧时间
        return min(pts_list, key=lambda t: abs(t - target_sec))
    except Exception:
        return None


def _pick_reencode_encoder(info: dict, caps: dict | None = None) -> dict:
    """根据分辨率、源编码格式和本机可用编码器，选择最稳妥的高画质编码器。"""
    if caps is None:
        caps = shrink.detect_encoders()
    avail = {e["id"]: e for e in caps.get("encoders", []) if e.get("available")}
    w = int(info.get("width") or 0)
    h = int(info.get("height") or 0)
    src_codec = str(info.get("video_codec") or "").lower()
    is_hdr = bool(info.get("is_hdr"))
    over_4k = (w > 4096 or h > 4096)

    # 优先顺序：若 >4K 或 HDR 禁止走 H.264（NVENC H.264 硬件上限 4096×4096，且不支持 10-bit HDR）
    pref: list[str] = []
    if over_4k or is_hdr:
        if "av1" in src_codec:
            pref = ["av1", "hevc", "cpu-av1", "cpu-hevc", "cpu-h264"]
        else:
            pref = ["hevc", "av1", "cpu-hevc", "cpu-av1", "cpu-h264"]
    else:
        if "av1" in src_codec:
            pref = ["av1", "hevc", "h264", "cpu-av1", "cpu-hevc", "cpu-h264"]
        elif "hevc" in src_codec or "265" in src_codec:
            pref = ["hevc", "h264", "av1", "cpu-hevc", "cpu-h264", "cpu-av1"]
        else:
            pref = ["h264", "hevc", "av1", "cpu-h264", "cpu-hevc", "cpu-av1"]

    for eid in pref:
        if eid in avail:
            return avail[eid]
    # 兜底
    for e in caps.get("encoders", []):
        if e.get("available"):
            return e
    return {"id": "cpu-h264", "codec": "libx264", "label": "x264 (CPU)", "gpu": False}


def _cpu_fallback_encoder(enc_id: str, over_4k: bool, caps: dict | None = None) -> dict:
    if caps is None:
        caps = shrink.detect_encoders()
    avail = {e["id"]: e for e in caps.get("encoders", []) if e.get("available")}
    order = ["cpu-hevc", "cpu-av1", "cpu-h264"] if (over_4k or enc_id in ("hevc", "av1")) else ["cpu-h264", "cpu-hevc", "cpu-av1"]
    for eid in order:
        if eid in avail:
            return avail[eid]
    return {"id": "cpu-h264", "codec": "libx264", "label": "x264 (CPU)", "gpu": False}


def _info_has_audio(info: dict | None) -> bool:
    if not info:
        return False
    return bool(info.get("audio_codecs") or info.get("audio_codec") or info.get("has_audio"))


def _build_reencode_args(
    src_path: Path,
    out_path: Path,
    info: dict,
    *,
    trim_start: float,
    target_dur: float,
    encoder_id: str,
    preset_key: str,
    use_hw_decode: bool = True,
) -> list[str]:
    pinfo = TRIM_PRESETS.get(preset_key, TRIM_PRESETS["balanced"])
    ext = out_path.suffix.lower().lstrip(".")
    is_mp4 = ext in ("mp4", "m4v", "mov")
    is_hdr = bool(info.get("is_hdr"))
    is_gpu = encoder_id in ("av1", "hevc", "h264")
    has_audio = _info_has_audio(info)
    v_idx = int(info.get("video_stream_idx") or 0)

    # 目标码率策略：采用恒定视觉质量 (CQ/CRF) + 合理上限（避免比原片无谓膨胀，也绝不降画质）
    src_kbps = int(info.get("src_video_kbps") or info.get("total_kbps") or 0)
    max_kbps = max(2500, int(round(src_kbps * 1.25))) if src_kbps > 0 else 0

    args: list[str] = ["-y", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1"]
    if is_gpu and use_hw_decode:
        args += ["-hwaccel", "cuda"]

    # 双段精准定位：输入前快跳到 (trim_start - 3s)，输入后再精确剪到帧，兼顾速度与帧级精度
    if trim_start > 4.0:
        fast_seek = max(0.0, trim_start - 3.0)
        fine_seek = trim_start - fast_seek
        args += ["-ss", f"{fast_seek:.6f}", "-i", str(src_path), "-ss", f"{fine_seek:.6f}"]
    elif trim_start > 0.0:
        args += ["-i", str(src_path), "-ss", f"{trim_start:.6f}"]
    else:
        args += ["-i", str(src_path)]

    if target_dur > 0.0:
        args += ["-t", f"{target_dur:.6f}"]

    # 显式仅选主视频流（跳过 attached_pic 封面流）与可选音轨（无音轨不报错）
    args += ["-map", f"0:v:{v_idx}"]
    if has_audio:
        args += ["-map", "0:a:0?"]
    args += ["-map_metadata", "0", "-avoid_negative_ts", "make_zero"]

    # 视频编码参数
    if encoder_id == "av1":
        args += ["-c:v", "av1_nvenc", "-preset", pinfo["nvenc"], "-rc", "vbr", "-cq", str(pinfo["cq"]), "-b:v", "0"]
        if max_kbps > 0:
            args += ["-maxrate", f"{max_kbps}k", "-bufsize", f"{max_kbps * 2}k"]
        args += ["-pix_fmt", "p010le" if is_hdr else "yuv420p"]
    elif encoder_id == "hevc":
        args += ["-c:v", "hevc_nvenc", "-preset", pinfo["nvenc"], "-rc", "vbr", "-cq", str(pinfo["cq"]), "-b:v", "0"]
        if max_kbps > 0:
            args += ["-maxrate", f"{max_kbps}k", "-bufsize", f"{max_kbps * 2}k"]
        args += ["-pix_fmt", "p010le" if is_hdr else "yuv420p"]
        if is_mp4:
            args += ["-tag:v", "hvc1"]
    elif encoder_id == "h264":
        args += ["-c:v", "h264_nvenc", "-preset", pinfo["nvenc"], "-rc", "vbr", "-cq", str(pinfo["cq"]), "-b:v", "0"]
        if max_kbps > 0:
            args += ["-maxrate", f"{max_kbps}k", "-bufsize", f"{max_kbps * 2}k"]
        args += ["-pix_fmt", "yuv420p"]
    elif encoder_id == "cpu-av1":
        args += ["-c:v", "libsvtav1", "-preset", pinfo["svtav1"], "-crf", str(pinfo["crf"])]
        args += ["-pix_fmt", "yuv420p10le" if is_hdr else "yuv420p"]
    elif encoder_id == "cpu-hevc":
        args += ["-c:v", "libx265", "-preset", pinfo["x265"], "-crf", str(pinfo["crf"])]
        args += ["-pix_fmt", "yuv420p10le" if is_hdr else "yuv420p"]
        if is_mp4:
            args += ["-tag:v", "hvc1"]
    else:
        args += ["-c:v", "libx264", "-preset", pinfo["x264"], "-crf", str(pinfo["crf"]), "-pix_fmt", "yuv420p"]

    # 透传真实色彩元数据（保留 HDR PQ/HLG，避免发灰）
    cp = str(info.get("color_primaries") or "").strip()
    ct = str(info.get("color_transfer") or "").strip()
    cs = str(info.get("color_space") or "").strip()
    if cp and cp != "unknown":
        args += ["-color_primaries", cp]
    if ct and ct != "unknown":
        args += ["-color_trc", ct]
    if cs and cs != "unknown":
        args += ["-colorspace", cs]

    # 音频：重编码路径使用 AAC 192k 保证任意小数切点采样级同步，无音轨不写音频参数
    if has_audio:
        args += ["-c:a", "aac", "-b:a", "192k", "-af", "aresample=async=1:first_pts=0"]

    if is_mp4:
        args += ["-movflags", "+faststart"]

    args.append(str(out_path))
    return args


def _run_ffmpeg_progress(
    args: list[str],
    target_dur: float,
    on_progress: Callable[[dict], None] | None,
    cancel_event: threading.Event | None,
) -> tuple[bool, str]:
    """执行 ffmpeg 并行消费 stdout(-progress) 与 stderr，支持毫秒级取消。"""
    ff_exe = ffmod.ffmpeg()
    cmd = [ff_exe] + args
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=_NO_WINDOW,
        )
    except OSError as exc:
        return False, f"无法启动 ffmpeg：{exc}"

    stderr_lines: list[str] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        try:
            for ln in proc.stderr:
                s = ln.strip()
                if s and len(stderr_lines) < 40:
                    stderr_lines.append(s)
        except Exception:
            pass

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_err.start()

    cur_speed = 0.0
    cur_bytes = 0
    last_emit = 0.0

    def _watch_cancel() -> None:
        if cancel_event is None:
            return
        while proc.poll() is None:
            if cancel_event.wait(0.15):
                try:
                    proc.terminate()
                    proc.wait(timeout=2.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                break

    t_cancel = threading.Thread(target=_watch_cancel, daemon=True)
    t_cancel.start()

    assert proc.stdout is not None
    try:
        for raw in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                break
            line = raw.strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k == "speed":
                try:
                    cur_speed = float(v.rstrip("x"))
                except ValueError:
                    pass
            elif k == "total_size":
                try:
                    cur_bytes = int(v)
                except ValueError:
                    pass
            elif k == "out_time_us":
                try:
                    us = int(v)
                except ValueError:
                    continue
                if target_dur > 0 and on_progress is not None:
                    now = time.monotonic()
                    if now - last_emit >= 0.2:
                        last_emit = now
                        pct = max(0, min(99, int(round((us / 1_000_000.0) * 100.0 / target_dur))))
                        on_progress({"percent": pct, "speed": round(cur_speed, 2), "out_bytes": cur_bytes})
    except Exception:
        pass

    rc = proc.wait()
    t_err.join(timeout=3.0)

    if cancel_event is not None and cancel_event.is_set():
        return False, "已取消"
    if rc != 0:
        msg = "\n".join(stderr_lines[-8:]) or f"ffmpeg 退出码 {rc}"
        return False, msg
    return True, ""


def _verify_trimmed_output(
    out_path: Path,
    src_info: dict,
    expected_dur: float,
    *,
    strict_dur: bool = True,
) -> tuple[bool, str, dict | None]:
    """校验裁剪产物：文件有效、有视频流、时长在容差内、有音轨未丢失、尾帧可正常解码。"""
    if not out_path.is_file():
        return False, "输出文件不存在", None
    try:
        sz = out_path.stat().st_size
    except OSError as exc:
        return False, f"无法读取输出文件：{exc}", None
    if sz < 1024:
        return False, f"输出文件过小（{sz} B）", None

    try:
        out_info = shrink.probe_video(out_path)
    except Exception as exc:
        return False, f"输出文件探测失败：{exc}", None

    out_dur = float(out_info.get("duration") or 0.0)
    if out_dur <= 0.1 or int(out_info.get("width") or 0) <= 0:
        return False, "输出文件无有效视频流", None

    tol = max(0.45, expected_dur * 0.025) if strict_dur else max(1.2, expected_dur * 0.05)
    if abs(out_dur - expected_dur) > tol:
        return False, f"输出时长异常（期望 {expected_dur:.2f}s，实际 {out_dur:.2f}s）", None

    if _info_has_audio(src_info) and not _info_has_audio(out_info):
        return False, "源视频含音轨但输出文件丢失音频流", None

    # 抽检尾帧可正常解码
    ff_exe = ffmod.ffmpeg()
    seek_t = max(0.0, out_dur - 0.8)
    try:
        p = subprocess.run(
            [
                ff_exe, "-v", "error",
                "-ss", f"{seek_t:.2f}", "-i", str(out_path),
                "-frames:v", "1", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=_NO_WINDOW,
        )
        if p.returncode != 0:
            return False, f"尾帧解码失败：{(p.stderr or '').strip()[:120]}", None
    except Exception as exc:
        return False, f"尾帧抽检失败：{exc}", None

    return True, "", out_info


def _interp_pos(a0: dict, a1: dict, t_ms: int) -> int:
    t0, p0 = int(a0["at"]), int(a0["pos"])
    t1, p1 = int(a1["at"]), int(a1["pos"])
    if t1 <= t0:
        return p1
    r = (t_ms - t0) / (t1 - t0)
    return max(0, min(100, int(round(p0 + (p1 - p0) * r))))


def _shift_actions(actions: list[dict], cut_start_ms: int, new_end_ms: int | None) -> list[dict]:
    """将 Funscript 动作点按片头裁剪毫秒数平移，并可选按新片尾截断，在边界处线性插值。"""
    if not actions:
        return []
    pts = sorted(
        [{"at": int(round(float(a["at"]))), "pos": max(0, min(100, int(round(float(a["pos"])))))}
         for a in actions if isinstance(a, dict) and "at" in a and "pos" in a],
        key=lambda x: x["at"],
    )
    if not pts:
        return []

    out: list[dict] = []
    # 1. 片头边界（cut_start_ms）插值点
    if cut_start_ms > 0:
        before = None
        after = None
        for pt in pts:
            if pt["at"] < cut_start_ms:
                before = pt
            elif pt["at"] >= cut_start_ms:
                after = pt
                break
        if before is not None and after is not None and after["at"] > cut_start_ms:
            out.append({"at": 0, "pos": _interp_pos(before, after, cut_start_ms)})

    # 2. 平移中间点
    for pt in pts:
        nt = pt["at"] - cut_start_ms
        if nt < 0:
            continue
        if new_end_ms is not None and nt > new_end_ms:
            break
        if out and out[-1]["at"] == nt:
            out[-1]["pos"] = pt["pos"]
        else:
            out.append({"at": nt, "pos": pt["pos"]})

    # 3. 片尾边界（new_end_ms）插值点
    if new_end_ms is not None and new_end_ms > 0:
        orig_end = cut_start_ms + new_end_ms
        before = None
        after = None
        for pt in pts:
            if pt["at"] <= orig_end:
                before = pt
            elif pt["at"] > orig_end:
                after = pt
                break
        if before is not None and after is not None and before["at"] < orig_end:
            p_end = _interp_pos(before, after, orig_end)
            if not out or out[-1]["at"] < new_end_ms:
                out.append({"at": new_end_ms, "pos": p_end})

    return out


def shift_funscripts_for_video(
    video_path: str | Path,
    cut_start_sec: float,
    new_duration_sec: float | None = None,
    *,
    has_tail_cut: bool = False,
) -> dict:
    """将视频同级的所有关联 Funscript 按实际裁剪时间轴同步平移/截断。

    - 首次修改前自动在「源脚本备份/<stem>/」落只读 master 备份，并在 `_trim_pre/` 保存原始同级副本供一键还原；
    - 若 `_trim_pre/` 已存在（多次基于 `.bak` 重新调整裁剪秒数），始终从 `_trim_pre/` 原始副本计算，绝不累计偏移！
    """
    v = Path(video_path).resolve()
    sibs = funscript.find_for(v)
    if not sibs:
        return {"ok": True, "count": 0, "files": []}

    # 1. 确保源脚本备份（只读 master）存在
    scripts.ensure_source_backup(v)

    # 2. 确保本次裁剪前的同级基准副本存在（首次保存；重复基于 .bak 裁剪时直接读取基准副本）
    pre_dir = script_trim_bak_dir(v)
    if not pre_dir.is_dir() or not any(pre_dir.glob("*.funscript")):
        pre_dir.mkdir(parents=True, exist_ok=True)
        for _axis, fp in sibs:
            dst = pre_dir / fp.name
            if not dst.exists():
                shutil.copy2(fp, dst)

    cut_ms = max(0, int(round(cut_start_sec * 1000.0)))
    end_ms = int(round(new_duration_sec * 1000.0)) if (has_tail_cut and new_duration_sec and new_duration_sec > 0) else None

    shifted_names: list[str] = []
    for _axis, target_fp in sibs:
        src_fp = pre_dir / target_fp.name
        read_fp = src_fp if src_fp.is_file() else target_fp
        try:
            data = json.loads(read_fp.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("actions"), list):
            continue
        data["actions"] = _shift_actions(data["actions"], cut_ms, end_ms)
        tmp_fp = target_fp.parent / f".{target_fp.name}.{uuid.uuid4().hex[:6]}.tmp"
        try:
            tmp_fp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_fp, target_fp)
            shifted_names.append(target_fp.name)
        finally:
            if tmp_fp.exists():
                try:
                    tmp_fp.unlink()
                except OSError:
                    pass

    return {"ok": True, "count": len(shifted_names), "files": shifted_names}


def restore_funscripts_for_video(video_path: str | Path) -> int:
    """从 `_trim_pre/` 还原裁剪前的同级 Funscript；返回还原的文件数。"""
    v = Path(video_path).resolve()
    pre_dir = script_trim_bak_dir(v)
    if not pre_dir.is_dir():
        return 0
    restored = 0
    for src in sorted(pre_dir.glob("*.funscript")):
        dst = v.parent / src.name
        tmp = v.parent / f".{src.name}.{uuid.uuid4().hex[:6]}.tmp"
        try:
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            restored += 1
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    try:
        shutil.rmtree(pre_dir, ignore_errors=True)
    except Exception:
        pass
    return restored


def probe_trim_target(video_path: str | Path) -> dict:
    """探测单个裁剪目标的完整信息（含是否有 .bak 与关联脚本数量）。"""
    v = Path(video_path).resolve()
    bak = bak_path_for(v)
    info = shrink.probe_video(v)
    bak_info = None
    if bak.is_file():
        try:
            bak_info = shrink.probe_video(bak)
        except Exception:
            bak_info = None
    sibs = funscript.find_for(v)
    return {
        "path": str(v),
        "name": v.name,
        "size_bytes": int(info["size_bytes"]),
        "duration": round(float(info["duration"]), 2),
        "width": int(info["width"]),
        "height": int(info["height"]),
        "fps": round(float(info["fps"]), 2),
        "video_codec": info["video_codec"],
        "has_audio": _info_has_audio(info),
        "is_hdr": bool(info.get("is_hdr")),
        "overall_kbps": int(info.get("total_kbps") or 0),
        "has_bak": bak.is_file(),
        "bak_duration": round(float(bak_info["duration"]), 2) if bak_info else None,
        "bak_size_bytes": int(bak_info["size_bytes"]) if bak_info else None,
        "script_count": len(sibs),
    }


def _fmt_time_tag(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}h{m:02d}m{ss:02d}s"
    return f"{m:02d}m{ss:02d}s"


def allocate_clip_output_path(
    src_path: str | Path,
    start_sec: float,
    end_sec: float,
    out_dir: str | Path | None = None,
) -> Path:
    """为独立导出片段分配不冲突的文件名：<原名>_clip_00m12s-01m05s.mp4。"""
    src = Path(src_path).resolve()
    dst_dir = Path(out_dir).resolve() if (out_dir and str(out_dir).strip()) else src.parent
    dst_dir.mkdir(parents=True, exist_ok=True)
    ext = src.suffix or ".mp4"
    tag = f"{_fmt_time_tag(start_sec)}-{_fmt_time_tag(end_sec)}"
    cand = dst_dir / f"{src.stem}_clip_{tag}{ext}"
    idx = 2
    while cand.exists():
        cand = dst_dir / f"{src.stem}_clip_{tag}-{idx}{ext}"
        idx += 1
    return cand


_KNOWN_SCRIPT_AXES = {
    "pitch", "roll", "twist", "surge", "sway",
    "vib", "pump", "suck",
    "l0", "l1", "l2", "r0", "r1", "r2", "v0", "a0", "a1", "raw",
}


def parse_script_axis(script_path: str | Path) -> str:
    """从外部 .funscript 文件名推断轴名（例如 xxx.twist.funscript -> 'twist'，xxx.funscript -> 'main'）。"""
    p = Path(script_path)
    stem = p.stem  # 去掉 .funscript
    if "." in stem:
        tail = stem.rsplit(".", 1)[-1].strip().lower()
        if tail in _KNOWN_SCRIPT_AXES:
            return tail
    return "main"


def export_external_funscripts(
    script_paths: list[str | Path],
    target_video: str | Path,
    cut_start_sec: float,
    new_duration_sec: float,
    *,
    has_tail_cut: bool = True,
    backup_target_siblings: bool = False,
) -> dict:
    """将用户手动导入的外部 .funscript 按本次视频裁剪区间同步剪辑并输出到目标视频同目录。

    - 绝不修改外部原脚本文件；
    - 自动识别多轴后缀（.pitch / .roll / .twist / .surge / .sway / .r0 等），输出为 `<目标视频名>[.<轴>].funscript`；
    - 覆盖原片模式下若目标视频原本有同级脚本，先留存只读 master 与 `_trim_pre` 以便一键还原。
    """
    tv = Path(target_video).resolve()
    valid_srcs: list[Path] = []
    seen_src: set[str] = set()
    for sp in (script_paths or []):
        if not sp:
            continue
        p = Path(str(sp)).resolve()
        if not p.is_file() or p.suffix.lower() != ".funscript":
            continue
        nk = os.path.normcase(str(p))
        if nk not in seen_src:
            seen_src.add(nk)
            valid_srcs.append(p)
    if not valid_srcs:
        return {"ok": True, "count": 0, "files": []}

    if backup_target_siblings:
        sibs = funscript.find_for(tv)
        if sibs:
            scripts.ensure_source_backup(tv)
            pre_dir = script_trim_bak_dir(tv)
            if not pre_dir.is_dir() or not any(pre_dir.glob("*.funscript")):
                pre_dir.mkdir(parents=True, exist_ok=True)
                for _ax, fp in sibs:
                    dst = pre_dir / fp.name
                    if not dst.exists():
                        shutil.copy2(fp, dst)

    cut_ms = max(0, int(round(cut_start_sec * 1000.0)))
    end_ms = int(round(new_duration_sec * 1000.0)) if (has_tail_cut and new_duration_sec > 0) else None

    out_files: list[str] = []
    used_names: set[str] = set()
    for src_fp in valid_srcs:
        try:
            data = json.loads(src_fp.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("actions"), list):
            continue
        data["actions"] = _shift_actions(data["actions"], cut_ms, end_ms)
        axis = parse_script_axis(src_fp)
        suffix = "" if axis == "main" else f".{axis}"
        base_name = f"{tv.stem}{suffix}.funscript"
        # 若用户同时导入了多个同轴脚本，避免互相覆盖
        cand_name = base_name
        idx = 2
        while cand_name.lower() in used_names:
            cand_name = f"{tv.stem}-{idx}{suffix}.funscript"
            idx += 1
        used_names.add(cand_name.lower())
        dst_fp = tv.parent / cand_name
        tmp_fp = tv.parent / f".{dst_fp.name}.{uuid.uuid4().hex[:6]}.tmp"
        try:
            tmp_fp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_fp, dst_fp)
            out_files.append(dst_fp.name)
        finally:
            if tmp_fp.exists():
                try:
                    tmp_fp.unlink()
                except OSError:
                    pass
    return {"ok": True, "count": len(out_files), "files": out_files}


_AXIS_DISPLAY_ORDER = ["main", "surge", "sway", "twist", "roll", "pitch", "l0", "l1", "l2", "r0", "r1", "r2"]


def load_script_curves(
    video_path: str | Path | None = None,
    extra_scripts: list[str | Path] | None = None,
    *,
    max_points: int = 2400,
) -> list[dict]:
    """读取待裁剪视频的同级或外挂 Funscript 轴曲线数据，用于时间轴同步可视化展示。"""
    sources: list[tuple[str, Path]] = []
    valid_extra = [
        Path(str(sp).strip()).resolve()
        for sp in (extra_scripts or [])
        if str(sp).strip() and Path(str(sp).strip()).is_file()
        and Path(str(sp).strip()).suffix.lower() == ".funscript"
    ]
    if valid_extra:
        for p in valid_extra:
            sources.append((parse_script_axis(p), p))
    elif video_path and Path(str(video_path)).is_file():
        for axis, p in funscript.find_for(Path(str(video_path)).resolve()):
            sources.append((axis, p))

    if not sources:
        return []

    def _order_key(item: tuple[str, Path]) -> tuple[int, str]:
        ax = item[0].lower()
        return (_AXIS_DISPLAY_ORDER.index(ax) if ax in _AXIS_DISPLAY_ORDER else 99, ax)

    sources.sort(key=_order_key)

    curves: list[dict] = []
    for axis, fp in sources:
        try:
            data = json.loads(fp.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        raw_acts = data.get("actions") if isinstance(data, dict) else None
        if not isinstance(raw_acts, list) or not raw_acts:
            continue
        pts: list[tuple[float, int]] = []
        for a in raw_acts:
            if not isinstance(a, dict) or "at" not in a or "pos" not in a:
                continue
            try:
                t_s = max(0.0, float(a["at"]) / 1000.0)
                pos = max(0, min(100, int(round(float(a["pos"])))))
                pts.append((t_s, pos))
            except (TypeError, ValueError):
                continue
        if not pts:
            continue
        pts.sort(key=lambda x: x[0])
        total_cnt = len(pts)
        # 超过上限时按桶保留波峰与波谷，保证曲线起伏不失真
        if total_cnt > max_points:
            buckets = max(1, max_points // 2)
            step = total_cnt / float(buckets)
            sampled: list[tuple[float, int]] = []
            for bi in range(buckets):
                lo = int(bi * step)
                hi = min(total_cnt, int((bi + 1) * step))
                if lo >= hi:
                    continue
                seg = pts[lo:hi]
                p_min = min(seg, key=lambda x: x[1])
                p_max = max(seg, key=lambda x: x[1])
                if p_min[0] <= p_max[0]:
                    sampled.append(p_min)
                    if p_max != p_min:
                        sampled.append(p_max)
                else:
                    sampled.append(p_max)
                    sampled.append(p_min)
            pts = sampled
        curves.append({
            "axis": axis,
            "name": fp.name,
            "count": total_cnt,
            "actions": [[round(t, 3), p] for t, p in pts],
        })
    return curves


def export_funscripts_for_clip(
    src_video: str | Path,
    clip_video: str | Path,
    cut_start_sec: float,
    new_duration_sec: float,
    *,
    has_tail_cut: bool = True,
) -> dict:
    """为独立导出的视频片段同步生成对应命名的 Funscript 副本，不修改原视频的脚本。"""
    sv = Path(src_video).resolve()
    cv = Path(clip_video).resolve()
    sibs = funscript.find_for(sv)
    if not sibs:
        return {"ok": True, "count": 0, "files": []}

    cut_ms = max(0, int(round(cut_start_sec * 1000.0)))
    end_ms = int(round(new_duration_sec * 1000.0)) if (has_tail_cut and new_duration_sec > 0) else None
    out_files: list[str] = []
    for axis, src_fp in sibs:
        try:
            data = json.loads(src_fp.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(data, dict) or not isinstance(data.get("actions"), list):
            continue
        data["actions"] = _shift_actions(data["actions"], cut_ms, end_ms)
        suffix = "" if axis == "main" else f".{axis}"
        dst_fp = cv.parent / f"{cv.stem}{suffix}.funscript"
        tmp_fp = cv.parent / f".{dst_fp.name}.{uuid.uuid4().hex[:6]}.tmp"
        try:
            tmp_fp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_fp, dst_fp)
            out_files.append(dst_fp.name)
        finally:
            if tmp_fp.exists():
                try:
                    tmp_fp.unlink()
                except OSError:
                    pass
    return {"ok": True, "count": len(out_files), "files": out_files}


def generate_filmstrip(
    video_path: str | Path,
    *,
    count: int = 16,
    thumb_w: int = 160,
    thumb_h: int = 90,
) -> bytes:
    """并发关键帧快抽生成时间轴水平缩略图条（单张 JPEG 拼图，~0.5s，带 LRU 缓存）。"""
    from PIL import Image

    v = Path(video_path).resolve()
    if not v.is_file():
        raise FileNotFoundError(f"文件不存在：{v}")
    st = v.stat()
    count = max(6, min(32, int(count)))
    thumb_w = max(80, min(240, int(thumb_w)))
    thumb_h = max(45, min(140, int(thumb_h)))
    key = (os.path.normcase(str(v)), int(st.st_mtime_ns), int(st.st_size), count, thumb_w, thumb_h)
    with _FILMSTRIP_LOCK:
        cached = _FILMSTRIP_CACHE.get(key)
        if cached is not None:
            _FILMSTRIP_CACHE.move_to_end(key)
            return cached

    info = shrink.probe_video(v)
    dur = float(info.get("duration") or 0.0)
    if dur <= 0.05:
        raise RuntimeError("视频时长无效")
    v_idx = int(info.get("video_stream_idx") or 0)
    ff = ffmod.ffmpeg()

    # 均匀分布采样时间点（略微避开 0.0 与绝对末尾避免黑帧）
    times = [min(max(0.0, (i + 0.5) * dur / count), max(0.0, dur - 0.1)) for i in range(count)]
    vf = f"scale={thumb_w}:{thumb_h}:force_original_aspect_ratio=increase,crop={thumb_w}:{thumb_h}"

    def _grab(idx_t: tuple[int, float]) -> tuple[int, bytes | None]:
        idx, t_sec = idx_t
        cmd = [
            ff, "-hide_banner", "-v", "error",
            "-ss", f"{t_sec:.3f}", "-noaccurate_seek",
            "-i", str(v),
            "-map", f"0:v:{v_idx}",
            "-frames:v", "1",
            "-vf", vf,
            "-q:v", "6",
            "-f", "image2pipe", "-vcodec", "mjpeg", "-",
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10, creationflags=_NO_WINDOW)
            if proc.returncode == 0 and proc.stdout:
                return idx, proc.stdout
        except Exception:
            pass
        return idx, None

    strip = Image.new("RGB", (thumb_w * count, thumb_h), (12, 15, 21))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for idx, raw in pool.map(_grab, enumerate(times)):
            if not raw:
                continue
            try:
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                if im.size != (thumb_w, thumb_h):
                    im = im.resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
                strip.paste(im, (idx * thumb_w, 0))
            except Exception:
                pass

    buf = io.BytesIO()
    strip.save(buf, format="JPEG", quality=76, optimize=True)
    data = buf.getvalue()
    with _FILMSTRIP_LOCK:
        _FILMSTRIP_CACHE[key] = data
        while len(_FILMSTRIP_CACHE) > 24:
            _FILMSTRIP_CACHE.popitem(last=False)
    return data


def list_keyframes(video_path: str | Path, max_points: int = 800) -> list[float]:
    """基于 packet 索引快速读取视频全部关键帧时间点（秒，不解码画面，带缓存）。"""
    v = Path(video_path).resolve()
    if not v.is_file():
        return []
    st = v.stat()
    key = (os.path.normcase(str(v)), int(st.st_mtime_ns), int(st.st_size))
    with _KF_LOCK:
        cached = _KF_CACHE.get(key)
        if cached is not None:
            _KF_CACHE.move_to_end(key)
            return cached

    fp = ffmod.ffprobe()
    cmd = [
        fp, "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,flags",
        "-of", "csv=p=0",
        str(v),
    ]
    pts: list[float] = []
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=15, creationflags=_NO_WINDOW,
        )
        if proc.returncode == 0 and proc.stdout:
            for line in proc.stdout.splitlines():
                parts = line.strip().split(",")
                if len(parts) >= 2 and "K" in parts[1]:
                    try:
                        t = float(parts[0])
                        if t >= 0.0:
                            pts.append(round(t, 3))
                    except ValueError:
                        pass
    except Exception:
        pts = []

    pts = sorted(set(pts))
    if len(pts) > max_points:
        step = len(pts) / float(max_points)
        pts = [pts[int(i * step)] for i in range(max_points)]

    with _KF_LOCK:
        _KF_CACHE[key] = pts
        while len(_KF_CACHE) > 32:
            _KF_CACHE.popitem(last=False)
    return pts


def trim_one(
    video_path: str | Path,
    *,
    trim_start: float = 0.0,
    trim_end: float = 0.0,
    mode: str = "smart",
    preset_key: str = "balanced",
    output_mode: str = "clip",
    out_dir: str | Path | None = None,
    keep_bak: bool = True,
    sync_scripts: bool = True,
    extra_scripts: list[str] | None = None,
    on_progress: Callable[[dict], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """裁剪单个视频文件：
    - output_mode='clip'：导出独立片段（<原名>_clip_起始-结束.mp4），不修改原片；
    - output_mode='overwrite'：覆盖原片并自动保留 <原名>.bak<后缀> 备份，支持一键还原。
    """
    t0 = time.monotonic()
    v = Path(video_path).resolve()
    if not v.is_file():
        return {"ok": False, "error": f"文件不存在：{v}"}

    trim_start = max(0.0, float(trim_start or 0.0))
    trim_end = max(0.0, float(trim_end or 0.0))
    if trim_start <= 0.0 and trim_end <= 0.0:
        return {"ok": False, "error": "片头和片尾裁剪秒数不能同时为 0"}

    mode = str(mode or "smart").lower()
    if mode not in TRIM_MODES:
        mode = "smart"
    is_clip = str(output_mode or "clip").lower() != "overwrite"

    bak = bak_path_for(v)
    used_bak = (not is_clip) and bak.is_file()
    src = bak if used_bak else v

    # 先探测源视频时长并验证参数，合法之后再创建 .bak（避免原版先拷贝 1GB 再报时长超限）
    try:
        src_info = shrink.probe_video(src)
    except Exception as exc:
        return {"ok": False, "error": f"探测源视频失败：{exc}"}

    src_dur = float(src_info.get("duration") or 0.0)
    if src_dur <= 0.5:
        return {"ok": False, "error": f"源视频时长异常（{src_dur:.2f}s）"}
    target_dur = src_dur - trim_start - trim_end
    if target_dur < 0.3:
        return {
            "ok": False,
            "error": f"裁剪后剩余时长不足（原长 {src_dur:.2f}s，切头 {trim_start:.2f}s + 切尾 {trim_end:.2f}s）",
        }

    # 覆盖模式下，若尚未备份，先安全落一份 .bak 备份（独立片段模式不动原片）
    created_bak_now = False
    if (not is_clip) and (not used_bak):
        try:
            shutil.copy2(v, bak)
            created_bak_now = True
            src = bak
        except OSError as exc:
            return {"ok": False, "error": f"创建 .bak 备份失败：{exc}"}

    ext = v.suffix or ".mp4"
    is_mp4 = ext.lower() in (".mp4", ".m4v", ".mov")
    if is_clip:
        final_target = allocate_clip_output_path(v, trim_start, src_dur - trim_end, out_dir=out_dir)
    else:
        final_target = v
    tmp_out = final_target.parent / f".{final_target.stem}.{uuid.uuid4().hex[:8]}.trimming{ext}"

    def _cleanup_tmp() -> None:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass

    def _rollback_new_bak() -> None:
        if created_bak_now and v.is_file() and bak.is_file():
            try:
                bak.unlink()
            except OSError:
                pass

    method_used = ""
    encoder_label = ""
    actual_start = trim_start
    out_info: dict | None = None
    warning = ""

    try:
        # ---- 路径 A：无损流拷贝（smart 仅在真实关键帧对齐 ±0.05s 且不切尾时触发；copy 强制触发）----
        try_copy = False
        if mode == "copy":
            try_copy = True
        elif mode == "smart" and trim_end <= 0.001:
            kf = find_nearest_keyframe(src, trim_start)
            if kf is not None and abs(kf - trim_start) <= 0.055:
                try_copy = True
                actual_start = kf

        if try_copy:
            copy_args = [
                "-y", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1",
                "-ss", f"{trim_start:.6f}", "-i", str(src),
            ]
            if trim_end > 0.001:
                copy_args += ["-t", f"{target_dur:.6f}"]
            v_idx = int(src_info.get("video_stream_idx") or 0)
            copy_args += [
                "-map", f"0:v:{v_idx}",
            ]
            if _info_has_audio(src_info):
                copy_args += ["-map", "0:a:0?"]
            copy_args += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
            if is_mp4:
                copy_args += ["-movflags", "+faststart"]
            copy_args.append(str(tmp_out))

            ok_c, err_c = _run_ffmpeg_progress(copy_args, target_dur, on_progress, cancel_event)
            if cancel_event is not None and cancel_event.is_set():
                _cleanup_tmp()
                _rollback_new_bak()
                return {"ok": False, "cancelled": True, "error": "已取消"}

            if ok_c:
                v_ok, v_err, v_info = _verify_trimmed_output(
                    tmp_out, src_info, target_dur, strict_dur=(mode == "smart")
                )
                if v_ok and v_info is not None:
                    method_used = "copy"
                    encoder_label = "无损流拷贝"
                    out_info = v_info
                    # 推算流拷贝实际切掉的片头（原长 - 输出长 - 切尾）
                    if trim_end <= 0.001:
                        actual_start = max(0.0, src_dur - float(v_info["duration"]))
                elif mode == "copy":
                    _cleanup_tmp()
                    _rollback_new_bak()
                    return {"ok": False, "error": f"强制流拷贝校验失败：{v_err}"}
                else:
                    _cleanup_tmp()
                    warning = f"流拷贝未精准对齐（{v_err}），已自动切换精准重编码"
            elif mode == "copy":
                _cleanup_tmp()
                _rollback_new_bak()
                return {"ok": False, "error": f"无损流拷贝失败：{err_c}"}
            else:
                _cleanup_tmp()

        # ---- 路径 B：精准帧级重编码（GPU 优先，失败才回退软解/CPU，取消绝不回退）----
        if out_info is None:
            caps = shrink.detect_encoders()
            enc = _pick_reencode_encoder(src_info, caps)
            over_4k = (int(src_info.get("width") or 0) > 4096 or int(src_info.get("height") or 0) > 4096)
            re_args = _build_reencode_args(
                src, tmp_out, src_info,
                trim_start=trim_start,
                target_dur=target_dur,
                encoder_id=enc["id"],
                preset_key=preset_key,
                use_hw_decode=bool(enc.get("gpu")),
            )
            ok_r, err_r = _run_ffmpeg_progress(re_args, target_dur, on_progress, cancel_event)
            if cancel_event is not None and cancel_event.is_set():
                _cleanup_tmp()
                _rollback_new_bak()
                return {"ok": False, "cancelled": True, "error": "已取消"}

            # 若 GPU 硬解失败（如奇异像素格式），先试软解 + 同 GPU 编码
            if not ok_r and enc.get("gpu"):
                _cleanup_tmp()
                re_args_sw = _build_reencode_args(
                    src, tmp_out, src_info,
                    trim_start=trim_start,
                    target_dur=target_dur,
                    encoder_id=enc["id"],
                    preset_key=preset_key,
                    use_hw_decode=False,
                )
                ok_r, err_r = _run_ffmpeg_progress(re_args_sw, target_dur, on_progress, cancel_event)
                if cancel_event is not None and cancel_event.is_set():
                    _cleanup_tmp()
                    _rollback_new_bak()
                    return {"ok": False, "cancelled": True, "error": "已取消"}

            # 仍失败且是 GPU 编码器 → 回退 CPU 编码（严格排除已取消）
            if not ok_r and enc.get("gpu"):
                _cleanup_tmp()
                cpu_enc = _cpu_fallback_encoder(enc["id"], over_4k, caps)
                re_args_cpu = _build_reencode_args(
                    src, tmp_out, src_info,
                    trim_start=trim_start,
                    target_dur=target_dur,
                    encoder_id=cpu_enc["id"],
                    preset_key=preset_key,
                    use_hw_decode=False,
                )
                ok_r, err_r = _run_ffmpeg_progress(re_args_cpu, target_dur, on_progress, cancel_event)
                if cancel_event is not None and cancel_event.is_set():
                    _cleanup_tmp()
                    _rollback_new_bak()
                    return {"ok": False, "cancelled": True, "error": "已取消"}
                if ok_r:
                    enc = cpu_enc
                    warning = (warning + "；" if warning else "") + f"GPU 编码不可用，已回退 {cpu_enc['label']}"

            if not ok_r:
                _cleanup_tmp()
                _rollback_new_bak()
                return {"ok": False, "error": f"重编码失败：{err_r}"}

            v_ok, v_err, v_info = _verify_trimmed_output(tmp_out, src_info, target_dur, strict_dur=True)
            if not v_ok or v_info is None:
                _cleanup_tmp()
                _rollback_new_bak()
                return {"ok": False, "error": f"输出校验失败：{v_err}"}

            method_used = "reencode"
            encoder_label = enc["label"]
            actual_start = trim_start
            out_info = v_info

        # ---- 原子落盘目标视频 ----
        try:
            os.replace(tmp_out, final_target)
        except OSError as exc:
            _cleanup_tmp()
            _rollback_new_bak()
            return {"ok": False, "error": f"写入目标视频失败（可能正被播放占用）：{exc}"}

        # 覆盖模式下勾选不保留 .bak 时删除备份
        bak_kept = False if is_clip else bak.is_file()
        if (not is_clip) and (not keep_bak) and bak.is_file():
            try:
                bak.unlink()
                bak_kept = False
            except OSError:
                pass

        # ---- 同步剪辑关联 / 外部导入 Funscript ----
        scripts_shifted = 0
        script_files: list[str] = []
        valid_extra = [
            str(x).strip() for x in (extra_scripts or [])
            if str(x).strip() and Path(str(x).strip()).is_file()
            and Path(str(x).strip()).suffix.lower() == ".funscript"
        ]
        if valid_extra:
            try:
                sres = export_external_funscripts(
                    valid_extra,
                    final_target,
                    actual_start,
                    float(out_info["duration"]),
                    has_tail_cut=(trim_end > 0.001),
                    backup_target_siblings=(not is_clip),
                )
                scripts_shifted = int(sres.get("count") or 0)
                script_files = list(sres.get("files") or [])
            except Exception as exc:
                warning = (warning + "；" if warning else "") + f"外部脚本同步提示：{exc}"
        elif sync_scripts:
            try:
                if is_clip:
                    sres = export_funscripts_for_clip(
                        v,
                        final_target,
                        actual_start,
                        float(out_info["duration"]),
                        has_tail_cut=(trim_end > 0.001),
                    )
                else:
                    sres = shift_funscripts_for_video(
                        v,
                        actual_start,
                        new_duration_sec=float(out_info["duration"]),
                        has_tail_cut=(trim_end > 0.001),
                    )
                scripts_shifted = int(sres.get("count") or 0)
                script_files = list(sres.get("files") or [])
            except Exception as exc:
                warning = (warning + "；" if warning else "") + f"脚本同步提示：{exc}"

        elapsed = round(time.monotonic() - t0, 2)
        if on_progress is not None:
            on_progress({"percent": 100, "speed": 0.0, "out_bytes": int(out_info["size_bytes"])})

        return {
            "ok": True,
            "path": str(v),
            "out_path": str(final_target),
            "output_mode": "clip" if is_clip else "overwrite",
            "used_bak": used_bak,
            "bak_kept": bak_kept,
            "method": method_used,
            "encoder_label": encoder_label,
            "src_duration": round(src_dur, 2),
            "out_duration": round(float(out_info["duration"]), 2),
            "actual_start": round(actual_start, 3),
            "src_bytes": int(src_info["size_bytes"]),
            "out_bytes": int(out_info["size_bytes"]),
            "scripts_shifted": scripts_shifted,
            "script_files": script_files,
            "seconds": elapsed,
            "warning": warning,
        }
    except Exception as exc:
        _cleanup_tmp()
        # 首次尝试失败且刚刚新建了 .bak，若原文件仍在则清理多余 .bak 避免留垃圾
        if created_bak_now and v.is_file() and bak.is_file():
            try:
                bak.unlink()
            except OSError:
                pass
        return {"ok": False, "error": str(exc)}


def restore_from_bak(video_path: str | Path, *, restore_scripts: bool = True) -> dict:
    """用 `<stem>.bak<ext>` 一键还原原片，并可选同步还原裁剪前的关联 Funscript。"""
    v = Path(video_path).resolve()
    bak = bak_path_for(v)
    if not bak.is_file():
        return {"ok": False, "error": "未找到 .bak 备份文件"}
    try:
        os.replace(bak, v)
    except OSError as exc:
        return {"ok": False, "error": f"还原失败（文件可能正被占用）：{exc}"}

    restored_scripts = 0
    if restore_scripts:
        try:
            restored_scripts = restore_funscripts_for_video(v)
        except Exception:
            pass

    info = None
    try:
        info = shrink.probe_video(v)
    except Exception:
        pass

    return {
        "ok": True,
        "path": str(v),
        "duration": round(float(info["duration"]), 2) if info else None,
        "size_bytes": int(info["size_bytes"]) if info else (v.stat().st_size if v.is_file() else 0),
        "scripts_restored": restored_scripts,
    }
