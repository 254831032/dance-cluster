"""多轴脚本生成总编排服务：CUDA/FFmpeg 硬件抽帧 + 切镜 + 追踪 + 双向 LK 光流 + 信号落盘与秒级重烘焙。"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .. import ffmpeg
from . import audio_sync, baker, kinematics, optical_flow, shot_detect, tracker

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
SIGNAL_CACHE_VERSION = 2


def _decode_video_frames_ffmpeg(
    video_path: Path,
    analysis_fps: float = 30.0,
    max_side: int = 512,
    use_hwaccel: bool = True,
    cancel_check=None,
    keep_rgb: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """通过 FFmpeg（优先 CUDA/D3D11VA 硬解）流式解码并缩放到固定分析帧率与分辨率。

    一次流式管道同时产出：
      - frames_rgb: list[(H, W, 3) uint8]       供 YOLO-Pose 检测
      - frames_gray: list[(H, W) uint8]         供双向 LK 光流
      - thumbs_27x48: ndarray (N, 27, 48, 3)    供 TransNetV2 / 自适应切镜检测
      - frame_times_ms: ndarray (N,) float64    精确时间网格 (1000 * i / analysis_fps)
    """
    info = ffmpeg.probe(video_path)
    src_w = max(16, int(info.get("width") or 1280))
    src_h = max(16, int(info.get("height") or 720))
    scale = min(1.0, float(max_side) / float(max(src_w, src_h)))
    out_w = max(32, int(round(src_w * scale)) // 2 * 2)
    out_h = max(32, int(round(src_h * scale)) // 2 * 2)

    def _run_pipe(hw: str | None):
        cmd = [ffmpeg.ffmpeg(), "-hide_banner", "-loglevel", "error"]
        if hw:
            cmd += ["-hwaccel", hw]
        else:
            cmd += ["-threads", "8"]
        cmd += [
            "-i", str(video_path),
            "-vf", f"fps={analysis_fps:.4f},scale={out_w}:{out_h}:flags=fast_bilinear",
            "-pix_fmt", "rgb24",
            "-f", "rawvideo",
            "pipe:1",
        ]
        return subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            bufsize=out_w * out_h * 3 * 8, creationflags=_NO_WINDOW,
        )

    frame_bytes = out_w * out_h * 3
    frames_rgb: list[np.ndarray] = []
    frames_gray: list[np.ndarray] = []
    thumbs_list: list[np.ndarray] = []

    # 实测 4K 视频下多线程软解+直接缩小比 NVDEC 回读全尺寸 4K 帧过 PCIe 总线再 CPU 缩放快 30%+
    hw_candidates = [None, "d3d11va"] if use_hwaccel else [None]
    for hw in hw_candidates:
        frames_rgb.clear()
        frames_gray.clear()
        thumbs_list.clear()
        proc = _run_pipe(hw)
        ok_read = False
        try:
            assert proc.stdout is not None
            while True:
                if cancel_check and (len(frames_gray) % 30 == 0):
                    cancel_check()
                raw = proc.stdout.read(frame_bytes)
                if not raw or len(raw) < frame_bytes:
                    break
                ok_read = True
                rgb_view = np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w, 3))
                if keep_rgb:
                    frames_rgb.append(rgb_view.copy())
                frames_gray.append(cv2.cvtColor(rgb_view, cv2.COLOR_RGB2GRAY))
                thumbs_list.append(cv2.resize(rgb_view, (48, 27), interpolation=cv2.INTER_AREA))
            proc.wait(timeout=10)
        except BaseException:
            proc.kill()
            raise
        if ok_read and len(frames_gray) >= 2:
            break

    n = len(frames_gray)
    thumbs = np.stack(thumbs_list, axis=0) if thumbs_list else np.zeros((0, 27, 48, 3), dtype=np.uint8)
    # FFmpeg -vf fps=F 已将可变帧率 VFR 视频按严格 PTS 重采样到均匀时间轴
    times_ms = (np.arange(n, dtype=np.float64) * (1000.0 / float(analysis_fps)))
    return frames_rgb, frames_gray, thumbs, times_ms


def signals_cache_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / "scriptgen_signals.npz"


def has_valid_cache(cache_dir: str | Path, video_path: str | Path) -> bool:
    cp = signals_cache_path(cache_dir)
    vp = Path(video_path)
    if not cp.is_file() or not vp.is_file():
        return False
    try:
        with np.load(str(cp), allow_pickle=False) as f:
            ver = int(np.atleast_1d(f.get("version", 0))[0])
            sz = int(np.atleast_1d(f.get("video_size", -1))[0])
            return ver == SIGNAL_CACHE_VERSION and sz == vp.stat().st_size
    except Exception:
        return False


def analyze_video(
    video_path: str | Path,
    cache_dir: str | Path | None = None,
    analysis_fps: float = 30.0,
    quality: str = "fast",
    force_recompute: bool = False,
    ctx=None,
) -> dict:
    """运行阶段 1~3 重计算管线并持久化 scriptgen_signals.npz 信号缓存。

    quality:
      - "fast"（默认，极速流）：CUDA TransNetV2 + YOLO-Pose + 双向 LK 光流 + 2D 躯干主轴（~30s/3min 视频）
      - "accurate"（精修 3D）：额外启用单人方形裁剪 3D 骨盆局部坐标系解算
    ctx 可选：传入 task_manager.TaskContext 时自动上报阶段、进度百分比、日志与取消检查。
    """
    vp = Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"视频不存在：{vp}")

    use_3d = (str(quality or "fast").lower().strip() in ("accurate", "3d", "high"))
    cdir = Path(cache_dir) if cache_dir else None
    if cdir and not force_recompute and has_valid_cache(cdir, vp):
        cached = baker.load_cached_signals(signals_cache_path(cdir))
        has_3d_cached = float(np.max(cached.get("pose3d_conf", np.zeros(1)))) > 0.05
        if (not use_3d) or has_3d_cached:
            if ctx:
                ctx.log(f"命中已有信号缓存：{vp.name}，跳过视频重解码")
            return cached

    def _cancel():
        if ctx:
            ctx.check_cancel()

    t0 = time.perf_counter()
    if ctx:
        ctx.set_phase("scanning", f"硬件解码抽帧：{vp.name}")
        ctx.log(f"开始分析视频：{vp.name} (采样率 {analysis_fps:.0f}fps)")

    frames_rgb, frames_gray, thumbs, times_ms = _decode_video_frames_ffmpeg(
        vp, analysis_fps=analysis_fps, max_side=416, use_hwaccel=True, cancel_check=_cancel
    )
    n = len(frames_rgb)
    if n < 4:
        raise RuntimeError(f"视频帧数过少（{n} 帧），无法生成脚本：{vp.name}")

    t_dec = time.perf_counter()
    _cancel()

    # 1) 切镜检测
    shots, shot_backend = shot_detect.detect_shots(thumbs, times_ms, fps=analysis_fps)
    shot_bounds = np.array([[s.start_frame, s.end_frame] for s in shots], dtype=np.int32)
    shot_cuts_ms = np.array([int(round(s.start_ms)) for s in shots[1:]], dtype=np.int32)
    if ctx:
        ctx.log(f"切镜检测完成（{shot_backend}）：共 {len(shots)} 个连续镜头（解码 {t_dec - t0:.1f}s）")

    # 2) 主目标检测与 ByteTrack 追踪
    if ctx:
        ctx.set_phase("extracting", f"目标姿态追踪：{vp.name}", total=n)

    def _trk_prog(done, tot):
        if ctx:
            ctx.progress(done, tot, f"目标姿态追踪 [{done}/{tot}]", "extracting")

    trk = tracker.build_subject_trajectory(frames_rgb, shots, progress_cb=_trk_prog)
    t_trk = time.perf_counter()
    _cancel()

    # 2.5) 主目标单人裁剪 3D 骨盆局部坐标系与关节屈伸解算
    def _kin_prog(done, tot):
        if ctx:
            ctx.progress(done, tot, f"3D 骨盆坐标系解算 [{done}/{tot}]", "extracting")

    kin = kinematics.extract_3d_pelvis_kinematics(
        frames_rgb,
        shots,
        trk["bboxes"],
        trk["keypoints"],
        trk["track_conf"],
        fps=analysis_fps,
        stride=3,
        enable_3d=use_3d,
        progress_cb=_kin_prog,
    )
    t_kin = time.perf_counter()
    _cancel()

    # 释放 RGB 帧内存，后续光流仅需轻量灰度帧
    frames_rgb.clear()

    # 3) 去背景相机补偿 + 双向 LK 光流
    if ctx:
        ctx.set_phase("grouping", f"双向 LK 光流提取：{vp.name}", total=n)

    def _flw_prog(done, tot):
        if ctx:
            ctx.progress(done, tot, f"去背景双向 LK 光流 [{done}/{tot}]", "grouping")

    flw = optical_flow.extract_bidirectional_flow(
        frames_gray,
        shots,
        trk["bboxes"],
        trk["keypoints"],
        trk["track_conf"],
        trk["all_person_boxes"],
        progress_cb=_flw_prog,
    )
    frames_gray.clear()
    t_flw = time.perf_counter()
    _cancel()

    # 4) 音频打击乐节拍与能量包络
    aud = audio_sync.extract_audio_sync(vp, times_ms)
    t_end = time.perf_counter()
    if ctx:
        ctx.log(
            f"多源信号采集完成：追踪={trk['backend']} ({t_trk - t_dec:.1f}s)，"
            f"3D骨盆={kin['backend']} ({t_kin - t_trk:.1f}s)，"
            f"光流={t_flw - t_kin:.1f}s，节拍={aud['tempo_bpm']:.1f}BPM ({t_end - t_flw:.1f}s)，"
            f"总计 {t_end - t0:.1f}s"
        )

    signals = {
        "version": np.array(SIGNAL_CACHE_VERSION, dtype=np.int32),
        "video_size": np.array(vp.stat().st_size, dtype=np.int64),
        "fps": np.array(analysis_fps, dtype=np.float32),
        "frame_times_ms": times_ms.astype(np.float32),
        "shot_bounds": shot_bounds,
        "shot_cuts_ms": shot_cuts_ms,
        "bboxes": trk["bboxes"],
        "keypoints": trk["keypoints"],
        "track_conf": trk["track_conf"],
        "pose3d_conf": kin["pose3d_conf"],
        "spine_dir_2d": kin["spine_dir_2d"],
        "pelvis_facing_z": kin["pelvis_facing_z"],
        "leg_drive_v": kin["leg_drive_v"],
        "yaw_v_3d": kin["yaw_v_3d"],
        "roll_v_3d": kin["roll_v_3d"],
        "pitch_v_3d": kin["pitch_v_3d"],
        "surge_v_3d": kin["surge_v_3d"],
        "flow_vx": flw["flow_vx"],
        "flow_vy": flw["flow_vy"],
        "flow_div": flw["flow_div"],
        "flow_curl": flw["flow_curl"],
        "flow_conf": flw["flow_conf"],
        "cam_motion": flw["cam_motion"],
        "tempo_bpm": np.array(aud["tempo_bpm"], dtype=np.float32),
        "beats_ms": aud["beats_ms"],
        "onset_env": aud["onset_env"],
        "rms_env": aud["rms_env"],
    }

    if cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(signals_cache_path(cdir)), **signals)

    return signals


def bake_from_cache(
    cache_dir: str | Path,
    params: baker.BakeParams | None = None,
) -> dict[str, list[list[int]]]:
    cp = signals_cache_path(cache_dir)
    if not cp.is_file():
        raise FileNotFoundError(f"尚未生成信号缓存：{cp}")
    signals = baker.load_cached_signals(cp)
    return baker.bake_signals(signals, params=params)


def generate_for_video(
    video_path: str | Path,
    cache_dir: str | Path | None = None,
    params: baker.BakeParams | None = None,
    analysis_fps: float = 30.0,
    quality: str = "fast",
    force_recompute: bool = False,
    ctx=None,
) -> dict:
    """端到端生成多轴脚本，返回 {tracks, shot_cuts_ms, tempo_bpm, num_shots, elapsed_sec}。"""
    t0 = time.perf_counter()
    signals = analyze_video(
        video_path, cache_dir=cache_dir, analysis_fps=analysis_fps,
        quality=quality, force_recompute=force_recompute, ctx=ctx,
    )
    if ctx:
        ctx.set_phase("finalizing", "正在烘焙多轴关键帧与安全限速…")
    t_b0 = time.perf_counter()
    tracks = baker.bake_signals(signals, params=params)
    t_b1 = time.perf_counter()
    return {
        "tracks": tracks,
        "shot_cuts_ms": [int(x) for x in np.asarray(signals["shot_cuts_ms"]).tolist()],
        "num_shots": int(len(signals["shot_bounds"])),
        "tempo_bpm": float(np.atleast_1d(signals["tempo_bpm"])[0]),
        "bake_ms": round((t_b1 - t_b0) * 1000.0, 1),
        "elapsed_sec": round(t_b1 - t0, 2),
    }


def tracks_to_funscript_files(video_stem: str, tracks: dict[str, list[list[int]]]) -> list[dict]:
    """将标准 6 轴字典转为与编辑器/写回接口兼容的多文件列表 [{filename, axis, text, count}]。"""
    suffix_map = {
        "L0": "",
        "L1": ".surge",
        "L2": ".sway",
        "R0": ".twist",
        "R1": ".roll",
        "R2": ".pitch",
    }
    files: list[dict] = []
    for ax in baker.STD_AXES:
        acts = tracks.get(ax)
        if not acts:
            continue
        suf = suffix_map.get(ax, f".{ax.lower()}")
        fname = f"{video_stem}{suf}.funscript"
        obj = {
            "version": "1.0",
            "inverted": False,
            "range": 100,
            "actions": [{"at": int(t), "pos": int(p)} for t, p in acts],
        }
        files.append({
            "filename": fname,
            "axis": ax,
            "count": len(acts),
            "text": json.dumps(obj, ensure_ascii=False),
        })
    return files
