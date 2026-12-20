"""骨盆随动（SR6 + PELVIS）混合引擎（GVHMR + SMPL 正式版）：
GVHMR + SMPL 重力对齐 3D 骨盆刚体动捕 + ViTPose-H 高精度关键点 + OpenCV 双向 LK 光流 + 虚拟根部约束。

核心特性：
  1. 彻底替换 MediaPipe，直接读取 GVHMR 输出的 SMPL 3D 全局骨盆平移 (y/surge/sway) 与 3D 旋转 (yaw/roll/pitch)，
     背身、侧身、大俯仰与遮挡下依然精准稳定；
  2. 低频「3D 骨盆绝对位置与姿态直随」：下蹲/悬停/倾斜时 SR6 真实停在对应低位与倾角，不漂回 50；
  3. 高频「双向 LK 光流细节融合」：保留快速微动与节奏转折，同时扣除背景相机运动；
  4. 逐帧持久化 pelvis_follow.npz，支持前端 <50ms 毫秒级实时调参重解算与 WebGL 3D SR6 随动预览。
"""

from __future__ import annotations

from collections import OrderedDict
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from . import baker, hmr_helper, optical_flow, root_solver, service, shot_detect

PELVIS_CACHE_VERSION = 3  # v3 = GVHMR + SMPL-X 局部朝向解耦欧拉角 + PCHIP无振铃重采样
STD_AXES = ("L0", "L1", "L2", "R0", "R1", "R2")


@dataclass
class PelvisSolveParams:
    position_gain: float = 1.0      # 骨盆位置直随主增益 (0.3 ~ 2.0)
    flow_detail: float = 0.35       # 双向 LK 光流高频细节融合权重 (0.0 ~ 1.0)
    rot_gain: float = 1.05          # SMPL 3D 骨盆旋转轴 (R0/R1/R2) 增益 (0.0 ~ 1.8)
    trans_gain: float = 1.00        # SMPL 副平移轴 (L1/L2) 增益 (0.0 ~ 1.8)
    smooth_win: int = 5             # 时序高斯平滑窗口帧数 (1 ~ 15)
    drift_hz: float = 0.04          # 极低频防漂移截止 Hz (0.0=完全绝对随动, 0.04~0.25=缓回中)
    max_speed: float = 380.0        # 机械安全限速上限 (pos/s)
    dp_epsilon: float = 1.8         # 关键帧精简容差
    anchor_offset: float = 0.18     # 骨盆锚点沿脊柱向下偏移比例 (0=髋中点, +0.18~0.28=骨盆底/会阴附近)
    invert_l0: bool = False         # 反转 L0 上下方向
    axes: tuple[str, ...] = STD_AXES

    @classmethod
    def from_dict(cls, d: dict | None) -> "PelvisSolveParams":
        b = d or {}
        p = cls()
        bounds = {
            "position_gain": (0.0, 2.5),
            "flow_detail": (0.0, 1.0),
            "rot_gain": (0.0, 2.5),
            "trans_gain": (0.0, 2.5),
            "drift_hz": (0.0, 0.5),
            "max_speed": (60.0, 600.0),
            "dp_epsilon": (0.5, 8.0),
            "anchor_offset": (-0.35, 0.45),
        }
        for k, (lo, hi) in bounds.items():
            if b.get(k) is not None:
                try:
                    v = float(b[k])
                    if np.isfinite(v):
                        setattr(p, k, max(lo, min(hi, v)))
                except (TypeError, ValueError):
                    pass
        if b.get("smooth_win") is not None:
            try:
                p.smooth_win = max(1, min(21, int(b["smooth_win"])))
            except (TypeError, ValueError):
                pass
        if b.get("invert_l0") is not None:
            p.invert_l0 = bool(b["invert_l0"])
        if isinstance(b.get("axes"), list) and b["axes"]:
            axs = tuple(str(x).upper() for x in b["axes"] if str(x).upper() in STD_AXES)
            if axs:
                p.axes = axs
        return p


def pelvis_cache_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / "pelvis_follow.npz"


def has_valid_pelvis_cache(cache_dir: str | Path, video_path: str | Path) -> bool:
    cp = pelvis_cache_path(cache_dir)
    vp = Path(video_path)
    if not cp.is_file() or not vp.is_file():
        return False
    try:
        with np.load(str(cp), allow_pickle=False) as f:
            ver = int(np.atleast_1d(f.get("version", 0))[0])
            sz = int(np.atleast_1d(f.get("video_size", -1))[0])
            return ver == PELVIS_CACHE_VERSION and sz == vp.stat().st_size
    except Exception:
        return False


def _align_len(arr: np.ndarray, n: int) -> np.ndarray:
    if len(arr) == n:
        return arr
    if len(arr) > n:
        return arr[:n]
    pad_n = n - len(arr)
    pad = np.repeat(arr[-1:], pad_n, axis=0)
    return np.concatenate([arr, pad], axis=0)


def _gauss_smooth_per_shot(arr: np.ndarray, shot_bounds: np.ndarray, win: int) -> np.ndarray:
    if win < 3 or len(arr) < 3:
        return arr.astype(np.float32, copy=True)
    w = int(win) | 1
    t = np.linspace(-1.6, 1.6, w)
    kern = np.exp(-0.5 * t * t).astype(np.float32)
    kern /= kern.sum()
    pad = w // 2
    out = arr.astype(np.float32, copy=True)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        seg = out[s_i:e_i + 1]
        if len(seg) >= w:
            out[s_i:e_i + 1] = np.convolve(np.pad(seg, (pad, pad), mode="edge"), kern, mode="valid")
    return out


def _highpass_per_shot(arr: np.ndarray, shot_bounds: np.ndarray, fps: float, cutoff_hz: float) -> np.ndarray:
    """零振铃高斯基线高通：避免 IIR sosfiltfilt 镜像填充在镜头首尾孤立异常帧上引发 10s+ 阶跃振铃。"""
    if cutoff_hz <= 1e-4:
        return arr.astype(np.float32, copy=True)
    sigma = max(2.0, 0.22 * float(fps) / float(cutoff_hz))
    out = arr.astype(np.float32, copy=True)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        seg = out[s_i:e_i + 1].astype(np.float64)
        if len(seg) >= 6:
            base = ndimage.gaussian_filter1d(seg, sigma=sigma, mode="nearest")
            out[s_i:e_i + 1] = (seg - base).astype(np.float32)
        elif len(seg) >= 2:
            out[s_i:e_i + 1] = (seg - np.median(seg)).astype(np.float32)
    return out


def _clamp_shot_edge_outliers(arr: np.ndarray, shot_bounds: np.ndarray, k: int = 3) -> np.ndarray:
    """滤除镜头首尾 1~3 帧冷启动/切镜跳变异常点（如第 0 帧黑屏淡入导致的检测跳变）。"""
    out = arr.astype(np.float32, copy=True)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        seg = out[s_i:e_i + 1]
        if len(seg) < 2 * k + 5:
            continue
        m0 = np.median(seg[:k + 5], axis=0)
        mad0 = np.median(np.abs(seg[:k + 5] - m0), axis=0) + 1e-4
        for j in range(k):
            if np.any(np.abs(seg[j] - m0) > 4.0 * mad0 + 0.04):
                seg[j] = m0
        m1 = np.median(seg[-(k + 5):], axis=0)
        mad1 = np.median(np.abs(seg[-(k + 5):] - m1), axis=0) + 1e-4
        for j in range(1, k + 1):
            if np.any(np.abs(seg[-j] - m1) > 4.0 * mad1 + 0.04):
                seg[-j] = m1
    return out


def _bandpass_flow_pos(vel: np.ndarray, shot_bounds: np.ndarray, fps: float, lo: float = 0.9, hi: float = 5.5) -> np.ndarray:
    n = len(vel)
    out = np.zeros(n, dtype=np.float32)
    nyq = 0.5 * fps
    w_lo = max(0.01, min(0.9, lo / nyq))
    w_hi = max(w_lo + 0.05, min(0.95, hi / nyq))
    sos = signal.butter(2, [w_lo, w_hi], btype="bandpass", output="sos")
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        seg_v = np.nan_to_num(vel[s_i:e_i + 1].astype(np.float64), nan=0.0)
        if len(seg_v) < 18:
            continue
        pos_raw = np.cumsum(seg_v) / max(fps, 1.0)
        try:
            out[s_i:e_i + 1] = signal.sosfiltfilt(sos, pos_raw).astype(np.float32)
        except Exception:
            out[s_i:e_i + 1] = (pos_raw - np.mean(pos_raw)).astype(np.float32)
    return out


def extract_pelvis_signals(
    video_path: str | Path,
    cache_dir: str | Path | None = None,
    analysis_fps: float = 30.0,
    mp_stride: int = 1,
    force_recompute: bool = False,
    ctx=None,
) -> dict:
    """运行完整「GVHMR + SMPL 3D 骨盆动捕 + TransNetV2 切镜 + 双向 LK 光流」并落盘缓存。"""
    vp = Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"视频不存在：{vp}")

    cdir = Path(cache_dir) if cache_dir else None
    if cdir and not force_recompute and has_valid_pelvis_cache(cdir, vp):
        if ctx:
            ctx.log(f"命中已有 GVHMR+SMPL 骨盆缓存：{vp.name}")
        return load_pelvis_cache(pelvis_cache_path(cdir))

    def _cancel():
        if ctx:
            ctx.check_cancel()

    t0 = time.perf_counter()

    # 1) GVHMR + SMPL 3D 骨盆刚体动捕（CUDA 子进程）
    hmr = hmr_helper.run_gvhmr_on_video(vp, analysis_fps=analysis_fps, static_cam=False, ctx=ctx)
    _cancel()

    # 2) 轻量灰度帧 + 切镜检测 + 去背景双向 LK 光流（keep_rgb=False 省去 ~75% 内存峰值）
    if ctx:
        ctx.set_phase("grouping", f"切镜隔离与双向 LK 光流提取：{vp.name}")
    _, frames_gray, thumbs, times_ms = service._decode_video_frames_ffmpeg(
        vp, analysis_fps=analysis_fps, max_side=416, use_hwaccel=True, cancel_check=_cancel, keep_rgb=False
    )
    n = len(frames_gray)
    if n < 4:
        raise RuntimeError(f"视频帧数过少（{n} 帧）：{vp.name}")

    shots, shot_backend = shot_detect.detect_shots(thumbs, times_ms, fps=analysis_fps)
    shot_bounds = np.array([[s.start_frame, s.end_frame] for s in shots], dtype=np.int32)
    shot_cuts_ms = np.array([int(round(s.start_ms)) for s in shots[1:]], dtype=np.int32)

    # 对齐 GVHMR 输出帧数与 FFmpeg 30fps 帧数（通常误差 <= 1 帧）
    aspect_wh = float(hmr.get("aspect_wh", 16.0 / 9.0))
    facing_sign = _align_len(hmr["facing_sign"], n) if "facing_sign" in hmr else np.full(n, -1.0, dtype=np.float32)
    pelvis_xy = _align_len(hmr["pelvis_xy"], n)
    torso_h = _align_len(hmr["torso_h"], n)
    skel_2d = _align_len(hmr["skel_2d"], n)
    skel_valid = _align_len(hmr["skel_valid"], n) if "skel_valid" in hmr else np.ones((n, skel_2d.shape[1]), dtype=np.uint8)
    pelvis_axes_2d = _align_len(hmr["pelvis_axes_2d"], n)
    pose3d_conf = _align_len(hmr["pose3d_conf"], n)
    y_3d = _align_len(hmr["y_3d"], n)
    surge_3d = _align_len(hmr["surge_3d"], n)
    sway_3d = _align_len(hmr["sway_3d"], n)
    yaw_3d = _align_len(hmr["yaw_3d"], n)
    twist_spine_3d = _align_len(hmr["twist_spine_3d"], n) if "twist_spine_3d" in hmr else np.zeros(n, dtype=np.float32)
    roll_3d = _align_len(hmr["roll_3d"], n)
    pitch_3d = _align_len(hmr["pitch_3d"], n)
    bboxes = _align_len(hmr["bbx_xyxy"], n)

    # 用 ViTPose 2D 构造兼容 optical_flow 的 (N, 17, 3) 关键点与主目标框
    # 将光流采样中心默认沿等尺度脊柱反方向下移 0.18 * torso_h，对准骨盆底/接触区域
    flow_anchor_xy = pelvis_xy.copy()
    flow_anchor_xy[:, 0] = np.clip(pelvis_xy[:, 0] - (0.18 * torso_h * pelvis_axes_2d[:, 1, 0]) / max(aspect_wh, 0.25), 0.0, 1.0)
    flow_anchor_xy[:, 1] = np.clip(pelvis_xy[:, 1] - (0.18 * torso_h * pelvis_axes_2d[:, 1, 1]), 0.0, 1.0)
    kp_dummy = np.zeros((n, 17, 3), dtype=np.float32)
    kp_dummy[:, 11, :2] = flow_anchor_xy
    kp_dummy[:, 12, :2] = flow_anchor_xy
    kp_dummy[:, 11, 2] = pose3d_conf
    kp_dummy[:, 12, 2] = pose3d_conf
    all_boxes = [bboxes[i:i + 1] for i in range(n)]

    def _flw_prog(done, tot):
        if ctx:
            ctx.progress(done, tot, f"双向 LK 光流细节 [{done}/{tot}]", "grouping")

    flw = optical_flow.extract_bidirectional_flow(
        frames_gray, shots, bboxes, kp_dummy, pose3d_conf, all_boxes, progress_cb=_flw_prog
    )
    frames_gray.clear()
    _cancel()

    elapsed = time.perf_counter() - t0
    if ctx:
        ctx.log(
            f"GVHMR + SMPL 骨盆随动提取完成：切镜={shot_backend}({len(shots)}镜头)，"
            f"{n} 帧，总耗时 {elapsed:.1f}s"
        )

    data = {
        "version": np.array(PELVIS_CACHE_VERSION, dtype=np.int32),
        "video_size": np.array(vp.stat().st_size, dtype=np.int64),
        "fps": np.array(analysis_fps, dtype=np.float32),
        "aspect_wh": np.array(aspect_wh, dtype=np.float32),
        "facing_sign": facing_sign.astype(np.float32),
        "frame_times_ms": times_ms.astype(np.float32),
        "shot_bounds": shot_bounds,
        "shot_cuts_ms": shot_cuts_ms,
        "pelvis_xy": pelvis_xy.astype(np.float32),
        "torso_h": torso_h.astype(np.float32),
        "skel_2d": skel_2d.astype(np.float32),
        "skel_valid": skel_valid.astype(np.uint8),
        "pelvis_axes_2d": pelvis_axes_2d.astype(np.float32),
        "pose3d_conf": pose3d_conf.astype(np.float32),
        "y_3d": y_3d.astype(np.float32),
        "surge_3d": surge_3d.astype(np.float32),
        "sway_3d": sway_3d.astype(np.float32),
        "yaw_3d": yaw_3d.astype(np.float32),
        "twist_spine_3d": twist_spine_3d.astype(np.float32),
        "roll_3d": roll_3d.astype(np.float32),
        "pitch_3d": pitch_3d.astype(np.float32),
        "flow_vx": flw["flow_vx"].astype(np.float32),
        "flow_vy": flw["flow_vy"].astype(np.float32),
        "flow_div": flw["flow_div"].astype(np.float32),
        "flow_curl": flw["flow_curl"].astype(np.float32),
        "flow_conf": flw["flow_conf"].astype(np.float32),
        "backend": np.array(hmr["backend"]),
    }

    if cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)
        cp = pelvis_cache_path(cdir)
        np.savez_compressed(str(cp), **data)
        _invalidate_pelvis_lru(cp)

    return data


_NPZ_LRU: "OrderedDict[tuple[str, int, int], dict]" = OrderedDict()
_NPZ_LRU_LOCK = threading.Lock()
_NPZ_LRU_MAX = 6


def _invalidate_pelvis_lru(npz_path: Path) -> None:
    p_str = str(npz_path.resolve())
    with _NPZ_LRU_LOCK:
        for k in [k for k in _NPZ_LRU if k[0] == p_str]:
            _NPZ_LRU.pop(k, None)


def load_pelvis_cache(npz_path: str | Path) -> dict:
    p = Path(npz_path).resolve()
    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size)
    with _NPZ_LRU_LOCK:
        cached = _NPZ_LRU.get(key)
        if cached is not None:
            _NPZ_LRU.move_to_end(key)
            return cached
    with np.load(str(p), allow_pickle=False) as f:
        loaded = {k: f[k] for k in f.files}
    with _NPZ_LRU_LOCK:
        _NPZ_LRU[key] = loaded
        _NPZ_LRU.move_to_end(key)
        while len(_NPZ_LRU) > _NPZ_LRU_MAX:
            _NPZ_LRU.popitem(last=False)
    return loaded


def _soft_knee(x: np.ndarray, knee: float = 36.0, limit: float = 48.0) -> np.ndarray:
    """超过 knee 的极限波峰采用双曲正切软膝压缩，保留峰值圆润形状，避免大面积硬削顶贴边。"""
    ax = np.abs(x)
    span = max(1.0, limit - knee)
    excess = np.maximum(0.0, ax - knee)
    out_mag = np.where(ax <= knee, ax, knee + span * np.tanh(excess / (span * 1.15)))
    return np.sign(x) * out_mag


def _normalize_per_shot_absolute(
    sig: np.ndarray,
    shot_bounds: np.ndarray,
    gain: float,
    min_scale: float = 0.05,
    max_span: float = 45.0,
) -> np.ndarray:
    """按镜头鲁棒归一化绝对位置/姿态曲线：保留低频下蹲/悬停/倾斜姿态，极限波峰采用软膝压缩。"""
    n = len(sig)
    out = np.full(n, 50.0, dtype=np.float32)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        seg = np.nan_to_num(sig[s_i:e_i + 1].astype(np.float32), nan=0.0)
        if len(seg) < 2:
            continue
        med = float(np.median(seg))
        centered = seg - med
        p92 = float(np.percentile(np.abs(centered), 92))
        scale = max(p92, min_scale)
        m = min(3, len(seg) // 3)
        taper = np.ones(len(seg), dtype=np.float32)
        for k in range(m):
            w = (k + 1) / float(m + 1)
            taper[k] *= w
            taper[-(k + 1)] *= w
        raw_delta = (centered / scale) * max_span * float(gain)
        mapped = 50.0 + _soft_knee(raw_delta, knee=36.0, limit=48.0) * taper
        out[s_i:e_i + 1] = np.clip(mapped, 2.0, 98.0)
    return out


def _sliding_orth_and_corr(
    sig: np.ndarray,
    ref_pos: np.ndarray,
    ref_vel: np.ndarray,
    shot_bounds: np.ndarray,
    win_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """按镜头滑窗返回 Gram-Schmidt 正交分量 (去除垂直投影耦合) 及其与垂直速度的局部相关性。"""
    n = len(sig)
    orth_out = np.zeros(n, dtype=np.float32)
    corr_out = np.zeros(n, dtype=np.float32)
    half = max(15, int(win_frames) // 2)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        seg_len = e_i - s_i + 1
        if seg_len < 30:
            continue
        idx = np.arange(0, seg_len, 10)
        if idx[-1] != seg_len - 1:
            idx = np.append(idx, seg_len - 1)
        bvals = np.zeros(len(idx), dtype=np.float32)
        cvals = np.zeros(len(idx), dtype=np.float32)
        u_seg = ref_pos[s_i:e_i + 1]
        v_seg = ref_vel[s_i:e_i + 1]
        x_seg = sig[s_i:e_i + 1]
        for k, c in enumerate(idx):
            a = max(0, int(c) - half)
            b = min(seg_len, int(c) + half)
            if b - a < 24:
                continue
            u = u_seg[a:b]
            v = v_seg[a:b]
            x = x_seg[a:b]
            uu = float(np.dot(u, u))
            if uu < 1e-7:
                continue
            beta = float(np.dot(x, u) / (uu + 1e-8))
            bvals[k] = beta
            orth = x - beta * u
            so = float(np.std(orth))
            sv = float(np.std(v))
            if so > 1e-5 and sv > 1e-5:
                cvals[k] = float(np.corrcoef(orth, v)[0, 1])
        beta_full = np.interp(np.arange(seg_len), idx, bvals).astype(np.float32)
        corr_out[s_i:e_i + 1] = np.interp(np.arange(seg_len), idx, cvals).astype(np.float32)
        orth_out[s_i:e_i + 1] = x_seg - beta_full * u_seg
    return orth_out, corr_out


def solve_pelvis_6dof(
    data: dict,
    params: PelvisSolveParams | None = None,
    include_static: bool = True,
) -> dict:
    """毫秒级 GVHMR+SMPL 3D 骨盆刚体 + 双向 LK 光流融合 6 轴解算。"""
    if params is None:
        params = PelvisSolveParams()

    t0 = time.perf_counter()
    times_ms = np.asarray(data["frame_times_ms"], dtype=np.float64)
    fps = float(np.atleast_1d(data.get("fps", 30.0))[0])
    shot_bounds = np.asarray(data["shot_bounds"], dtype=np.int32)
    n = len(times_ms)
    if n < 2:
        return {"pos_30hz": {}, "tracks": {}, "bake_ms": 0.0}

    has_aspect = "aspect_wh" in data
    aspect_wh = float(np.atleast_1d(data.get("aspect_wh", 16.0 / 9.0))[0])
    aspect_wh = max(0.25, min(4.0, aspect_wh))
    # 将水平归一化位移统一换算至 16:9 等尺度基准，彻底消除竖屏(9:16) 3.2x 尺度畸变且兼容旧缓存
    x_aspect_scale = aspect_wh / (16.0 / 9.0)

    raw_pelvis_xy = _clamp_shot_edge_outliers(np.asarray(data["pelvis_xy"], dtype=np.float32), shot_bounds, 3)
    torso_h = np.maximum(0.06, _clamp_shot_edge_outliers(np.asarray(data["torso_h"], dtype=np.float32), shot_bounds, 3))
    pelvis_axes_2d = np.asarray(data["pelvis_axes_2d"], dtype=np.float32)
    # 按 anchor_offset 沿稳态躯干方向 (-ey_smooth) 与镜头稳态躯干高 (ref_h_arr) 向下偏移至骨盆底/会阴附近：
    # 避免使用瞬时 torso_h，彻底隔离人物抬手扶脖/耸肩等上身动作对骨盆 L0 高度的串扰！
    ao = float(np.clip(params.anchor_offset, -0.35, 0.45))
    ey_smooth = np.zeros_like(pelvis_axes_2d[:, 1])
    ref_h_arr = np.zeros(n, dtype=np.float32)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        ref_h_arr[s_i:e_i + 1] = max(0.06, float(np.median(torso_h[s_i:e_i + 1])))
        seg_ey = pelvis_axes_2d[s_i:e_i + 1, 1]
        sig_ey = max(5.0, fps * 0.4)
        ey_smooth[s_i:e_i + 1, 0] = ndimage.gaussian_filter1d(seg_ey[:, 0].astype(np.float64), sig_ey, mode="nearest")
        ey_smooth[s_i:e_i + 1, 1] = ndimage.gaussian_filter1d(seg_ey[:, 1].astype(np.float64), sig_ey, mode="nearest")
    pelvis_xy = raw_pelvis_xy.copy()
    x_div = aspect_wh if has_aspect else 1.0
    pelvis_xy[:, 0] = np.clip(raw_pelvis_xy[:, 0] - (ao * ref_h_arr * ey_smooth[:, 0]) / x_div, 0.0, 1.0)
    pelvis_xy[:, 1] = np.clip(raw_pelvis_xy[:, 1] - (ao * ref_h_arr * ey_smooth[:, 1]), 0.0, 1.0)
    pose_conf = np.clip(np.asarray(data.get("pose3d_conf", np.ones(n)), dtype=np.float32), 0.0, 1.0)
    flow_conf = np.clip(np.asarray(data.get("flow_conf", np.zeros(n)), dtype=np.float32), 0.0, 1.0)

    # 1) SMPL 重力对齐全局 3D 骨盆平移 (y_3d 上下, surge_3d 前后, sway_3d 左右) + 2D 关键点特征
    y_3d = _clamp_shot_edge_outliers(np.asarray(data.get("y_3d", np.zeros(n)), dtype=np.float32), shot_bounds, 2)
    surge_3d = _clamp_shot_edge_outliers(np.asarray(data.get("surge_3d", np.zeros(n)), dtype=np.float32), shot_bounds, 2)
    sway_3d = _clamp_shot_edge_outliers(np.asarray(data.get("sway_3d", np.zeros(n)), dtype=np.float32), shot_bounds, 2)
    skel_2d = np.asarray(data.get("skel_2d", np.zeros((n, 8, 2))), dtype=np.float32)

    if skel_2d.ndim == 3 and skel_2d.shape[1] >= 6:
        kd_x = (skel_2d[:, 4, 0] - skel_2d[:, 5, 0]) * x_aspect_scale
        kd_y = skel_2d[:, 4, 1] - skel_2d[:, 5, 1]
        knee_w = np.hypot(kd_x, kd_y).astype(np.float32)
        if "skel_valid" in data:
            sv = np.asarray(data["skel_valid"])
            base_kv = (sv[:, 4] > 0) & (sv[:, 5] > 0) & (skel_2d[:, 4, 1] < 0.992) & (skel_2d[:, 5, 1] < 0.992)
        else:
            # 兼容旧缓存：剔除缺失点(0,0)插值出的边缘/半路伪帧
            base_kv = (
                (skel_2d[:, 4, 0] > 0.01) & (skel_2d[:, 5, 0] > 0.01)
                & (skel_2d[:, 4, 1] > 0.05) & (skel_2d[:, 5, 1] > 0.05)
                & (skel_2d[:, 4, 1] < 0.992) & (skel_2d[:, 5, 1] < 0.992)
            )
        # 剔除单帧缺失插值产生的 >45% 瞬时膝宽尖刺
        kv_clean = base_kv.copy()
        for s, e in shot_bounds:
            s_i, e_i = int(s), int(e)
            seg_kw = knee_w[s_i:e_i + 1]
            seg_kv = base_kv[s_i:e_i + 1]
            if int(seg_kv.sum()) > 15:
                med_k = max(0.03, float(np.median(seg_kw[seg_kv])))
                kv_clean[s_i:e_i + 1] = seg_kv & (np.abs(seg_kw - med_k) < 0.55 * med_k)
        knee_valid = kv_clean.astype(np.float32)
    else:
        knee_w = np.zeros(n, dtype=np.float32)
        knee_valid = np.zeros(n, dtype=np.float32)

    raw_dy_2d = np.zeros(n, dtype=np.float32)
    raw_dx_2d = np.zeros(n, dtype=np.float32)
    y_3d_rel = np.zeros(n, dtype=np.float32)
    surge_rel = np.zeros(n, dtype=np.float32)
    sway_rel = np.zeros(n, dtype=np.float32)
    th_rel = np.zeros(n, dtype=np.float32)
    kw_rel = np.zeros(n, dtype=np.float32)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        ref_h = max(0.06, float(np.median(torso_h[s_i:e_i + 1])))
        raw_dx_2d[s_i:e_i + 1] = ((pelvis_xy[s_i:e_i + 1, 0] - float(np.median(pelvis_xy[s_i:e_i + 1, 0]))) * x_aspect_scale) / ref_h
        raw_dy_2d[s_i:e_i + 1] = -(pelvis_xy[s_i:e_i + 1, 1] - float(np.median(pelvis_xy[s_i:e_i + 1, 1]))) / ref_h
        y_3d_rel[s_i:e_i + 1] = y_3d[s_i:e_i + 1] - float(np.median(y_3d[s_i:e_i + 1]))
        surge_rel[s_i:e_i + 1] = surge_3d[s_i:e_i + 1] - float(np.median(surge_3d[s_i:e_i + 1]))
        sway_rel[s_i:e_i + 1] = sway_3d[s_i:e_i + 1] - float(np.median(sway_3d[s_i:e_i + 1]))
        th_rel[s_i:e_i + 1] = (torso_h[s_i:e_i + 1] - ref_h) / ref_h
        kw_seg = knee_w[s_i:e_i + 1]
        kv_mask = knee_valid[s_i:e_i + 1] > 0.5
        if int(kv_mask.sum()) > 10:
            med_kw = float(np.median(kw_seg[kv_mask]))
            kw_rel[s_i:e_i + 1] = ((kw_seg - med_kw) / ref_h) * knee_valid[s_i:e_i + 1]

    # 2) 双向 LK 光流高频细节位置分量
    hf_l0 = _bandpass_flow_pos(-np.asarray(data.get("flow_vy", np.zeros(n)), dtype=np.float32), shot_bounds, fps, 0.9, 5.5)
    hf_l2 = _bandpass_flow_pos(np.asarray(data.get("flow_vx", np.zeros(n)), dtype=np.float32), shot_bounds, fps, 0.9, 4.8)
    hf_r0 = _bandpass_flow_pos(np.asarray(data.get("flow_curl", np.zeros(n)), dtype=np.float32), shot_bounds, fps, 0.8, 4.2)

    w_flow = float(np.clip(params.flow_detail, 0.0, 1.0)) * (0.35 + 0.65 * flow_conf)

    # 高频光流能量门控：仅在确实存在显著高频微动时才叠加，静止段绝不放大光流底噪
    def _gated_hf(hf: np.ndarray, floor: float) -> np.ndarray:
        p95 = float(np.percentile(np.abs(hf), 95)) if len(hf) > 8 else floor
        if p95 <= floor:
            return np.zeros_like(hf)
        gate = np.clip((np.abs(hf) - floor * 0.35) / max(floor, 1e-4), 0.0, 1.0)
        return (hf / p95) * gate

    # 3) 多源融合：用零积分漂移的 ViTPose-H 2D 骨盆锚点做位置主基准 + 滤除慢漂移的 SMPL 3D + 门控光流高频
    # 说明：坐姿/骑乘/脚部出画时，GVHMR 的 global_transl 积分会产生 0.2~0.3m 慢漂移，
    # 因此对 y_3d 做 0.35Hz 高通去慢漂移，并以零漂移的 2D 骨盆相对高度 (raw_dy_2d) 为 L0 主锚点！
    def _soft_deadzone(x: np.ndarray, dz: float) -> np.ndarray:
        ax = np.abs(x)
        return np.sign(x) * np.maximum(0.0, ax - dz)

    # 用去直流的高通垂直运动包络判定活跃度：静止段(如 ARAP 0-30s, env~0.008)稳定归零，
    # 轻幅活跃段(如 01(20) 抬手扶脖 90-105s, env~0.027)即满额释放，不再二次腰斩！
    up_hp = _gauss_smooth_per_shot(_highpass_per_shot(raw_dy_2d, shot_bounds, fps, 0.35), shot_bounds, 5)
    dy_env = _gauss_smooth_per_shot(np.abs(up_hp), shot_bounds, max(9, int(fps * 0.6)))
    l0_active = np.clip((dy_env - 0.013) / 0.012, 0.0, 1.0)

    # 局部柔和包络自适应补偿：
    # 2D 骨盆主信号本身始终 1.0x 直通（绝不被门控裁切或归零，轻柔慢动也能忠实还原）；
    # l0_active 仅用于门控辅助通道（y_3d 慢漂移、光流底噪、AGC 增益与圆周相位），静止段保持 1.0x 原貌不放大噪声！
    low_dy = raw_dy_2d - up_hp
    l0_2d_part = np.zeros(n, dtype=np.float32)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        seg_raw = raw_dy_2d[s_i:e_i + 1]
        seg_hp = up_hp[s_i:e_i + 1]
        seg_lo = low_dy[s_i:e_i + 1]
        seg_act = l0_active[s_i:e_i + 1]
        shot_scale = max(float(np.percentile(np.abs(seg_raw), 95)) if len(seg_raw) > 8 else 0.25, 0.16)
        loc_rms = np.sqrt(
            ndimage.gaussian_filter1d(seg_hp.astype(np.float64) ** 2, max(15.0, fps * 2.0), mode="nearest")
        ).astype(np.float32)
        ref_rms = max(float(np.percentile(loc_rms, 85)) if len(loc_rms) > 8 else 0.06, 0.045)
        agc = 1.0 + seg_act * np.clip(ref_rms / np.maximum(loc_rms, 0.022) - 1.0, 0.0, 0.70)
        seg_comb = (seg_hp * agc) + seg_lo * (1.0 - 0.45 * seg_act)
        l0_2d_part[s_i:e_i + 1] = seg_comb / shot_scale

    y_3d_nodrift = _highpass_per_shot(y_3d_rel, shot_bounds, fps, 0.35)
    l0_3d_scale = max(float(np.percentile(np.abs(y_3d_nodrift), 95)) if n > 8 else 0.14, 0.12)
    l0_3d_part = (y_3d_nodrift / l0_3d_scale) * l0_active
    l0_sig = 0.88 * l0_2d_part + 0.12 * l0_3d_part + 0.12 * w_flow * l0_active * _gated_hf(hf_l0, 0.018)
    if params.invert_l0:
        l0_sig = -l0_sig

    # L1/L2 副平移轴与 R0/R1/R2 旋转轴（滑窗 Gram-Schmidt 正交自适应圆周相位解算 + SMPL-X 3D 姿态 + 虚拟根部支点耦合）：
    # 原理：画圈磨蹭（骑乘/坐磨）存在正反两种方向（下去前推 vs 上去前推），甚至同一长镜头中途换向。
    # 直接使用光流散度 flow_div 会因垂直透视耦合在反向磨蹭时完全反相；
    # 改为滑窗计算躯干透视伸缩 (th_hp) 与双膝展开宽度 (-kw_hp) 相对垂直位置 (up_hp) 的 Gram-Schmidt 正交分量，
    # 再与垂直速度 (up_vel) 求局部相关性 c_phase，自动识别正/反向圆周旋转方向与纯垂直起伏(c_phase≈0)！
    up_vel = np.zeros(n, dtype=np.float32)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        if e_i - s_i >= 2:
            up_vel[s_i:e_i + 1] = np.gradient(up_hp[s_i:e_i + 1]) * fps
    up_vel = _gauss_smooth_per_shot(up_vel, shot_bounds, 5)

    th_hp = _gauss_smooth_per_shot(_highpass_per_shot(th_rel, shot_bounds, fps, 0.35), shot_bounds, 5)
    kw_hp = _gauss_smooth_per_shot(_highpass_per_shot(kw_rel, shot_bounds, fps, 0.35), shot_bounds, 5)

    win_f = max(90, int(round(fps * 8.0)))
    _, c_th = _sliding_orth_and_corr(th_hp, up_hp, up_vel, shot_bounds, win_f)
    kw_orth, c_kw = _sliding_orth_and_corr(-kw_hp, up_hp, up_vel, shot_bounds, win_f)
    kv_sm = _gauss_smooth_per_shot(knee_valid, shot_bounds, max(15, int(fps * 2.0)))
    w_kw = np.clip((kv_sm - 0.55) / 0.30, 0.0, 1.0) * 0.78
    c_phase = _gauss_smooth_per_shot(w_kw * c_kw + (1.0 - w_kw) * c_th, shot_bounds, max(15, int(fps * 2.0)))
    phase_coef = np.tanh(_soft_deadzone(c_phase, 0.08) * 5.2) * l0_active

    up_vel_n = np.zeros(n, dtype=np.float32)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        seg = up_vel[s_i:e_i + 1]
        sc = max(float(np.percentile(np.abs(seg), 95)) if len(seg) > 8 else 0.5, 0.40)
        up_vel_n[s_i:e_i + 1] = _soft_deadzone(seg, 0.08) / sc

    th_n = _soft_deadzone(th_hp, 0.015) / 0.050
    # 膝宽使用 Gram-Schmidt 正交化后的 kw_orth，彻底剔除原始膝宽与垂直高度 L0 的 90% 透视同相耦合
    kw_orth_n = (_soft_deadzone(kw_orth, 0.012) / 0.055) * kv_sm

    # 对 SMPL-X 全局平移滤除低频积分漂移与单目深度台阶
    surge_hp = _highpass_per_shot(surge_rel, shot_bounds, fps, max(params.drift_hz, 0.35))
    sway_nodrift = _highpass_per_shot(sway_rel, shot_bounds, fps, max(params.drift_hz, 0.12))
    th_env = _gauss_smooth_per_shot(np.abs(th_hp), shot_bounds, max(9, int(fps * 0.5)))
    kw_env = _gauss_smooth_per_shot(np.abs(kw_orth) * kv_sm, shot_bounds, max(9, int(fps * 0.5)))
    surge_gate = np.clip(np.maximum((th_env - 0.020) / 0.05, (kw_env - 0.016) / 0.05), 0.15, 1.0)

    # L1 (前后推进)：自适应正/反向圆周相位分量 + 躯干透视与正交膝宽观测 + 门控 3D 纵深
    l1_sig = (
        0.92 * phase_coef * up_vel_n
        + 0.38 * th_n
        + 0.25 * kw_orth_n
        + 0.18 * (_soft_deadzone(surge_hp, 0.020) / 0.14) * surge_gate
    )

    # R0 / R1 / R2 旋转轴（按真实人体骨盆生理行程标尺直映，并修正 R2 极性与高频补全）：
    yaw_3d = np.unwrap(np.asarray(data.get("yaw_3d", np.zeros(n)), dtype=np.float64)).astype(np.float32)
    roll_3d = _clamp_shot_edge_outliers(np.asarray(data.get("roll_3d", np.zeros(n)), dtype=np.float32), shot_bounds, 2)
    pitch_3d = _clamp_shot_edge_outliers(np.asarray(data.get("pitch_3d", np.zeros(n)), dtype=np.float32), shot_bounds, 2)

    # 人物相对镜头朝向镜像符号（正身 mirror_sign≈+1，背身≈-1，侧身平滑归 0）：
    # 保证 2D 画面横移 (raw_dx_2d) 与 3D 身体局部系 (sway_3d / roll_3d) 在正身/背身下始终同向叠加、绝不反号抵消！
    if "facing_sign" in data:
        facing_sm = _gauss_smooth_per_shot(np.clip(np.asarray(data["facing_sign"], dtype=np.float32), -1.0, 1.0), shot_bounds, max(9, int(fps * 0.5)))
        mirror_sign = -facing_sm
    else:
        mirror_sign = _gauss_smooth_per_shot((-np.cos(yaw_3d)).astype(np.float32), shot_bounds, max(9, int(fps * 0.5)))
    dx_body_2d = raw_dx_2d * mirror_sign

    # R0 扭转：优先使用 SMPL-X 脊柱链相对胸腔扭转 Q = R_chest^T @ R_pelvis（彻底对人物转身/绕圈免疫）；
    # 兼容旧缓存（无 twist_spine_3d 时平滑退回 0.25Hz 高通 yaw_3d）
    yaw_rel = _highpass_per_shot(yaw_3d, shot_bounds, fps, 0.25)
    has_spine_twist = ("twist_spine_3d" in data) and (float(np.std(data["twist_spine_3d"])) > 1e-4)
    twist_rel = np.zeros(n, dtype=np.float32)
    if has_spine_twist:
        ts_raw = _clamp_shot_edge_outliers(np.asarray(data["twist_spine_3d"], dtype=np.float32), shot_bounds, 2)
        for s, e in shot_bounds:
            s_i, e_i = int(s), int(e)
            twist_rel[s_i:e_i + 1] = ts_raw[s_i:e_i + 1] - float(np.median(ts_raw[s_i:e_i + 1]))
    roll_rel = np.zeros(n, dtype=np.float32)
    pitch_rel = np.zeros(n, dtype=np.float32)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        roll_rel[s_i:e_i + 1] = roll_3d[s_i:e_i + 1] - float(np.median(roll_3d[s_i:e_i + 1]))
        pitch_rel[s_i:e_i + 1] = pitch_3d[s_i:e_i + 1] - float(np.median(pitch_3d[s_i:e_i + 1]))

    # R1 (侧倾 Roll)：SMPL-X 3D 骨盆侧倾 + 朝向对齐后的 2D 横向位移轻微切向耦合
    r1_sig = (_soft_deadzone(roll_rel, 0.015) / 0.24) - 0.28 * (_soft_deadzone(dx_body_2d, 0.014) / 0.14)
    # R0 (扭转 Twist)：优先骨盆相对胸腔扭转（彻底隔绝快速转身串轴），并辅以轻度侧倾/光流协同
    if has_spine_twist:
        r0_sig = (
            0.85 * (_soft_deadzone(twist_rel, 0.018) / 0.28)
            + 0.22 * (_soft_deadzone(yaw_rel, 0.025) / 0.35)
            + 0.16 * r1_sig
            + 0.10 * w_flow * _gated_hf(hf_r0, 0.025)
        )
    else:
        r0_sig = (_soft_deadzone(yaw_rel, 0.020) / 0.35) + 0.18 * r1_sig + 0.12 * w_flow * _gated_hf(hf_r0, 0.025)
    # R2 (俯仰 Pitch)：
    # - 修正极性为 -pitch_rel（低频前趴/后仰姿态保持，且压住 2.2° 以下静止微颤）；
    # - 叠加高频躯干仰俯 -th_n 与虚拟根部支点反向耦合 (-0.85 * L1)：
    #   骨盆前推 (L1+) 时受下方根部支点约束自然向后仰 (R2-)，后拉 (L1-) 时向前倾 (R2+)！
    r2_sig = (
        0.44 * (_soft_deadzone(-pitch_rel, 0.038) / 0.34)
        - 0.22 * th_n
        - 0.85 * l1_sig
    )

    # L2 (左右摇摆)：原地摇摆/扭胯时骨盆横向位移与侧倾/扭转协同（2D 横移已乘朝向镜像符号）
    l2_sig = (
        0.50 * (_soft_deadzone(sway_nodrift, 0.014) / 0.14)
        + 0.30 * (_soft_deadzone(dx_body_2d, 0.018) / 0.18)
        + 0.35 * r1_sig
        + 0.22 * r0_sig
        + 0.15 * w_flow * _gated_hf(hf_l2, 0.020)
    )

    # 4) 极低频防漂移（可选）+ 时序高斯平滑
    raw_map = {"L0": l0_sig, "L1": l1_sig, "L2": l2_sig, "R0": r0_sig, "R1": r1_sig, "R2": r2_sig}
    for ax in STD_AXES:
        s_arr = raw_map[ax]
        if params.drift_hz > 1e-4:
            s_arr = _highpass_per_shot(s_arr, shot_bounds, fps, params.drift_hz)
        s_arr = _gauss_smooth_per_shot(s_arr, shot_bounds, params.smooth_win)
        raw_map[ax] = s_arr

    # 5) 映射到 0..100 位置曲线：
    # - L0 保持温和自适应（但 min_scale=0.65 防止静止镜头拉满噪声）；
    # - L1/L2/R0/R1/R2 严格按真实物理尺度直映（不做每镜头强行拉满），人物不动时稳停在 50！
    def _map_physical(sig: np.ndarray, gain: float, max_span: float) -> np.ndarray:
        out = np.full(n, 50.0, dtype=np.float32)
        for s, e in shot_bounds:
            s_i, e_i = int(s), int(e)
            seg = np.nan_to_num(sig[s_i:e_i + 1].astype(np.float32), nan=0.0)
            m = min(3, len(seg) // 3)
            taper = np.ones(len(seg), dtype=np.float32)
            for k in range(m):
                w = (k + 1) / float(m + 1)
                taper[k] *= w
                taper[-(k + 1)] *= w
            mapped = 50.0 + np.clip(seg * max_span * float(gain), -46.0, 46.0) * taper
            out[s_i:e_i + 1] = np.clip(mapped, 4.0, 96.0)
        return out

    pos_30hz: dict[str, np.ndarray] = {
        "L0": _normalize_per_shot_absolute(raw_map["L0"], shot_bounds, gain=params.position_gain, min_scale=0.65, max_span=45.0),
        "L1": _map_physical(raw_map["L1"], gain=params.trans_gain, max_span=42.0),
        "L2": _map_physical(raw_map["L2"], gain=params.trans_gain, max_span=42.0),
        "R0": _map_physical(raw_map["R0"], gain=params.rot_gain, max_span=42.0),
        "R1": _map_physical(raw_map["R1"], gain=params.rot_gain, max_span=42.0),
        "R2": _map_physical(raw_map["R2"], gain=params.rot_gain, max_span=42.0),
    }

    # 6) 虚拟根部指向锥约束（保证 SR6 六连杆物理自洽）
    pos_30hz = root_solver.apply_virtual_root_workspace_cone(pos_30hz)

    # 7) 提取关键帧 + Funscript Doctor 物理安全限速
    wanted = set(params.axes)
    tracks: dict[str, list[list[int]]] = {}
    for ax in STD_AXES:
        if ax not in wanted:
            continue
        eps = params.dp_epsilon if ax == "L0" else max(1.8, params.dp_epsilon * 1.15)
        spd = params.max_speed if ax == "L0" else min(params.max_speed, 320.0)
        mdt = 45 if ax == "L0" else 55
        acts = baker._extract_keyframes(pos_30hz[ax], times_ms, min_prominence=3.5, dp_epsilon=eps, min_dt_ms=mdt)
        tracks[ax] = baker._enforce_physical_safety(acts, max_speed=spd, min_dt_ms=mdt)

    bake_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    preview: dict = {
        "fps": round(fps, 2),
        "n_frames": n,
        "shot_bounds": shot_bounds.tolist(),
        "shot_cuts_ms": [int(x) for x in np.asarray(data.get("shot_cuts_ms", [])).tolist()],
        "backend": str(np.atleast_1d(data.get("backend", "GVHMR + SMPL (CUDA)"))[0]),
        "pelvis_xy": np.round(pelvis_xy, 4).tolist(),
    }
    if include_static:
        preview["pelvis_axes_2d"] = np.round(np.asarray(data["pelvis_axes_2d"], dtype=np.float32), 3).tolist()
        preview["skel_2d"] = np.round(np.asarray(data["skel_2d"], dtype=np.float32), 4).tolist()
        preview["pose_conf"] = np.round(pose_conf, 2).tolist()
        preview["flow_conf"] = np.round(flow_conf, 2).tolist()

    return {
        "pos_30hz": pos_30hz,
        "tracks": tracks,
        "preview": preview,
        "bake_ms": bake_ms,
    }
