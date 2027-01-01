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
    """按镜头上下界非对称包络 (p05↔p95) 归一化绝对位置曲线：

    - 彻底消除骑乘/蹲起动作「底短顶长」时以 median 对称归一化导致真实到底波谷悬在 14~24 的问题；
    - 保留真实低频高低层次（不盲目拉低高位轻弹），并将底部软膝起点推迟至 knee=42（pos=8）以保证真实坐底干脆触底至 2~6；
    - 静止/微动镜头（half_span < min_scale）平滑回退至 median 中心并由 min_scale 兜底，绝不放大噪声。
    """
    n = len(sig)
    out = np.full(n, 50.0, dtype=np.float32)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        seg = np.nan_to_num(sig[s_i:e_i + 1].astype(np.float32), nan=0.0)
        if len(seg) < 2:
            continue
        med = float(np.median(seg))
        lo_ref = float(np.percentile(seg, 5))
        hi_ref = float(np.percentile(seg, 95))
        c_mid = 0.5 * (lo_ref + hi_ref)
        half_span = 0.5 * (hi_ref - lo_ref)
        if half_span < min_scale:
            act_blend = half_span / max(min_scale, 1e-6)
            center = (1.0 - act_blend) * med + act_blend * c_mid
            scale = min_scale
        else:
            center = c_mid
            scale = half_span
        centered = seg - center
        m = min(3, len(seg) // 3)
        taper = np.ones(len(seg), dtype=np.float32)
        for k in range(m):
            w = (k + 1) / float(m + 1)
            taper[k] *= w
            taper[-(k + 1)] *= w
        raw_delta = (centered / scale) * max_span * float(gain)
        mapped = 50.0 + _soft_knee(raw_delta, knee=42.0, limit=48.0) * taper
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


def _merge_pseudo_cuts(
    shot_bounds: np.ndarray,
    pelvis_xy: np.ndarray,
    torso_h: np.ndarray,
    facing_sign: np.ndarray | None = None,
) -> np.ndarray:
    """合并同一机位下因 VAM 瞬间换装/闪光特效被 TransNetV2 误切的伪切镜边界。

    判据：切镜前后两侧均非纯静止片头/片尾卡，且边界附近骨盆 2D 锚点 (px, py)、
    躯干表观尺度 torso_h 与朝向符号均连续无突变 -> 合并为连续长镜头，避免每 2 秒强制回中与打碎相位窗。
    """
    if len(shot_bounds) <= 1:
        return shot_bounds
    merged: list[list[int]] = [[int(shot_bounds[0, 0]), int(shot_bounds[0, 1])]]
    for idx in range(1, len(shot_bounds)):
        s_prev, e_prev = merged[-1]
        s_cur, e_cur = int(shot_bounds[idx, 0]), int(shot_bounds[idx, 1])
        len_prev = e_prev - s_prev + 1
        len_cur = e_cur - s_cur + 1
        if s_cur != e_prev + 1 or len_prev < 6 or len_cur < 6:
            merged.append([s_cur, e_cur])
            continue

        # 片头/片尾纯静止黑屏/标题卡（垂直振幅极小）保持独立隔离，绝不并入正片
        py_ptp_prev = float(np.ptp(pelvis_xy[s_prev:e_prev + 1, 1]))
        py_ptp_cur = float(np.ptp(pelvis_xy[s_cur:e_cur + 1, 1]))
        if py_ptp_prev < 0.015 or py_ptp_cur < 0.015:
            merged.append([s_cur, e_cur])
            continue

        w_prev = min(15, len_prev)
        w_cur = min(15, len_cur)
        tail_xy = pelvis_xy[e_prev - w_prev + 1:e_prev + 1]
        head_xy = pelvis_xy[s_cur:s_cur + w_cur]
        dx = abs(float(np.median(head_xy[:, 0])) - float(np.median(tail_xy[:, 0])))
        dy = abs(float(np.median(head_xy[:, 1])) - float(np.median(tail_xy[:, 1])))

        th_prev = float(np.median(torso_h[s_prev:e_prev + 1]))
        th_cur = float(np.median(torso_h[s_cur:e_cur + 1]))
        rel_dth = abs(th_cur - th_prev) / max(0.06, 0.5 * (th_prev + th_cur))

        dface = 0.0
        if facing_sign is not None and len(facing_sign) > e_cur:
            f_prev = float(np.median(facing_sign[e_prev - w_prev + 1:e_prev + 1]))
            f_cur = float(np.median(facing_sign[s_cur:s_cur + w_cur]))
            dface = abs(f_cur - f_prev)

        if dx < 0.065 and dy < 0.16 and rel_dth < 0.24 and dface < 0.45:
            merged[-1][1] = e_cur
        else:
            merged.append([s_cur, e_cur])
    return np.asarray(merged, dtype=np.int32)


def _sanitize_hip_drops(
    pelvis_xy: np.ndarray,
    torso_h: np.ndarray,
    skel_2d: np.ndarray,
    skel_valid: np.ndarray | None,
    pose_conf: np.ndarray,
    shot_bounds: np.ndarray,
    aspect_wh: float,
    fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """检测并修复多人物重叠下 ViTPose 髋点瞬时下跳到身下伴侣骨盆导致的锚点突降尖刺。

    物理不变量：正常下蹲/坐落时肩部与髋部同向下降，躯干长度 torso_h 稳定或因前倾略缩；
    只有髋点误跳到下方伴侣骨盆时，才会出现「肩部维持高位甚至上抬，但髋部突降导致 torso_h 骤拉长 15%~50% 且置信度骤降」。
    修复策略：以可靠的肩部高度 sh_mid_y 叠加邻近有效帧插值的真实躯干纵差 d_y 重建髋点，
    既彻底消除锚点下跳尖刺，又完整保留波峰真实起伏而不削平动作！
    """
    n = len(pelvis_xy)
    pxy = np.asarray(pelvis_xy, dtype=np.float32).copy()
    th = np.asarray(torso_h, dtype=np.float32).copy()
    sk = np.asarray(skel_2d, dtype=np.float32).copy()
    if sk.ndim != 3 or sk.shape[1] < 4 or n < 15:
        return pxy, th, sk

    sv = np.asarray(skel_valid, dtype=np.uint8) if skel_valid is not None else np.ones(sk.shape[:2], dtype=np.uint8)
    pc = np.asarray(pose_conf, dtype=np.float32)
    win_base = max(61, int(round(fps * 8.0)) | 1)
    max_gap = max(18, int(round(fps * 1.5)))

    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        seg_len = e_i - s_i + 1
        if seg_len < 20:
            continue
        seg_pxy = pxy[s_i:e_i + 1]
        seg_th = th[s_i:e_i + 1]
        seg_sk = sk[s_i:e_i + 1]
        seg_sv = sv[s_i:e_i + 1]
        seg_pc = pc[s_i:e_i + 1]

        win = min(win_base, max(21, (seg_len // 3) | 1))
        loc_th = np.maximum(0.06, ndimage.median_filter(seg_th, size=win, mode="nearest"))
        sh_ok = (seg_sv[:, 0] > 0) & (seg_sv[:, 1] > 0) & (seg_sk[:, 0, 1] > 0.01) & (seg_sk[:, 1, 1] > 0.01)
        sh_x = 0.5 * (seg_sk[:, 0, 0] + seg_sk[:, 1, 0])
        sh_y = 0.5 * (seg_sk[:, 0, 1] + seg_sk[:, 1, 1])

        # 判据：躯干瞬时异常拉长 + 髋点显著低于「肩高 + 局部稳态躯干高」
        ratio = seg_th / loc_th
        dy_excess = seg_pxy[:, 1] - (sh_y + loc_th)
        bad = sh_ok & (dy_excess > 0.10 * loc_th) & (
            (ratio > 1.22) | ((ratio > 1.12) & (seg_pc < 0.74))
        )
        if not np.any(bad):
            continue

        # 顺带吸收相邻 1 帧 15->30fps 重采样过渡半跳帧
        bad_ext = bad.copy()
        if seg_len >= 3:
            nbr = np.zeros(seg_len, dtype=bool)
            nbr[1:] |= bad[:-1]
            nbr[:-1] |= bad[1:]
            bad_ext |= nbr & sh_ok & (ratio > 1.08) & (dy_excess > 0.06 * loc_th) & (seg_pc < 0.78)

        good = (~bad_ext) & sh_ok
        if int(good.sum()) < 6:
            continue
        gx = np.flatnonzero(good)
        bx = np.flatnonzero(bad_ext)
        pos = np.searchsorted(gx, bx)
        dl = np.where(pos > 0, np.abs(bx - gx[np.clip(pos - 1, 0, len(gx) - 1)]), 99999)
        dr = np.where(pos < len(gx), np.abs(gx[np.clip(pos, 0, len(gx) - 1)] - bx), 99999)
        fix_i = bx[np.minimum(dl, dr) <= max_gap]
        if len(fix_i) == 0:
            continue

        # 肩部引导重建：插值有效帧的 (hip - shoulder) 相对向量，叠加到当前帧可靠肩部位置
        dx_g = seg_pxy[gx, 0] - sh_x[gx]
        dy_g = seg_pxy[gx, 1] - sh_y[gx]
        new_x = np.clip(sh_x[fix_i] + np.interp(fix_i, gx, dx_g), 0.0, 1.0)
        new_y = np.clip(sh_y[fix_i] + np.interp(fix_i, gx, dy_g), 0.0, 1.0)
        shift_x = new_x - seg_pxy[fix_i, 0]
        shift_y = new_y - seg_pxy[fix_i, 1]

        seg_pxy[fix_i, 0] = new_x
        seg_pxy[fix_i, 1] = new_y
        # 同步修正左右髋骨骼点 (2, 3) 与躯干高 torso_h
        seg_sk[fix_i, 2, 0] = np.clip(seg_sk[fix_i, 2, 0] + shift_x, 0.0, 1.0)
        seg_sk[fix_i, 2, 1] = np.clip(seg_sk[fix_i, 2, 1] + shift_y, 0.0, 1.0)
        seg_sk[fix_i, 3, 0] = np.clip(seg_sk[fix_i, 3, 0] + shift_x, 0.0, 1.0)
        seg_sk[fix_i, 3, 1] = np.clip(seg_sk[fix_i, 3, 1] + shift_y, 0.0, 1.0)
        seg_th[fix_i] = np.maximum(
            0.06,
            np.hypot((new_x - sh_x[fix_i]) * aspect_wh, new_y - sh_y[fix_i]).astype(np.float32),
        )

    return pxy, th, sk


def _sanitize_skel_2d(
    skel_2d: np.ndarray,
    skel_valid: np.ndarray | None,
    ref_h_arr: np.ndarray,
    shot_bounds: np.ndarray,
    aspect_wh: float,
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """按镜头对 2D 骨骼做单腿/双腿跳人检测与倒肩修复（兼容已有旧缓存，并同步净化解算与前端预览骨骼）。

    skel_2d 索引：0:ls, 1:rs, 2:lh, 3:rh, 4:lk, 5:rk, 6:la, 7:ra。
    返回 (clean_skel_2d, limb_jump_mask[N])，其中 limb_jump_mask 标记双膝是否发生过跳腿插值。
    """
    n = len(skel_2d)
    clean = np.asarray(skel_2d, dtype=np.float32).copy()
    knee_jumped = np.zeros(n, dtype=bool)
    if clean.ndim != 3 or clean.shape[1] < 6 or n < 15:
        return clean, knee_jumped

    sv = np.asarray(skel_valid, dtype=np.uint8) if skel_valid is not None else np.ones(clean.shape[:2], dtype=np.uint8)
    win_base = max(91, int(round(fps * 10.0)) | 1)
    max_gap = max(30, int(round(fps * 4.0)))

    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        seg_len = e_i - s_i + 1
        if seg_len < 20:
            continue
        seg = clean[s_i:e_i + 1]
        sv_seg = sv[s_i:e_i + 1]
        ref_h = max(0.06, float(np.median(ref_h_arr[s_i:e_i + 1])))
        win = min(win_base, max(31, (seg_len // 3) | 1))

        def _fix_joint(j_idx: int, bad_m: np.ndarray) -> None:
            if not np.any(bad_m):
                return
            good_m = (~bad_m) & (sv_seg[:, j_idx] > 0) & (seg[:, j_idx, 1] > 0.01)
            if int(good_m.sum()) < 6:
                return
            gx = np.flatnonzero(good_m)
            bx = np.flatnonzero(bad_m)
            pos = np.searchsorted(gx, bx)
            dl = np.where(pos > 0, np.abs(bx - gx[np.clip(pos - 1, 0, len(gx) - 1)]), 99999)
            dr = np.where(pos < len(gx), np.abs(gx[np.clip(pos, 0, len(gx) - 1)] - bx), 99999)
            fix_i = bx[np.minimum(dl, dr) <= max_gap]
            if len(fix_i) == 0:
                return
            seg[fix_i, j_idx, 0] = np.interp(fix_i, gx, seg[gx, j_idx, 0])
            seg[fix_i, j_idx, 1] = np.interp(fix_i, gx, seg[gx, j_idx, 1])

        # 1) 左右膝 (4,5) 与左右踝 (6,7) 独立相对同侧髋 (2,3) 横纵偏离中值检测
        leg_specs = [(4, 2, 0.30), (5, 3, 0.30)]
        if clean.shape[1] >= 8:
            leg_specs += [(6, 2, 0.36), (7, 3, 0.36)]
        for j_idx, h_idx, thr_x in leg_specs:
            v = (sv_seg[:, j_idx] > 0) & (sv_seg[:, h_idx] > 0) & (seg[:, j_idx, 1] > 0.01) & (seg[:, h_idx, 1] > 0.01)
            if int(v.sum()) < 15:
                continue
            v_idx = np.flatnonzero(v)
            rx = ((seg[:, j_idx, 0] - seg[:, h_idx, 0]) * aspect_wh) / ref_h
            ry = (seg[:, j_idx, 1] - seg[:, h_idx, 1]) / ref_h
            rx_f = np.interp(np.arange(seg_len), v_idx, rx[v_idx])
            ry_f = np.interp(np.arange(seg_len), v_idx, ry[v_idx])
            loc_rx = ndimage.median_filter(rx_f, size=win, mode="nearest")
            loc_ry = ndimage.median_filter(ry_f, size=win, mode="nearest")
            bad = v & ((np.abs(rx - loc_rx) > thr_x) | (np.abs(ry - loc_ry) > 0.45))
            if j_idx in (4, 5):
                knee_jumped[s_i:e_i + 1] |= bad
            _fix_joint(j_idx, bad)

        # 2) 左右肩 (0,1) 跌落到髋部附近的异常帧修复
        for s_idx, h_idx in ((0, 2), (1, 3)):
            v = (sv_seg[:, s_idx] > 0) & (sv_seg[:, h_idx] > 0) & (seg[:, s_idx, 1] > 0.01) & (seg[:, h_idx, 1] > 0.01)
            if int(v.sum()) < 15:
                continue
            bad_sh = v & ((seg[:, h_idx, 1] - seg[:, s_idx, 1]) < 0.12 * ref_h)
            _fix_joint(s_idx, bad_sh)

    return clean, knee_jumped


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
    raw_shot_bounds = np.asarray(data["shot_bounds"], dtype=np.int32)
    n = len(times_ms)
    if n < 2:
        return {"pos_30hz": {}, "tracks": {}, "bake_ms": 0.0}

    has_aspect = "aspect_wh" in data
    aspect_wh = float(np.atleast_1d(data.get("aspect_wh", 16.0 / 9.0))[0])
    aspect_wh = max(0.25, min(4.0, aspect_wh))
    # 将水平归一化位移统一换算至 16:9 等尺度基准，彻底消除竖屏(9:16) 3.2x 尺度畸变且兼容旧缓存
    x_aspect_scale = aspect_wh / (16.0 / 9.0)

    raw_pelvis_xy = _clamp_shot_edge_outliers(np.asarray(data["pelvis_xy"], dtype=np.float32), raw_shot_bounds, 3)
    torso_h = np.maximum(0.06, _clamp_shot_edge_outliers(np.asarray(data["torso_h"], dtype=np.float32), raw_shot_bounds, 3))
    raw_facing = np.asarray(data["facing_sign"], dtype=np.float32) if "facing_sign" in data else None
    shot_bounds = _merge_pseudo_cuts(raw_shot_bounds, raw_pelvis_xy, torso_h, raw_facing)
    pose_conf = np.clip(np.asarray(data.get("pose3d_conf", np.ones(n)), dtype=np.float32), 0.0, 1.0)
    flow_conf = np.clip(np.asarray(data.get("flow_conf", np.zeros(n)), dtype=np.float32), 0.0, 1.0)
    raw_skel_2d = np.asarray(data.get("skel_2d", np.zeros((n, 8, 2))), dtype=np.float32)
    raw_skel_valid = np.asarray(data["skel_valid"]) if "skel_valid" in data else None

    # 修复多人物重叠下 ViTPose 髋点瞬时下跳到身下伴侣骨盆导致的锚点突降尖刺（如 75(1) 00:47/00:49）
    raw_pelvis_xy, torso_h, raw_skel_2d = _sanitize_hip_drops(
        raw_pelvis_xy, torso_h, raw_skel_2d, raw_skel_valid, pose_conf, shot_bounds, aspect_wh, fps
    )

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

    # 1) SMPL 重力对齐全局 3D 骨盆平移 (y_3d 上下, surge_3d 前后, sway_3d 左右) + 2D 关键点特征
    y_3d = _clamp_shot_edge_outliers(np.asarray(data.get("y_3d", np.zeros(n)), dtype=np.float32), shot_bounds, 2)
    surge_3d = _clamp_shot_edge_outliers(np.asarray(data.get("surge_3d", np.zeros(n)), dtype=np.float32), shot_bounds, 2)
    sway_3d = _clamp_shot_edge_outliers(np.asarray(data.get("sway_3d", np.zeros(n)), dtype=np.float32), shot_bounds, 2)
    skel_2d, knee_jumped = _sanitize_skel_2d(raw_skel_2d, raw_skel_valid, ref_h_arr, shot_bounds, aspect_wh, fps)

    if skel_2d.ndim == 3 and skel_2d.shape[1] >= 6:
        kd_x = (skel_2d[:, 4, 0] - skel_2d[:, 5, 0]) * x_aspect_scale
        kd_y = skel_2d[:, 4, 1] - skel_2d[:, 5, 1]
        knee_w = np.hypot(kd_x, kd_y).astype(np.float32)
        # 收紧画框边缘裁切阈值 (y < 0.945)，避免双膝贴底边被截断产生反相膝宽变化（如视频A 2~7s）
        in_frame_k = (
            (skel_2d[:, 4, 0] > 0.03) & (skel_2d[:, 4, 0] < 0.97)
            & (skel_2d[:, 5, 0] > 0.03) & (skel_2d[:, 5, 0] < 0.97)
            & (skel_2d[:, 4, 1] > 0.05) & (skel_2d[:, 4, 1] < 0.945)
            & (skel_2d[:, 5, 1] > 0.05) & (skel_2d[:, 5, 1] < 0.945)
        )
        if raw_skel_valid is not None:
            sv = raw_skel_valid
            base_kv = (sv[:, 4] > 0) & (sv[:, 5] > 0) & in_frame_k & (~knee_jumped)
            # 剔除 ViTPose 膝关键点滑脱到长筒靴脚踝处的伪帧（||knee - ankle|| 坍缩，如视频B 01:14）
            if skel_2d.shape[1] >= 8 and sv.shape[1] >= 8:
                ka_l = np.hypot((skel_2d[:, 4, 0] - skel_2d[:, 6, 0]) * x_aspect_scale, skel_2d[:, 4, 1] - skel_2d[:, 6, 1])
                ka_r = np.hypot((skel_2d[:, 5, 0] - skel_2d[:, 7, 0]) * x_aspect_scale, skel_2d[:, 5, 1] - skel_2d[:, 7, 1])
                slip_l = (sv[:, 6] > 0) & (ka_l < 0.18 * ref_h_arr)
                slip_r = (sv[:, 7] > 0) & (ka_r < 0.18 * ref_h_arr)
                base_kv = base_kv & (~slip_l) & (~slip_r)
        else:
            base_kv = in_frame_k & (~knee_jumped)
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

    # 抗单侧耸肩/抬手干扰的稳健躯干高 torso_h_eff：人物单手抚胸/撩发时未抬手侧肩髋长保持稳定
    torso_h_eff = torso_h.copy()
    if skel_2d.ndim == 3 and skel_2d.shape[1] >= 4:
        if "skel_valid" in data:
            sv4 = np.asarray(data["skel_valid"])
            sh_hip_v = (sv4[:, 0] > 0) & (sv4[:, 1] > 0) & (sv4[:, 2] > 0) & (sv4[:, 3] > 0)
        else:
            sh_hip_v = (skel_2d[:, 0, 1] > 0.01) & (skel_2d[:, 1, 1] > 0.01) & (skel_2d[:, 2, 1] > 0.01) & (skel_2d[:, 3, 1] > 0.01)
        side_l = np.hypot((skel_2d[:, 0, 0] - skel_2d[:, 2, 0]) * aspect_wh, skel_2d[:, 0, 1] - skel_2d[:, 2, 1])
        side_r = np.hypot((skel_2d[:, 1, 0] - skel_2d[:, 3, 0]) * aspect_wh, skel_2d[:, 1, 1] - skel_2d[:, 3, 1])
        min_side = np.minimum(side_l, side_r)
        valid_side = sh_hip_v & (min_side > 0.04)
        torso_h_eff = np.where(valid_side, 0.55 * torso_h + 0.45 * min_side, torso_h).astype(np.float32)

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
        ref_he = max(0.06, float(np.median(torso_h_eff[s_i:e_i + 1])))
        raw_dx_2d[s_i:e_i + 1] = ((pelvis_xy[s_i:e_i + 1, 0] - float(np.median(pelvis_xy[s_i:e_i + 1, 0]))) * x_aspect_scale) / ref_h
        raw_dy_2d[s_i:e_i + 1] = -(pelvis_xy[s_i:e_i + 1, 1] - float(np.median(pelvis_xy[s_i:e_i + 1, 1]))) / ref_h
        y_3d_rel[s_i:e_i + 1] = y_3d[s_i:e_i + 1] - float(np.median(y_3d[s_i:e_i + 1]))
        surge_rel[s_i:e_i + 1] = surge_3d[s_i:e_i + 1] - float(np.median(surge_3d[s_i:e_i + 1]))
        sway_rel[s_i:e_i + 1] = sway_3d[s_i:e_i + 1] - float(np.median(sway_3d[s_i:e_i + 1]))
        th_rel[s_i:e_i + 1] = (torso_h_eff[s_i:e_i + 1] - ref_he) / ref_he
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
    pitch_3d_raw = _clamp_shot_edge_outliers(np.asarray(data.get("pitch_3d", np.zeros(n)), dtype=np.float32), shot_bounds, 2)
    pi3_hp = _gauss_smooth_per_shot(_highpass_per_shot(pitch_3d_raw, shot_bounds, fps, 0.35), shot_bounds, 5)
    div_pos = _bandpass_flow_pos(np.asarray(data.get("flow_div", np.zeros(n)), dtype=np.float32), shot_bounds, fps, 0.45, 4.5)

    # 使用 4.5s 相位滑窗（兼顾 6~8 拍稳态性与 7~15s 短时正/反向画圈换向响应）
    win_f = max(75, int(round(fps * 4.5)))
    _, c_th = _sliding_orth_and_corr(th_hp, up_hp, up_vel, shot_bounds, win_f)
    kw_orth, c_kw = _sliding_orth_and_corr(-kw_hp, up_hp, up_vel, shot_bounds, win_f)
    _, c_pi3 = _sliding_orth_and_corr(pi3_hp, up_hp, up_vel, shot_bounds, win_f)
    _, c_div_raw = _sliding_orth_and_corr(div_pos, up_hp, up_vel, shot_bounds, win_f)
    c_div = -c_div_raw  # 与 c_th / c_kw 同号约定：正向 a 动作 (上抬前推) > 0，反向 b 动作 (下坐前推) < 0

    # 相干度优先圆周相位融合：
    # 1) 杜绝双膝边缘裁切/滑脱/直立微颤噪声产生的反向 c_kw 抵消 c_th；
    # 2) 接入骨盆自身径向光流散度 c_div（不依赖双膝且不受上身俯仰干扰），并加严格防误伤门槛：
    #    - 同向时互相加固；
    #    - 反向冲突时，若 c_th 本身强且清晰 (|c_th|>=0.45 或 |c_th|>=|c_div|，如裙摆甩动) 彻底忽略反向光流，零误伤；
    #    - 仅当 c_th 明显被上身俯仰抵消变弱 (|c_th|<0.45) 且骨盆光流高置信且显著更强 (|c_div|>|c_th|+0.12, flow_conf>=0.80) 时，
    #      允许 c_div 接管判向并解除正向托底，精准识别近景无腿 b 动作换向！
    kv_sm = _gauss_smooth_per_shot(knee_valid, shot_bounds, max(15, int(fps * 2.0)))
    kw_env = _gauss_smooth_per_shot(np.abs(kw_orth) * kv_sm, shot_bounds, max(9, int(fps * 0.5)))
    kw_amp_gate = np.clip((kw_env - 0.014) / 0.018, 0.0, 1.0)
    fc_sm = _gauss_smooth_per_shot(flow_conf, shot_bounds, max(15, int(fps * 1.5)))
    div_conf_w = np.clip((fc_sm - 0.65) / 0.20, 0.0, 1.0)

    div_conflict = (c_div * c_th) < 0.0
    div_override = div_conflict & (fc_sm >= 0.80) & (np.abs(c_th) < 0.45) & (np.abs(c_div) >= 0.32) & (np.abs(c_div) > np.abs(c_th) + 0.05)
    # 平滑接管包络，避免边界帧硬跳变
    div_ov_w = _gauss_smooth_per_shot(div_override.astype(np.float32), shot_bounds, max(9, int(fps * 0.6)))

    w_th_c = 0.65 * (1.0 - 0.85 * div_ov_w) * (0.18 + np.abs(c_th))
    w_kw_base = np.clip((kv_sm - 0.55) / 0.30, 0.0, 1.0) * kw_amp_gate * 0.35
    conflict_kw = (c_kw * c_th < 0.0) & (np.abs(c_th) > 0.22)
    w_kw_c = np.where(conflict_kw, w_kw_base * 0.12, w_kw_base) * (1.0 - 0.80 * div_ov_w) * (0.18 + np.abs(c_kw))
    w_pi_c = 0.22 * (1.0 - 0.50 * div_ov_w) * (0.15 + np.abs(c_pi3))
    w_div_agree = np.where(div_conflict, 0.0, 0.42 * div_conf_w)
    w_div_c = (w_div_agree + 0.85 * div_ov_w * div_conf_w) * (0.18 + np.abs(c_div))
    c_raw = (w_th_c * c_th + w_kw_c * c_kw + w_pi_c * c_pi3 + w_div_c * c_div) / np.maximum(w_th_c + w_kw_c + w_pi_c + w_div_c, 1e-4)

    # 局部滑窗圆周惯性保持（±10s 局部邻域）：
    # 若前后 ~16s 邻域存在稳定一致的画圈方向，仅短暂数秒因单手撩发/膝点滑脱导致 c_raw 塌陷，则平滑托底维持圆周；
    # 若舞者真实切换为反向画圈（div_ov_w > 0 或 seg_c*loc_sgn <= -0.16）或持续纯上下起伏，不强行拉回原方向！
    loc_sigma = max(18.0, fps * 8.0)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        if e_i - s_i + 1 < int(fps * 4.0):
            continue
        seg_c = c_raw[s_i:e_i + 1].astype(np.float64)
        seg_act = l0_active[s_i:e_i + 1].astype(np.float64)
        seg_ov = div_ov_w[s_i:e_i + 1].astype(np.float64)
        if float(seg_act.sum()) < fps * 3.0:
            continue
        w_num = ndimage.gaussian_filter1d(seg_c * seg_act, loc_sigma, mode="nearest")
        w_den = np.maximum(ndimage.gaussian_filter1d(seg_act, loc_sigma, mode="nearest"), 1e-4)
        loc_c = w_num / w_den
        loc_sgn = np.where(loc_c >= 0.0, 1.0, -1.0)
        same_num = ndimage.gaussian_filter1d(((seg_c * loc_sgn) > 0.0).astype(np.float64) * seg_act, loc_sigma, mode="nearest")
        loc_same = same_num / w_den
        # 仅当局部邻域画圈共识明确 (|loc_c|>=0.20 且同向占比>=0.62) 时才托底，并随局部共识强度平滑渐入
        cons_w = np.clip((np.abs(loc_c) - 0.18) / 0.14, 0.0, 1.0) * np.clip((loc_same - 0.58) / 0.14, 0.0, 1.0)
        floor_mag = np.minimum(0.52, 0.80 * np.abs(loc_c))
        # 若出现明确反向磨蹭换向 (seg_c * loc_sgn <= -0.16) 或骨盆光流确认反向接管 (seg_ov > 0)，解除托底
        hold_w = seg_act * cons_w * (1.0 - np.clip(seg_ov * 1.4, 0.0, 1.0)) * np.clip((seg_c * loc_sgn + 0.16) / 0.22, 0.0, 1.0)
        boosted = loc_sgn * np.maximum(seg_c * loc_sgn, floor_mag)
        c_raw[s_i:e_i + 1] = ((1.0 - 0.88 * hold_w) * seg_c + (0.88 * hold_w) * boosted).astype(np.float32)

    c_phase = _gauss_smooth_per_shot(c_raw, shot_bounds, max(15, int(fps * 1.2)))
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
    # 当动作不是纯 90° 正交画圈而是「同相斜向前推/后拉」（|phase_coef| 较小但 th_hp / surge_hp 活跃，如 147.mp4 00:15-00:22）时，
    # 按 non_circ_w 平滑释放直接前推观测权重，避免斜推段落的 L1 被正交化压扁，同时对静止段与纯直上直下保持零放大！
    non_circ_w = (1.0 - 0.72 * np.abs(phase_coef)) * l0_active
    th_l1_w = (0.38 + 0.44 * non_circ_w) * (1.0 - 0.75 * div_ov_w)
    l1_sig = (
        0.92 * phase_coef * up_vel_n
        + th_l1_w * th_n
        + 0.25 * kw_orth_n
        + (0.18 + 0.26 * non_circ_w) * (_soft_deadzone(surge_hp, 0.018) / 0.11) * surge_gate
    )

    # R0 / R1 / R2 旋转轴（按真实人体骨盆生理行程标尺直映，剥离上身胸腔摆姿对骨盆 R0 的虚假串扰）：
    yaw_3d = np.unwrap(np.asarray(data.get("yaw_3d", np.zeros(n)), dtype=np.float64)).astype(np.float32)
    roll_3d = _clamp_shot_edge_outliers(np.asarray(data.get("roll_3d", np.zeros(n)), dtype=np.float32), shot_bounds, 2)
    pitch_3d = pitch_3d_raw

    # 人物相对镜头朝向镜像符号（正身 mirror_sign≈+1，背身≈-1，侧身平滑归 0）：
    # 保证 2D 画面横移 (raw_dx_2d) 与 3D 身体局部系 (sway_3d / roll_3d) 在正身/背身下始终同向叠加、绝不反号抵消！
    if "facing_sign" in data:
        facing_sm = _gauss_smooth_per_shot(np.clip(np.asarray(data["facing_sign"], dtype=np.float32), -1.0, 1.0), shot_bounds, max(9, int(fps * 0.5)))
        mirror_sign = -facing_sm
    else:
        mirror_sign = _gauss_smooth_per_shot((-np.cos(yaw_3d)).astype(np.float32), shot_bounds, max(9, int(fps * 0.5)))
    dx_body_2d = raw_dx_2d * mirror_sign

    # R0 扭转（安全限幅辅助轴）：
    # 1) 严格使用骨盆刚体自身水平偏航 yaw_3d（剥离上身胸腔摆姿对骨盆 R0 的虚假串扰）；
    # 2) 采用 0.14Hz 缓高通（或用户更高的 drift_hz）：滤除 GVHMR 慢漂移并让持续背身/连续转圈自然缓回中，同时完整保留 1~3s 真实扭胯与侧身；
    # 3) 物理角度直映 + 渐进软压缩安全上限（按 TCode R0 0..100 ↔ -90°..+90° 标尺）：
    #    - 0°~4.5° 死区滤噪，无扭胯时稳停 50；
    #    - 15°~45° 中小幅扭胯近 1:1 高保真还原；
    #    - 90° 侧身压缩至 ~59° (pos≈17..83)，任意 120°~180°+ 大转身严格封顶 ≤ 66° (pos∈[13.3, 86.7])，
    #      且 rot_gain 置于 tanh 内部，哪怕调高增益也绝不突破机械安全边界！
    r0_hp_hz = max(float(params.drift_hz), 0.14)
    yaw_rel_deg = np.degrees(_highpass_per_shot(yaw_3d, shot_bounds, fps, r0_hp_hz)).astype(np.float32)
    yaw_eff_deg = _soft_deadzone(yaw_rel_deg, 4.5)
    r0_max_deg = 66.0
    r0_scale_deg = 62.0
    r0_gain = max(0.0, float(params.rot_gain))
    r0_out_deg = np.sign(yaw_eff_deg) * r0_max_deg * np.tanh((np.abs(yaw_eff_deg) * r0_gain) / r0_scale_deg)
    r0_hf_deg = (3.5 * min(1.0, r0_gain)) * w_flow * _gated_hf(hf_r0, 0.030)
    r0_max_norm = r0_max_deg / 90.0

    roll_rel = np.zeros(n, dtype=np.float32)
    pitch_rel = np.zeros(n, dtype=np.float32)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        roll_rel[s_i:e_i + 1] = roll_3d[s_i:e_i + 1] - float(np.median(roll_3d[s_i:e_i + 1]))
        pitch_rel[s_i:e_i + 1] = pitch_3d[s_i:e_i + 1] - float(np.median(pitch_3d[s_i:e_i + 1]))

    # R1 (侧倾 Roll)：SMPL-X 3D 骨盆侧倾 + 朝向对齐后的 2D 横向位移轻微切向耦合
    r1_sig = (_soft_deadzone(roll_rel, 0.015) / 0.24) - 0.28 * (_soft_deadzone(dx_body_2d, 0.014) / 0.14)
    # R0 (扭转 Twist)：归一化到 [-r0_max_norm, +r0_max_norm]（1.0 ↔ ±90°，硬封顶 ±66°）
    r0_sig = np.clip((r0_out_deg + r0_hf_deg) / 90.0, -r0_max_norm, r0_max_norm).astype(np.float32)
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

    # 4) 极低频防漂移（可选）+ 时序高斯平滑（R0 已在饱和前完成 ≥0.14Hz 高通，跳过二次高通以防基线偏移破坏 ±66° 硬上限）
    raw_map = {"L0": l0_sig, "L1": l1_sig, "L2": l2_sig, "R0": r0_sig, "R1": r1_sig, "R2": r2_sig}
    for ax in STD_AXES:
        s_arr = raw_map[ax]
        if ax != "R0" and params.drift_hz > 1e-4:
            s_arr = _highpass_per_shot(s_arr, shot_bounds, fps, params.drift_hz)
        s_arr = _gauss_smooth_per_shot(s_arr, shot_bounds, params.smooth_win)
        raw_map[ax] = s_arr

    # 5) 映射到 0..100 位置曲线：
    # - L0 保持温和自适应（但 min_scale=0.65 防止静止镜头拉满噪声）；
    # - L1/L2/R1/R2 严格按真实物理尺度直映（不做每镜头强行拉满），人物不动时稳停在 50；
    # - R0 已完成含 rot_gain 的渐进软压缩与 ±66° 封顶，按 50.0 ± 50.0*r0_sig 直映（严格锁在安全区间 [13.3, 86.7]）！
    def _map_physical(sig: np.ndarray, gain: float, max_span: float, clip_span: float = 46.0) -> np.ndarray:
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
            mapped = 50.0 + np.clip(seg * max_span * float(gain), -clip_span, clip_span) * taper
            out[s_i:e_i + 1] = np.clip(mapped, 50.0 - clip_span, 50.0 + clip_span)
        return out

    pos_30hz: dict[str, np.ndarray] = {
        "L0": _normalize_per_shot_absolute(raw_map["L0"], shot_bounds, gain=params.position_gain, min_scale=0.48, max_span=45.0),
        "L1": _map_physical(raw_map["L1"], gain=params.trans_gain, max_span=42.0),
        "L2": _map_physical(raw_map["L2"], gain=params.trans_gain, max_span=42.0),
        "R0": _map_physical(raw_map["R0"], gain=1.0, max_span=50.0, clip_span=50.0 * r0_max_norm),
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
        "shot_cuts_ms": [int(round(float(times_ms[int(s)]))) for s, _ in shot_bounds[1:] if 0 <= int(s) < n],
        "backend": str(np.atleast_1d(data.get("backend", "GVHMR + SMPL (CUDA)"))[0]),
        "pelvis_xy": np.round(pelvis_xy, 4).tolist(),
    }
    if include_static:
        preview["pelvis_axes_2d"] = np.round(np.asarray(data["pelvis_axes_2d"], dtype=np.float32), 3).tolist()
        preview["skel_2d"] = np.round(skel_2d, 4).tolist()
        preview["pose_conf"] = np.round(pose_conf, 2).tolist()
        preview["flow_conf"] = np.round(flow_conf, 2).tolist()

    return {
        "pos_30hz": pos_30hz,
        "tracks": tracks,
        "preview": preview,
        "bake_ms": bake_ms,
    }
