"""阶段四：毫秒级信号重烘焙引擎（.signals.npz -> 6-DOF Funscript 关键帧 + 物理安全限速）。

核心优势：
  - 视频解码、切镜、追踪与双向 LK 光流只需跑一次并缓存为 scriptgen_signals.npz；
  - 用户调整「预设模式、灵敏度、滤波频段、节拍吸附、限速上限、各轴开关/增益」时，
    直接从缓存数组在 50~200ms 内重烘焙全部六轴脚本，零视频重解码开销。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np
from scipy import signal

from . import calibrator, root_solver
from .tracker import KP_L_HIP, KP_L_SHOULDER, KP_R_HIP, KP_R_SHOULDER

STD_AXES = ("L0", "L1", "L2", "R0", "R1", "R2")


@dataclass
class BakeParams:
    preset: str = "dance"              # dance | ride | pov | gentle
    axes: tuple[str, ...] = STD_AXES   # 需要生成的轴
    sensitivity: float = 1.0           # 主行程增益 (0.4 ~ 1.8)
    secondary_gain: float = 0.75       # 副轴相对活跃度 (0.0 ~ 1.5)
    low_hz: float = 0.32               # 高通截止（滤除慢速运镜漂移）
    high_hz: float = 4.60              # 低通截止（滤除高频像素抖动）
    beat_snap: float = 0.35            # 音频节拍相位吸附强度 0..1（0=关闭）
    beat_window_ms: int = 55           # 节拍吸附搜索窗口 ±ms
    min_prominence: float = 5.0        # 最小有效往复振幅（过滤微颤）
    dp_epsilon: float = 2.2            # Douglas-Peucker 曲线精简容差
    max_speed: float = 400.0           # 机械最大单段速度 (pos/s)
    min_dt_ms: int = 45                # 最小关键帧间隔 (ms)，杜绝连续过密
    invert_l0: bool = False            # 是否反转 L0 上下方向
    use_tcn: bool = True               # 存在 tcn_calibrator.onnx 时是否启用学习型校准头
    tcn_blend: float = 0.65            # TCN 残差融合强度 0..1
    axis_gains: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_preset(cls, preset: str = "dance", **overrides) -> "BakeParams":
        p = (preset or "dance").lower().strip()
        if p == "ride":
            base = cls(preset="ride", sensitivity=1.05, secondary_gain=0.85, low_hz=0.28, high_hz=4.8, beat_snap=0.20)
        elif p == "pov":
            base = cls(preset="pov", sensitivity=1.0, secondary_gain=0.65, low_hz=0.30, high_hz=4.4, beat_snap=0.15)
        elif p == "gentle":
            base = cls(preset="gentle", sensitivity=0.80, secondary_gain=0.50, low_hz=0.22, high_hz=3.0, beat_snap=0.0, max_speed=250.0)
        else:
            base = cls(preset="dance", sensitivity=1.0, secondary_gain=0.75, low_hz=0.35, high_hz=5.0, beat_snap=0.45)
        for k, v in overrides.items():
            if v is not None and hasattr(base, k):
                if k == "axes":
                    setattr(base, k, tuple(str(x).upper() for x in v))
                else:
                    setattr(base, k, v)
        return base


def _extract_keypoint_velocities(
    keypoints: np.ndarray,
    bboxes: np.ndarray,
    track_conf: np.ndarray,
    shot_bounds: np.ndarray,
) -> dict[str, np.ndarray]:
    """从 17 关键点提取局部骨盆/躯干参考系下的 6 维运动速度与关键点置信度。"""
    n = len(track_conf)
    kp_vy = np.zeros(n, dtype=np.float32)
    kp_vx = np.zeros(n, dtype=np.float32)
    kp_scale_v = np.zeros(n, dtype=np.float32)
    kp_roll_v = np.zeros(n, dtype=np.float32)
    kp_pitch_v = np.zeros(n, dtype=np.float32)
    kp_twist_v = np.zeros(n, dtype=np.float32)
    kp_conf = np.zeros(n, dtype=np.float32)

    if n < 2 or keypoints.ndim != 3:
        return {
            "vy": kp_vy, "vx": kp_vx, "surge": kp_scale_v,
            "roll": kp_roll_v, "pitch": kp_pitch_v, "twist": kp_twist_v,
            "conf": kp_conf,
        }

    lh, rh = keypoints[:, KP_L_HIP], keypoints[:, KP_R_HIP]
    ls, rs = keypoints[:, KP_L_SHOULDER], keypoints[:, KP_R_SHOULDER]

    hip_ok = (track_conf >= 0.25) & (lh[:, 2] >= 0.28) & (rh[:, 2] >= 0.28)
    sh_ok = hip_ok & (ls[:, 2] >= 0.25) & (rs[:, 2] >= 0.25)

    hx = 0.5 * (lh[:, 0] + rh[:, 0])
    hy = 0.5 * (lh[:, 1] + rh[:, 1])
    sx = 0.5 * (ls[:, 0] + rs[:, 0])
    sy = 0.5 * (ls[:, 1] + rs[:, 1])

    hip_vec_x = rh[:, 0] - lh[:, 0]
    hip_vec_y = rh[:, 1] - lh[:, 1]
    hip_w = np.hypot(hip_vec_x, hip_vec_y)
    sh_w = np.hypot(rs[:, 0] - ls[:, 0], rs[:, 1] - ls[:, 1])
    torso_len = np.where(sh_ok, np.hypot(hx - sx, hy - sy), np.maximum(0.12, (bboxes[:, 3] - bboxes[:, 1]) * 0.36))
    ref_len = np.maximum(0.08, torso_len)

    # 侧倾角（双髋连线倾角）、扭转线索（双髋表观宽度/躯干长比例变化）、俯仰线索（躯干垂直投影比变化）
    roll_ang = np.arctan2(hip_vec_y, np.maximum(np.abs(hip_vec_x), 1e-3))
    twist_ratio = hip_w / ref_len
    pitch_ratio = (hy - sy) / ref_len
    box_scale = np.sqrt(np.maximum(1e-4, (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])))

    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        for t in range(s_i + 1, e_i + 1):
            if not (hip_ok[t] and hip_ok[t - 1]):
                continue
            rl = 0.5 * (ref_len[t] + ref_len[t - 1])
            c_h = float(min(lh[t, 2], rh[t, 2], lh[t - 1, 2], rh[t - 1, 2]))
            kp_conf[t] = c_h
            kp_vx[t] = float(hx[t] - hx[t - 1]) / rl
            kp_vy[t] = float(hy[t] - hy[t - 1]) / rl
            kp_roll_v[t] = float(roll_ang[t] - roll_ang[t - 1])
            kp_scale_v[t] = float(box_scale[t] - box_scale[t - 1]) / max(float(box_scale[t - 1]), 0.08)
            if sh_ok[t] and sh_ok[t - 1]:
                kp_twist_v[t] = float(twist_ratio[t] - twist_ratio[t - 1])
                kp_pitch_v[t] = float(pitch_ratio[t] - pitch_ratio[t - 1]) + 0.35 * float((sy[t] - sy[t - 1]) / rl)

    return {
        "vy": kp_vy, "vx": kp_vx, "surge": kp_scale_v,
        "roll": kp_roll_v, "pitch": kp_pitch_v, "twist": kp_twist_v,
        "conf": kp_conf,
    }


def _fuse_6dof_velocities(signals: dict, params: BakeParams) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """多源置信度加权融合（双向 LK 光流保高频细节 + 骨架局部几何解空间方向）+ 虚拟根部指向约束。"""
    flow_vx = np.asarray(signals["flow_vx"], dtype=np.float32)
    flow_vy = np.asarray(signals["flow_vy"], dtype=np.float32)
    flow_div = np.asarray(signals["flow_div"], dtype=np.float32)
    flow_curl = np.asarray(signals["flow_curl"], dtype=np.float32)
    flow_conf = np.asarray(signals["flow_conf"], dtype=np.float32)
    bboxes = np.asarray(signals["bboxes"], dtype=np.float32)
    kpts = np.asarray(signals["keypoints"], dtype=np.float32)
    track_conf = np.asarray(signals["track_conf"], dtype=np.float32)
    shot_bounds = np.asarray(signals["shot_bounds"], dtype=np.int32)

    # 先对关键点坐标做 5 帧低通平滑再求导，滤除单帧检测量化噪声，同时高频主位移 88% 采信亚像素双向 LK 光流
    kp = _extract_keypoint_velocities(kpts, bboxes, track_conf, shot_bounds)
    for k in ("vy", "vx", "surge", "roll", "pitch", "twist"):
        if len(kp[k]) >= 5:
            kp[k] = np.convolve(kp[k], np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32), mode="same")
    c_kp = kp["conf"]
    c_fl = flow_conf

    kp_bias = 0.08 if params.preset == "pov" else 0.14
    w_kp = kp_bias * c_kp
    w_fl = np.maximum(c_fl, 0.05)
    w_tot = np.maximum(w_kp + w_fl, 1e-4)

    # 画面向上移动 (vy < 0) -> L0 上升 (+)，画面向下坐落 (vy > 0) -> L0 下降 (-)
    vy_fused = (w_fl * flow_vy + w_kp * kp["vy"]) / w_tot
    vx_fused = (w_fl * flow_vx + w_kp * kp["vx"]) / w_tot

    v_l0 = vy_fused if params.invert_l0 else (-vy_fused)
    v_l2 = vx_fused
    # L1 (前后 Surge)：融合光流径向扩张散度与目标尺度推拉
    v_l1 = (0.70 * w_fl * flow_div + 0.30 * w_kp * kp["surge"]) / w_tot
    # R1 (侧倾 Roll)：融合骨盆连线倾角速度与光流旋度 + 横向摆动耦合（虚拟根部指向约束）
    v_r1 = (w_kp * kp["roll"] + 0.45 * w_fl * flow_curl) / w_tot + 0.28 * v_l2
    # R2 (俯仰 Pitch)：融合躯干俯仰与前后/上下指向耦合（虚拟根部指向约束）
    v_r2 = (w_kp * kp["pitch"] + 0.50 * w_fl * flow_div) / w_tot + 0.32 * v_l1 - 0.18 * v_l0
    # R0 (扭转 Twist)：融合髋宽透视变化与左右摆动/旋度正交分量
    v_r0 = (w_kp * kp["twist"] + 0.35 * w_fl * flow_curl) / w_tot + 0.22 * v_l2

    joint_conf = np.clip(np.maximum(c_fl, c_kp), 0.0, 1.0)
    return {
        "L0": v_l0.astype(np.float32),
        "L1": v_l1.astype(np.float32),
        "L2": v_l2.astype(np.float32),
        "R0": v_r0.astype(np.float32),
        "R1": v_r1.astype(np.float32),
        "R2": v_r2.astype(np.float32),
    }, joint_conf


def _bandpass_segment(x: np.ndarray, fps: float, low_hz: float, high_hz: float) -> np.ndarray:
    """单镜头内对速度积分后执行零相位巴特沃斯带通滤波，彻底消除积分漂移且保持 0 相位延迟。"""
    n = len(x)
    if n < 4:
        return np.zeros(n, dtype=np.float32)
    pos_raw = np.cumsum(x.astype(np.float64))
    pos_raw -= np.linspace(pos_raw[0], pos_raw[-1], n)

    nyq = 0.5 * fps
    lo = max(0.05, min(low_hz, nyq * 0.45)) / nyq
    hi = max(lo + 0.05, min(high_hz, nyq * 0.90)) / nyq
    b, a = signal.butter(2, [lo, hi], btype="bandpass")
    padlen = 3 * max(len(a), len(b))
    if n <= padlen + 2:
        # 极短镜头退化为高斯去趋势平滑
        k = max(3, min(n // 2 * 2 + 1, 7))
        win = np.hanning(k)
        win /= win.sum()
        sm = np.convolve(pos_raw, win, mode="same")
        return (sm - np.mean(sm)).astype(np.float32)
    return signal.filtfilt(b, a, pos_raw).astype(np.float32)


def _normalize_to_positions(
    wave: np.ndarray,
    conf: np.ndarray,
    shot_bounds: np.ndarray,
    fps: float,
    gain: float,
    l0_activity: np.ndarray | None = None,
) -> np.ndarray:
    """滑动包络自适应归一化到 [0, 100]，保留强弱层次并在静止段平滑归中 50。"""
    n = len(wave)
    if n == 0:
        return np.full(0, 50.0, dtype=np.float32)

    # 计算局部 RMS 能量包络（约 1.8 秒高斯窗）
    win_rms = max(7, int(round(1.8 * fps)) | 1)
    t_g = np.linspace(-2.0, 2.0, win_rms)
    kern = np.exp(-0.5 * t_g * t_g)
    kern /= kern.sum()
    local_rms = np.sqrt(np.convolve(wave * wave, kern, mode="same") + 1e-10)

    # 全片参考噪声底与活跃参考分位数
    active_vals = local_rms[conf >= 0.15] if np.any(conf >= 0.15) else local_rms
    if active_vals.size == 0 or float(np.max(active_vals)) < 1e-6:
        return np.full(n, 50.0, dtype=np.float32)

    p75 = float(np.percentile(active_vals, 75))
    p20 = float(np.percentile(active_vals, 20))
    noise_floor = max(1e-5, min(p20 * 0.65, p75 * 0.18))

    # 12 秒滑动参考包络：既能适应整首视频不同段落，又保留段落内的轻重强弱对比
    ref_half = max(15, int(round(6.0 * fps)))
    stride = max(1, int(round(0.5 * fps)))
    sample_idx = np.arange(0, n, stride)
    ref_samples = np.empty(len(sample_idx), dtype=np.float32)
    for k, center in enumerate(sample_idx):
        lo = max(0, int(center) - ref_half)
        hi = min(n, int(center) + ref_half)
        ref_samples[k] = max(float(np.percentile(local_rms[lo:hi], 82)), p75 * 0.45, 1e-5)
    ref_env = np.interp(np.arange(n), sample_idx, ref_samples).astype(np.float32)

    # 活跃门控：低于底噪的静止段平滑回中 50，不把微弱底噪放大成满行程
    act = np.clip((local_rms - noise_floor) / np.maximum(0.35 * ref_env, 1e-5), 0.0, 1.0)
    if l0_activity is not None:
        # 副轴受主轴活跃度门控：主轴静止时副轴同步衰减回中
        act = act * np.clip(0.25 + 0.85 * l0_activity, 0.0, 1.0)

    # 镜头首尾 4 帧柔和包络过渡，确保切镜边界 100% 平滑无瞬移
    edge_taper = np.ones(n, dtype=np.float32)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        m = min(4, (e_i - s_i + 1) // 3)
        for k in range(m):
            w_e = (k + 1) / float(m + 1)
            edge_taper[s_i + k] *= w_e
            edge_taper[e_i - k] *= w_e

    scaled = (wave / (1.58 * ref_env)) * (44.0 * float(gain)) * act * edge_taper
    pos = np.clip(50.0 + scaled, 2.0, 98.0)
    return pos.astype(np.float32), act.astype(np.float32)


def _douglas_peucker(pts: list[tuple[int, float]], epsilon: float) -> list[tuple[int, float]]:
    """按位置误差容差精简共线冗余采样点（NumPy 向量化距离计算），保留真实变速拐点。"""
    n = len(pts)
    if n <= 2 or epsilon <= 0:
        return pts

    t_arr = np.fromiter((p[0] for p in pts), dtype=np.float64, count=n)
    p_arr = np.fromiter((p[1] for p in pts), dtype=np.float64, count=n)
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]

    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        t0 = t_arr[i0]
        p0 = p_arr[i0]
        dt = max(1.0, t_arr[i1] - t0)
        slope = (p_arr[i1] - p0) / dt
        errs = np.abs(p_arr[i0 + 1:i1] - (p0 + slope * (t_arr[i0 + 1:i1] - t0)))
        rel = int(np.argmax(errs))
        if float(errs[rel]) > epsilon:
            max_idx = i0 + 1 + rel
            keep[max_idx] = True
            stack.append((i0, max_idx))
            stack.append((max_idx, i1))

    return [pts[i] for i in np.flatnonzero(keep)]


def _clip0100(v: float) -> int:
    iv = int(round(v))
    return 0 if iv < 0 else (100 if iv > 100 else iv)


def _extract_keyframes(
    pos: np.ndarray,
    times_ms: np.ndarray,
    min_prominence: float,
    dp_epsilon: float,
    min_dt_ms: int,
) -> list[list[int]]:
    """从连续 30Hz 位置曲线提取波峰/波谷关键帧 + 拐点精简。"""
    n = len(pos)
    if n == 0:
        return []
    if n == 1:
        return [[int(round(float(times_ms[0]))), _clip0100(float(pos[0]))]]

    # 1) 提取全部显著局部极值点 + 起止锚点
    t_ints = np.rint(times_ms).astype(np.int64).tolist()
    p_floats = np.asarray(pos, dtype=np.float64).tolist()
    dense = list(zip(t_ints, p_floats))
    simplified = _douglas_peucker(dense, epsilon=max(0.8, dp_epsilon))

    # 2) 过滤振幅过小的微颤往复，并强制最小时间间距 min_dt_ms
    prom_thr = max(1.5, min_prominence * 0.40)
    cleaned: list[list[int]] = [[simplified[0][0], _clip0100(simplified[0][1])]]
    last_idx = len(simplified) - 1
    for idx in range(1, len(simplified)):
        t, p = simplified[idx]
        p_i = _clip0100(p)
        prev_t, prev_p = cleaned[-1]
        dt = t - prev_t
        if dt < min_dt_ms:
            if len(cleaned) >= 2:
                prev2_p = cleaned[-2][1]
                going_up = prev_p >= prev2_p
                if (going_up and p_i > prev_p) or (not going_up and p_i < prev_p):
                    cleaned[-1] = [t, p_i]
            continue
        if idx < last_idx and abs(p_i - prev_p) < prom_thr and dt < 450:
            continue
        cleaned.append([t, p_i])

    # 确保收尾锚点存在
    end_t, end_p = dense[-1][0], _clip0100(dense[-1][1])
    if end_t - cleaned[-1][0] >= min_dt_ms:
        cleaned.append([end_t, end_p])
    return cleaned


def _snap_to_beats(
    actions: list[list[int]],
    beats_ms: np.ndarray,
    snap_strength: float,
    window_ms: int,
    min_dt_ms: int,
) -> list[list[int]]:
    """将主轴波峰/波谷轻微相位吸附到最近的打击乐强拍（保持严格递增与最小点距）。"""
    if snap_strength <= 0.01 or beats_ms is None or len(beats_ms) == 0 or len(actions) < 3:
        return actions
    alpha = float(np.clip(snap_strength, 0.0, 1.0))
    beats = np.sort(np.asarray(beats_ms, dtype=np.float64))
    out = [list(a) for a in actions]

    for i in range(1, len(out) - 1):
        p_prev, p_cur, p_next = out[i - 1][1], out[i][1], out[i + 1][1]
        is_extremum = (p_cur > p_prev and p_cur >= p_next) or (p_cur < p_prev and p_cur <= p_next)
        if not is_extremum:
            continue
        t = float(out[i][0])
        idx = int(np.searchsorted(beats, t))
        cand_beats = []
        if idx < len(beats):
            cand_beats.append(beats[idx])
        if idx > 0:
            cand_beats.append(beats[idx - 1])
        nearest = min(cand_beats, key=lambda b: abs(b - t))
        if abs(nearest - t) <= window_ms:
            snapped = int(round((1.0 - alpha) * t + alpha * nearest))
            lo_bound = out[i - 1][0] + min_dt_ms
            hi_bound = out[i + 1][0] - min_dt_ms
            if lo_bound <= snapped <= hi_bound:
                out[i][0] = snapped
    return out


def _enforce_physical_safety(actions: list[list[int]], max_speed: float, min_dt_ms: int) -> list[list[int]]:
    """硬物理安全兜底（与 Funscript Doctor 100% 对齐）：
    1) 严格时间递增且相邻间距 >= min_dt_ms（消除所有连续过密段）；
    2) 前向 + 后向双向斜率包络投影，确保任意相邻点速度 <= max_speed pos/s。
    """
    if len(actions) < 2:
        return actions

    # 1) 最小时间间距清洗
    filtered: list[list[int]] = [[max(0, int(actions[0][0])), _clip0100(float(actions[0][1]))]]
    for raw_t, raw_p in actions[1:]:
        t = int(raw_t)
        p = _clip0100(float(raw_p))
        if t - filtered[-1][0] < min_dt_ms:
            continue
        filtered.append([t, p])

    if len(filtered) < 2:
        return filtered

    # 2) 双向浮点斜率限幅（避免单向削峰把整条波峰推歪，整数化前留 0.6 pos 余量防取整超速）
    eff_speed = max(50.0, float(max_speed) - 1.5)
    ts = [pt[0] for pt in filtered]
    ps = [float(pt[1]) for pt in filtered]
    m_len = len(ps)

    # 前向限速 + 后向限速取平均中心化，再做一次严格前向硬夹紧
    fwd = list(ps)
    for i in range(1, m_len):
        max_dp = eff_speed * ((ts[i] - ts[i - 1]) / 1000.0)
        diff = fwd[i] - fwd[i - 1]
        if abs(diff) > max_dp:
            fwd[i] = fwd[i - 1] + math.copysign(max_dp, diff)

    bwd = list(ps)
    for i in range(m_len - 2, -1, -1):
        max_dp = eff_speed * ((ts[i + 1] - ts[i]) / 1000.0)
        diff = bwd[i] - bwd[i + 1]
        if abs(diff) > max_dp:
            bwd[i] = bwd[i + 1] + math.copysign(max_dp, diff)

    spd_f = float(max_speed)
    out_ints = [_clip0100(0.5 * (fwd[0] + bwd[0]))]
    for i in range(1, m_len):
        dt_sec = (ts[i] - ts[i - 1]) / 1000.0
        # 严格保证取整后整数步长 abs(p_i - p_{i-1}) / dt_sec <= max_speed
        max_int_dp = int(math.floor(spd_f * dt_sec + 1e-6))
        target_p = _clip0100(0.5 * (fwd[i] + bwd[i]))
        prev_p = out_ints[-1]
        if abs(target_p - prev_p) > max_int_dp:
            target_p = prev_p + (max_int_dp if target_p > prev_p else -max_int_dp)
        out_ints.append(0 if target_p < 0 else (100 if target_p > 100 else target_p))

    return [[t, p] for t, p in zip(ts, out_ints)]


def compute_base_positions(
    signals: dict,
    params: BakeParams | None = None,
) -> tuple[dict[str, np.ndarray], set[str]]:
    """计算物理融合基线在 30Hz 连续网格上的六轴位置曲线（0..100）。"""
    if params is None:
        params = BakeParams()
    times_ms = np.asarray(signals["frame_times_ms"], dtype=np.float64)
    fps = float(np.atleast_1d(signals.get("fps", 30.0))[0])
    shot_bounds = np.asarray(signals["shot_bounds"], dtype=np.int32)

    vels, joint_conf = root_solver.solve_6dof_velocities(
        signals, preset=params.preset, invert_l0=params.invert_l0
    )
    wanted = {ax.upper() for ax in params.axes if ax.upper() in STD_AXES}
    if not wanted:
        wanted = {"L0"}

    l0_wave = np.zeros(len(times_ms), dtype=np.float32)
    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        l0_wave[s_i:e_i + 1] = _bandpass_segment(vels["L0"][s_i:e_i + 1], fps, params.low_hz, params.high_hz)

    l0_gain = float(params.sensitivity) * float(params.axis_gains.get("L0", 1.0))
    l0_pos, l0_act = _normalize_to_positions(l0_wave, joint_conf, shot_bounds, fps, gain=l0_gain)

    pos_30hz: dict[str, np.ndarray] = {"L0": l0_pos}
    sec_default_scale = {"L1": 0.62, "L2": 0.55, "R0": 0.58, "R1": 0.65, "R2": 0.68}
    for ax in ("L1", "L2", "R0", "R1", "R2"):
        if ax not in wanted:
            continue
        ax_gain = (
            float(params.sensitivity)
            * float(params.secondary_gain)
            * sec_default_scale[ax]
            * float(params.axis_gains.get(ax, 1.0))
        )
        if ax_gain <= 0.02:
            continue
        wave = np.zeros(len(times_ms), dtype=np.float32)
        sec_high = min(params.high_hz, 3.8)
        for s, e in shot_bounds:
            s_i, e_i = int(s), int(e)
            wave[s_i:e_i + 1] = _bandpass_segment(vels[ax][s_i:e_i + 1], fps, params.low_hz, sec_high)
        pos_ax, _ = _normalize_to_positions(
            wave, joint_conf, shot_bounds, fps, gain=ax_gain, l0_activity=l0_act
        )
        pos_30hz[ax] = pos_ax
    return pos_30hz, wanted


def bake_signals(signals: dict, params: BakeParams | None = None) -> dict[str, list[list[int]]]:
    """从内存或 .signals.npz 信号字典在毫秒级烘焙出目标多轴 Funscript 关键帧。"""
    if params is None:
        params = BakeParams()

    times_ms = np.asarray(signals["frame_times_ms"], dtype=np.float64)
    shot_bounds = np.asarray(signals["shot_bounds"], dtype=np.int32)
    beats_ms = np.asarray(signals.get("beats_ms", []), dtype=np.float32)

    if len(times_ms) < 2:
        return {}

    # 1) 在 30Hz 连续网格上计算物理融合基线位置曲线
    pos_30hz, wanted = compute_base_positions(signals, params)

    # 1.5) 若存在本地蒸馏的 TCN 校准头 ONNX，则执行分段残差校准
    if params.use_tcn and params.tcn_blend > 0.01:
        pos_30hz = calibrator.apply_tcn_calibration(
            signals, pos_30hz, shot_bounds, blend=params.tcn_blend
        )

    # 2) 施加虚拟根部指向锥与 OSR6 六连杆顶底极值包络约束
    pos_30hz = root_solver.apply_virtual_root_workspace_cone(pos_30hz)

    # 3) 提取关键帧 + 节拍吸附 + 硬物理安全限速
    tracks_out: dict[str, list[list[int]]] = {}
    if "L0" in wanted:
        acts_l0 = _extract_keyframes(
            pos_30hz["L0"], times_ms,
            min_prominence=params.min_prominence,
            dp_epsilon=params.dp_epsilon,
            min_dt_ms=params.min_dt_ms,
        )
        acts_l0 = _snap_to_beats(
            acts_l0, beats_ms,
            snap_strength=params.beat_snap,
            window_ms=params.beat_window_ms,
            min_dt_ms=params.min_dt_ms,
        )
        tracks_out["L0"] = _enforce_physical_safety(acts_l0, max_speed=params.max_speed, min_dt_ms=params.min_dt_ms)

    for ax in ("L1", "L2", "R0", "R1", "R2"):
        if ax not in pos_30hz:
            continue
        acts_ax = _extract_keyframes(
            pos_30hz[ax], times_ms,
            min_prominence=max(3.5, params.min_prominence * 0.75),
            dp_epsilon=max(2.0, params.dp_epsilon * 1.15),
            min_dt_ms=max(params.min_dt_ms, 55),
        )
        sec_speed = min(params.max_speed, 320.0)
        tracks_out[ax] = _enforce_physical_safety(acts_ax, max_speed=sec_speed, min_dt_ms=max(params.min_dt_ms, 55))

    return tracks_out


def load_cached_signals(npz_path: str | Path) -> dict:
    with np.load(str(npz_path), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
