"""阶段二/三（3D 骨盆局部坐标系）：主目标裁剪 3D Pose 提取 + SMPL 风格骨盆正交基与关节运动学。

核心设计：
  1. 利用 YOLO-Pose + ByteTrack 锁定的主目标框裁剪单人高分辨率 ROI 送入 MediaPipe 3D Pose Landmarker，
     彻底规避多人同屏（如背景舞者、男女双人、镜面反射）对 3D 骨架的干扰。
  2. 构建以骨盆中心为原点的三维局部正交坐标系 (e_x 左右髋轴, e_y 脊柱纵轴, e_z 骨盆前后法向)：
     - 解算真实三维骨盆偏航角 Yaw(R0)、侧倾角 Roll(R1)、躯干俯仰角 Pitch(R2) 及前后深度分量(L1)；
     - 解算 100% 相机无关的「髋-膝屈伸驱动速度 leg_drive」，解决 VAM 镜头绑定骨盆跟随运镜时屏幕位移被抵消的难题；
     - 输出躯干主轴在 2D 屏幕上的投影单位向量 spine_2d_dir，供双向 LK 光流沿真实身体轴向投影（解决斜躺/侧倾 35°+ 视角）。
"""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from .. import config, pose
from .shot_detect import ShotSegment

# MediaPipe 33 关键点索引
MP_L_SHOULDER = 11
MP_R_SHOULDER = 12
MP_L_HIP = 23
MP_R_HIP = 24
MP_L_KNEE = 25
MP_R_KNEE = 26
MP_L_ANKLE = 27
MP_R_ANKLE = 28


def _close_landmarker_async(lm) -> None:
    def _close():
        try:
            lm.close()
        except Exception:
            pass

    threading.Thread(target=_close, daemon=True).start()


def _find_pose_task_model() -> Path | None:
    cfg = config.AppConfig()
    # 优先使用 full / heavy 保证 3D 深度与旋转稳定性，其次 lite
    for prefer in ("full", "heavy", "lite"):
        cfg.pose.model = prefer
        try:
            p = cfg.pose.model_file()
            if p.is_file():
                return p
        except Exception:
            continue
    return None


def _crop_subject_rgb(frame_rgb: np.ndarray, bbox: np.ndarray, pad_ratio: float = 0.18, out_size: int = 256) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """按归一化主目标框外扩裁剪单人区域并等比填充为正方形（消除 MediaPipe 非方形 ROI 警告并提速）。"""
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    bw, bh = max(0.12, x2 - x1), max(0.16, y2 - y1)
    cx1 = max(0.0, x1 - pad_ratio * bw)
    cy1 = max(0.0, y1 - pad_ratio * bh)
    cx2 = min(1.0, x2 + pad_ratio * bw)
    cy2 = min(1.0, y2 + pad_ratio * bh)

    px1 = max(0, min(w - 16, int(round(cx1 * w))))
    py1 = max(0, min(h - 16, int(round(cy1 * h))))
    px2 = max(px1 + 16, min(w, int(round(cx2 * w))))
    py2 = max(py1 + 16, min(h, int(round(cy2 * h))))
    crop = frame_rgb[py1:py2, px1:px2]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    scale = min(1.0, float(out_size) / float(side))
    nw, nh = max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))
    sq_side = max(nw, nh)
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else crop
    canvas = np.zeros((sq_side, sq_side, 3), dtype=np.uint8)
    ox = (sq_side - nw) // 2
    oy = (sq_side - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas, (px1 / float(w), py1 / float(h), (px2 - px1) / float(w), (py2 - py1) / float(h))


def _safe_norm(v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def _smooth_1d_per_shot(arr: np.ndarray, shots: list[ShotSegment], win: int = 5) -> np.ndarray:
    if len(arr) < win or win < 3:
        return arr.copy()
    out = arr.copy()
    t = np.linspace(-1.5, 1.5, win)
    kern = np.exp(-0.5 * t * t).astype(np.float32)
    kern /= kern.sum()
    pad = win // 2
    for seg in shots:
        s, e = seg.start_frame, seg.end_frame
        if e - s + 1 >= win:
            sl = arr[s:e + 1]
            padded = np.pad(sl, (pad, pad), mode="edge")
            out[s:e + 1] = np.convolve(padded, kern, mode="valid")
    return out


def extract_3d_pelvis_kinematics(
    frames_rgb: list[np.ndarray],
    shots: list[ShotSegment],
    bboxes: np.ndarray,
    keypoints_2d: np.ndarray,
    track_conf: np.ndarray,
    fps: float = 30.0,
    stride: int = 3,
    enable_3d: bool = True,
    progress_cb=None,
) -> dict:
    """在主目标裁剪框上运行 15Hz 3D 姿态估计并插值到 30Hz，解算骨盆三维局部坐标系运动学信号。"""
    n = len(frames_rgb)
    empty = {
        "pose3d_conf": np.zeros(n, dtype=np.float32),
        "spine_dir_2d": np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (n, 1)),
        "pelvis_facing_z": np.ones(n, dtype=np.float32),
        "leg_drive_v": np.zeros(n, dtype=np.float32),
        "yaw_v_3d": np.zeros(n, dtype=np.float32),
        "roll_v_3d": np.zeros(n, dtype=np.float32),
        "pitch_v_3d": np.zeros(n, dtype=np.float32),
        "surge_v_3d": np.zeros(n, dtype=np.float32),
        "backend": "2d_geometry_only",
    }
    if n < 3:
        return empty

    # 先从已有 2D COCO 关键点计算基础躯干 2D 轴向与腿部屈伸（作为 3D 置信度低时的无缝兜底）
    from .tracker import KP_L_HIP, KP_L_KNEE, KP_L_SHOULDER, KP_R_HIP, KP_R_KNEE, KP_R_SHOULDER

    lh2, rh2 = keypoints_2d[:, KP_L_HIP], keypoints_2d[:, KP_R_HIP]
    ls2, rs2 = keypoints_2d[:, KP_L_SHOULDER], keypoints_2d[:, KP_R_SHOULDER]
    lk2, rk2 = keypoints_2d[:, KP_L_KNEE], keypoints_2d[:, KP_R_KNEE]

    sh_hip_ok = (track_conf >= 0.22) & (lh2[:, 2] >= 0.25) & (rh2[:, 2] >= 0.25) & (ls2[:, 2] >= 0.25) & (rs2[:, 2] >= 0.25)
    tx = 0.5 * (lh2[:, 0] + rh2[:, 0]) - 0.5 * (ls2[:, 0] + rs2[:, 0])
    ty = 0.5 * (lh2[:, 1] + rh2[:, 1]) - 0.5 * (ls2[:, 1] + rs2[:, 1])
    tn = np.hypot(tx, ty)
    valid_dir = sh_hip_ok & (tn >= 0.04)
    spine_2d = np.zeros((n, 2), dtype=np.float32)
    spine_2d[:, 0] = np.where(valid_dir, tx / np.maximum(tn, 1e-4), 0.0)
    spine_2d[:, 1] = np.where(valid_dir, ty / np.maximum(tn, 1e-4), 1.0)
    spine_2d[:, 0] = _smooth_1d_per_shot(spine_2d[:, 0], shots, win=15)
    spine_2d[:, 1] = _smooth_1d_per_shot(spine_2d[:, 1], shots, win=15)
    spine_2d = _safe_norm(spine_2d)

    model_file = _find_pose_task_model() if enable_3d else None
    if model_file is None:
        empty["spine_dir_2d"] = spine_2d
        return empty

    import mediapipe as mp

    world_3d = np.zeros((n, 33, 3), dtype=np.float32)
    vis_3d = np.zeros((n, 33), dtype=np.float32)
    p3d_conf = np.zeros(n, dtype=np.float32)

    eff_stride = max(1, int(stride))
    lm = pose.create_landmarker(
        model_file,
        num_poses=1,
        min_detection_confidence=0.35,
        min_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    ts_ms = 0
    step_ts = max(16, int(round(1000.0 * eff_stride / fps)))
    sampled_idx: list[int] = []

    try:
        for fi in range(0, n, eff_stride):
            sampled_idx.append(fi)
            if track_conf[fi] < 0.15:
                ts_ms += step_ts
                continue
            crop_rgb, _ = _crop_subject_rgb(frames_rgb[fi], bboxes[fi], pad_ratio=0.18)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
            ts_ms += step_ts
            res = lm.detect_for_video(mp_img, ts_ms)
            if res.pose_world_landmarks and res.pose_landmarks:
                w_lms = res.pose_world_landmarks[0]
                n_lms = res.pose_landmarks[0]
                for k in range(min(33, len(w_lms))):
                    world_3d[fi, k] = (w_lms[k].x, w_lms[k].y, w_lms[k].z)
                    vis_3d[fi, k] = float(getattr(n_lms[k], "visibility", 0.0) or 0.0)
                # 核心躯干四点（双肩 + 双髋）平均可见度作为 3D 姿态置信度
                core_v = float(np.mean(vis_3d[fi, [MP_L_SHOULDER, MP_R_SHOULDER, MP_L_HIP, MP_R_HIP]]))
                p3d_conf[fi] = core_v
            if progress_cb and (len(sampled_idx) % 45 == 0):
                progress_cb(fi + 1, n)
    finally:
        _close_landmarker_async(lm)

    # 在每个镜头内把 stride=2 采样帧线性插值到完整 30Hz 序列
    if eff_stride > 1:
        for seg in shots:
            s, e = seg.start_frame, seg.end_frame
            s_valid = [i for i in sampled_idx if s <= i <= e and p3d_conf[i] > 0.20]
            if len(s_valid) < 2:
                continue
            for idx_k in range(len(s_valid) - 1):
                a, b = s_valid[idx_k], s_valid[idx_k + 1]
                if 1 < b - a <= eff_stride * 3:
                    for m in range(a + 1, b):
                        alpha = (m - a) / float(b - a)
                        world_3d[m] = (1.0 - alpha) * world_3d[a] + alpha * world_3d[b]
                        vis_3d[m] = (1.0 - alpha) * vis_3d[a] + alpha * vis_3d[b]
                        p3d_conf[m] = min(p3d_conf[a], p3d_conf[b])

    # 解算 SMPL 风格骨盆局部坐标系：
    # MediaPipe World 坐标系：原点在双髋中心，+X 向画面右，+Y 向下，+Z 朝远离/靠近相机
    p_lh = world_3d[:, MP_L_HIP]
    p_rh = world_3d[:, MP_R_HIP]
    p_ls = world_3d[:, MP_L_SHOULDER]
    p_rs = world_3d[:, MP_R_SHOULDER]
    p_lk = world_3d[:, MP_L_KNEE]
    p_rk = world_3d[:, MP_R_KNEE]

    hip_mid = 0.5 * (p_lh + p_rh)
    sh_mid = 0.5 * (p_ls + p_rs)
    knee_mid = 0.5 * (p_lk + p_rk)

    # e_x: 右髋 -> 左髋；u_up: 骨盆 -> 肩中心（MediaPipe +Y 向下，因此向上为 sh_mid - hip_mid 且 y 为负）
    v_lat = p_lh - p_rh
    v_up = sh_mid - hip_mid
    e_x = _safe_norm(v_lat)
    u_up = _safe_norm(v_up)
    # e_z: 骨盆正前方朝向法向量 = e_x × u_up
    e_z = _safe_norm(np.cross(e_x, u_up))

    # 1) 骨盆正背朝向符号（e_z[:, 2] < 0 通常面向镜头，> 0 背对镜头/后入视角；低通平滑防跳变）
    facing_z = _smooth_1d_per_shot(-e_z[:, 2], shots, win=15)

    # 2) 三维欧拉角序列（弧度）并平滑后求角速度：
    #    - Yaw (扭转 R0): 左右髋向量在水平面 (X-Z) 的旋转角
    #    - Roll (侧倾 R1): 左右髋向量在画面平面 (X-Y) 的倾斜角
    #    - Pitch (俯仰 R2): 脊柱向量 u_up 在矢状面 (Z vs 竖直长度) 的前倾后仰角
    yaw_ang = np.unwrap(np.arctan2(v_lat[:, 2], np.where(np.abs(v_lat[:, 0]) < 1e-4, 1e-4, v_lat[:, 0])))
    roll_ang = np.arctan2(v_lat[:, 1], np.maximum(np.abs(v_lat[:, 0]), 1e-3))
    pitch_ang = np.arctan2(v_up[:, 2], np.maximum(np.hypot(v_up[:, 0], v_up[:, 1]), 1e-3))

    # 3) 相机无关的 3D 腿-髋蹲起屈伸量（双膝相对骨盆沿脊柱轴 u_up 的投影距离！）
    #    当舞者向上弹起（腿伸直）时，双膝远离胸口/骨盆下探，沿 u_up 投影变负 -> -proj 与 L0 上升严格同相！
    hip_to_knee = knee_mid - hip_mid
    leg_ext_3d = -np.sum(hip_to_knee * u_up, axis=1)
    # 融合 2D 膝-髋与躯干表观比例作为补充
    knee2_ok = (lk2[:, 2] > 0.25) & (rk2[:, 2] > 0.25) & sh_hip_ok
    leg_ext_2d = np.where(
        knee2_ok,
        (0.5 * (lk2[:, 1] + rk2[:, 1]) - 0.5 * (lh2[:, 1] + rh2[:, 1])) / np.maximum(tn, 0.08),
        0.0,
    )

    yaw_s = _smooth_1d_per_shot(yaw_ang.astype(np.float32), shots, win=7)
    roll_s = _smooth_1d_per_shot(roll_ang.astype(np.float32), shots, win=7)
    pitch_s = _smooth_1d_per_shot(pitch_ang.astype(np.float32), shots, win=7)
    leg3_s = _smooth_1d_per_shot(leg_ext_3d.astype(np.float32), shots, win=5)
    leg2_s = _smooth_1d_per_shot(leg_ext_2d.astype(np.float32), shots, win=5)
    ez_s = _smooth_1d_per_shot(e_z[:, 2].astype(np.float32), shots, win=7)

    yaw_v = np.zeros(n, dtype=np.float32)
    roll_v = np.zeros(n, dtype=np.float32)
    pitch_v = np.zeros(n, dtype=np.float32)
    leg_v = np.zeros(n, dtype=np.float32)
    surge_v = np.zeros(n, dtype=np.float32)

    knee_vis = 0.5 * (vis_3d[:, MP_L_KNEE] + vis_3d[:, MP_R_KNEE])
    for seg in shots:
        s, e = seg.start_frame, seg.end_frame
        for t in range(s + 1, e + 1):
            c3 = min(float(p3d_conf[t]), float(p3d_conf[t - 1]))
            if c3 >= 0.25:
                yaw_v[t] = float(np.clip(yaw_s[t] - yaw_s[t - 1], -0.25, 0.25)) * c3
                roll_v[t] = float(np.clip(roll_s[t] - roll_s[t - 1], -0.20, 0.20)) * c3
                pitch_v[t] = float(np.clip(pitch_s[t] - pitch_s[t - 1], -0.20, 0.20)) * c3
                surge_v[t] = float(np.clip(-(ez_s[t] - ez_s[t - 1]), -0.15, 0.15)) * c3
                kv = min(float(knee_vis[t]), float(knee_vis[t - 1]))
                if kv >= 0.25:
                    leg_v[t] = float(np.clip((leg3_s[t] - leg3_s[t - 1]) * 1.8, -0.15, 0.15)) * kv
                elif knee2_ok[t] and knee2_ok[t - 1]:
                    leg_v[t] = float(np.clip((leg2_s[t] - leg2_s[t - 1]) * 0.6, -0.15, 0.15))

    return {
        "pose3d_conf": p3d_conf,
        "spine_dir_2d": spine_2d,
        "pelvis_facing_z": facing_z,
        "leg_drive_v": leg_v,
        "yaw_v_3d": yaw_v,
        "roll_v_3d": roll_v,
        "pitch_v_3d": pitch_v,
        "surge_v_3d": surge_v,
        "backend": f"mediapipe_3d_{model_file.stem}",
    }
