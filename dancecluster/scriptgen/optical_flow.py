"""阶段二（局部高频运动）：RANSAC 背景相机运动补偿 + OpenCV 双向 LK 光流（FB-Error 置信度加权）。

核心特性：
  1. 严格按 ShotSegment 分镜头重置，跨切镜绝不追踪。
  2. 背景相机抖动剔除：在排除所有人体框后的背景/画面边缘采样点上执行双向 LK + RANSAC 相似仿射拟合，
     从前景目标流中减去相机平移/推拉/微旋，解决手持晃动与 POV 镜头抖动。
  3. 前景核心区（优先锁定骨盆-下躯干 ROI，特写时自动退化至主目标核心框）密集网格 + 角点混合采样，
     前向+后向双向金字塔 LK 校验（FB-Error < 1.5px），天然过滤遮挡与跟丢点。
  4. 输出尺度归一化净运动信号：
     - flow_vy, flow_vx：垂直 / 水平净速度（主导 L0 / L2 高频细节）
     - flow_div：径向散度（画面扩张/收缩 -> L1 前后推进感，尤其 POV 极其关键）
     - flow_curl：局部旋度（顺/逆时针微旋 -> R1/R0 辅助）
     - flow_conf：有效内点置信度 [0, 1]
     - cam_motion：相机自身运动幅度（供诊断与抑制抖动）
"""

from __future__ import annotations

import cv2
import numpy as np

from .shot_detect import ShotSegment
from .tracker import KP_L_HIP, KP_L_SHOULDER, KP_R_HIP, KP_R_SHOULDER

_LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
)


def _bidirectional_lk(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    pts0: np.ndarray,
    fb_thresh: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """执行前向 + 后向 LK 光流，返回 (p0_valid, p1_valid, fb_err_valid)。"""
    if pts0 is None or len(pts0) == 0:
        z = np.zeros((0, 2), dtype=np.float32)
        return z, z, np.zeros(0, dtype=np.float32)

    p0_in = pts0.reshape(-1, 1, 2).astype(np.float32)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0_in, None, **_LK_PARAMS)
    if p1 is None or st1 is None:
        z = np.zeros((0, 2), dtype=np.float32)
        return z, z, np.zeros(0, dtype=np.float32)

    p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, **_LK_PARAMS)
    if p0_back is None or st2 is None:
        z = np.zeros((0, 2), dtype=np.float32)
        return z, z, np.zeros(0, dtype=np.float32)

    p0_xy = p0_in.reshape(-1, 2)
    p1_xy = p1.reshape(-1, 2)
    pb_xy = p0_back.reshape(-1, 2)
    fb_err = np.linalg.norm(p0_xy - pb_xy, axis=1)

    h, w = curr_gray.shape[:2]
    ok = (
        (st1.reshape(-1) == 1)
        & (st2.reshape(-1) == 1)
        & (fb_err <= fb_thresh)
        & (p1_xy[:, 0] >= 1)
        & (p1_xy[:, 0] < w - 1)
        & (p1_xy[:, 1] >= 1)
        & (p1_xy[:, 1] < h - 1)
    )
    return p0_xy[ok], p1_xy[ok], fb_err[ok]


def _estimate_background_affine(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    person_boxes: list[np.ndarray],
) -> tuple[np.ndarray | None, np.ndarray, float]:
    """在背景区域估计相机 2x3 仿射运动矩阵 M_bg（p1_bg ≈ p0 @ M[:2,:2].T + M[:,2]）。

    返回 (M_2x3 | None, fallback_shift_xy, cam_motion_norm)。
    """
    h, w = prev_gray.shape[:2]
    bg_mask = np.full((h, w), 255, dtype=np.uint8)
    for b in person_boxes:
        # 稍微外扩 5% 避免贴边衣服被当成背景
        x1 = max(0, int((b[0] - 0.05) * w))
        y1 = max(0, int((b[1] - 0.05) * h))
        x2 = min(w, int((b[2] + 0.05) * w))
        y2 = min(h, int((b[3] + 0.05) * h))
        bg_mask[y1:y2, x1:x2] = 0

    # 特写/POV 人物占满画面时，保底保留外圈 10% 边缘作为相机参考
    if np.count_nonzero(bg_mask) < int(0.12 * h * w):
        bg_mask.fill(0)
        bx, by = max(8, int(0.10 * w)), max(8, int(0.10 * h))
        bg_mask[:by, :] = 255
        bg_mask[h - by:, :] = 255
        bg_mask[:, :bx] = 255
        bg_mask[:, w - bx:] = 255

    corners = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=120, qualityLevel=0.015, minDistance=12, mask=bg_mask
    )
    if corners is None or len(corners) < 6:
        # 纹理极少时铺一层稀疏背景网格点
        ys, xs = np.where(bg_mask > 0)
        if len(xs) >= 16:
            step = max(1, len(xs) // 90)
            pts_init = np.stack([xs[::step], ys[::step]], axis=1).astype(np.float32)
        else:
            return None, np.zeros(2, dtype=np.float32), 0.0
    else:
        pts_init = corners.reshape(-1, 2)

    p0, p1, _ = _bidirectional_lk(prev_gray, curr_gray, pts_init, fb_thresh=1.2)
    if len(p0) < 5:
        return None, np.zeros(2, dtype=np.float32), 0.0

    disp = p1 - p0
    med_shift = np.median(disp, axis=0).astype(np.float32)
    cam_norm = float(np.linalg.norm(med_shift) / max(float(h), 1.0))

    if len(p0) >= 10:
        M, inliers = cv2.estimateAffinePartial2D(
            p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=200
        )
        if M is not None and inliers is not None and int(np.sum(inliers)) >= 6:
            # 防止病态缩放爆炸（正常相邻帧相机缩放应在 0.90 ~ 1.10 内）
            sc = float(np.hypot(M[0, 0], M[1, 0]))
            if 0.90 <= sc <= 1.10:
                return M.astype(np.float32), med_shift, cam_norm

    return None, med_shift, cam_norm


def _core_roi_pixels(
    bbox: np.ndarray,
    kpts: np.ndarray,
    track_conf: float,
    w: int,
    h: int,
) -> tuple[int, int, int, int, float]:
    """根据关键点与追踪框确定骨盆/核心运动 ROI 像素框 (x1, y1, x2, y2) 及归一化参考尺度 ref_scale。"""
    lh, rh = kpts[KP_L_HIP], kpts[KP_R_HIP]
    ls, rs = kpts[KP_L_SHOULDER], kpts[KP_R_SHOULDER]

    if track_conf >= 0.25 and lh[2] >= 0.30 and rh[2] >= 0.30:
        hx = 0.5 * (lh[0] + rh[0])
        hy = 0.5 * (lh[1] + rh[1])
        hip_w = float(np.hypot(lh[0] - rh[0], lh[1] - rh[1]))
        if ls[2] >= 0.25 and rs[2] >= 0.25:
            sx = 0.5 * (ls[0] + rs[0])
            sy = 0.5 * (ls[1] + rs[1])
            torso_len = float(np.hypot(hx - sx, hy - sy))
        else:
            torso_len = max(hip_w * 1.6, float(bbox[3] - bbox[1]) * 0.38)
        ref = max(0.10, torso_len, hip_w * 1.4)
        # 聚焦骨盆—大腿根生物力学主运动区（减少上半身静止胸肩像素对骨盆往复速度的稀释）
        rx = max(0.08, ref * 0.58)
        ry_up = max(0.06, ref * 0.34)
        ry_dn = max(0.08, ref * 0.64)
        nx1, ny1 = hx - rx, hy - ry_up
        nx2, ny2 = hx + rx, hy + ry_dn
        ref_px = ref * h
    else:
        # 关键点被遮挡或 POV 特写：取人体框中下部核心区（去掉头部 20% 与脚底 10%）
        bw = max(0.12, float(bbox[2] - bbox[0]))
        bh = max(0.15, float(bbox[3] - bbox[1]))
        nx1 = float(bbox[0]) + 0.12 * bw
        nx2 = float(bbox[2]) - 0.12 * bw
        ny1 = float(bbox[1]) + 0.20 * bh
        ny2 = float(bbox[3]) - 0.08 * bh
        ref_px = max(0.15 * h, 0.55 * bh * h)

    x1 = max(2, min(w - 10, int(round(nx1 * w))))
    y1 = max(2, min(h - 10, int(round(ny1 * h))))
    x2 = max(x1 + 8, min(w - 2, int(round(nx2 * w))))
    y2 = max(y1 + 8, min(h - 2, int(round(ny2 * h))))
    return x1, y1, x2, y2, max(24.0, float(ref_px))


def _build_smoothed_rois(
    bboxes: np.ndarray,
    keypoints: np.ndarray,
    track_conf: np.ndarray,
    shots: list[ShotSegment],
    w: int,
    h: int,
) -> np.ndarray:
    """按镜头计算并低通平滑核心采样框 (N, 5) -> [x1, y1, x2, y2, ref_px]。

    窗口中心以 ~0.6s 滑动平滑跟随人物慢速走位，避免跟随 2Hz 上下抖动造成采样窗自身跳变。
    """
    n = len(bboxes)
    raw = np.zeros((n, 5), dtype=np.float32)
    for t in range(n):
        x1, y1, x2, y2, ref_px = _core_roi_pixels(
            bboxes[t], keypoints[t], float(track_conf[t]), w, h
        )
        raw[t] = [x1, y1, x2, y2, ref_px]

    out = raw.copy()
    win = 17
    kern = np.ones(win, dtype=np.float32) / float(win)
    for seg in shots:
        s, e = seg.start_frame, seg.end_frame
        if e - s + 1 >= win:
            for col in range(5):
                padded = np.pad(raw[s:e + 1, col], (win // 2, win // 2), mode="edge")
                out[s:e + 1, col] = np.convolve(padded, kern, mode="valid")
    return out
def _sample_foreground_points(gray: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """在核心 ROI 内混合采样 10x10 均匀网格 + Shi-Tomasi 纹理角点，兼顾平滑皮肤与边缘纹理。"""
    xs = np.linspace(x1 + 2, x2 - 2, 10, dtype=np.float32)
    ys = np.linspace(y1 + 2, y2 - 2, 10, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=1)

    roi_mask = np.zeros_like(gray, dtype=np.uint8)
    roi_mask[y1:y2, x1:x2] = 255
    corners = cv2.goodFeaturesToTrack(
        gray, maxCorners=64, qualityLevel=0.01, minDistance=6, mask=roi_mask
    )
    if corners is not None and len(corners) > 0:
        return np.concatenate([grid_pts, corners.reshape(-1, 2).astype(np.float32)], axis=0)
    return grid_pts


def extract_bidirectional_flow(
    frames_gray: list[np.ndarray],
    shots: list[ShotSegment],
    bboxes: np.ndarray,
    keypoints: np.ndarray,
    track_conf: np.ndarray,
    all_person_boxes: list[list[np.ndarray]],
    progress_cb=None,
) -> dict:
    """按镜头分段并行提取去背景后的前景净双向 LK 光流信号（OpenCV C++ 算子释放 GIL，多线程约 4x 加速）。"""
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed

    n = len(frames_gray)
    flow_vx = np.zeros(n, dtype=np.float32)
    flow_vy = np.zeros(n, dtype=np.float32)
    flow_div = np.zeros(n, dtype=np.float32)
    flow_curl = np.zeros(n, dtype=np.float32)
    flow_conf = np.zeros(n, dtype=np.float32)
    cam_motion = np.zeros(n, dtype=np.float32)

    if n < 2:
        return {
            "flow_vx": flow_vx, "flow_vy": flow_vy,
            "flow_div": flow_div, "flow_curl": flow_curl,
            "flow_conf": flow_conf, "cam_motion": cam_motion,
        }

    h, w = frames_gray[0].shape[:2]
    rois = _build_smoothed_rois(bboxes, keypoints, track_conf, shots, w, h)

    # 收集所有不跨镜头边界的合法帧转移索引 t (代表 t-1 -> t)
    valid_ts: list[int] = []
    for seg in shots:
        if seg.end_frame > seg.start_frame:
            valid_ts.extend(range(seg.start_frame + 1, seg.end_frame + 1))

    if not valid_ts:
        return {
            "flow_vx": flow_vx, "flow_vy": flow_vy,
            "flow_div": flow_div, "flow_curl": flow_curl,
            "flow_conf": flow_conf, "cam_motion": cam_motion,
        }

    def _compute_batch(t_slice: list[int]) -> None:
        for t in t_slice:
            prev_g = frames_gray[t - 1]
            curr_g = frames_gray[t]

            p_boxes = list(all_person_boxes[t - 1]) if t - 1 < len(all_person_boxes) else []
            if not p_boxes and track_conf[t - 1] > 0.1:
                p_boxes = [bboxes[t - 1]]
            M_bg, shift_bg, cam_m = _estimate_background_affine(prev_g, curr_g, p_boxes)
            cam_motion[t] = cam_m

            rx1, ry1, rx2, ry2, ref_px = rois[t - 1]
            x1 = max(2, min(w - 10, int(round(rx1))))
            y1 = max(2, min(h - 10, int(round(ry1))))
            x2 = max(x1 + 8, min(w - 2, int(round(rx2))))
            y2 = max(y1 + 8, min(h - 2, int(round(ry2))))
            ref_px = float(max(24.0, ref_px))
            pts_init = _sample_foreground_points(prev_g, x1, y1, x2, y2)
            p0, p1, fb_err = _bidirectional_lk(prev_g, curr_g, pts_init, fb_thresh=1.6)
            if len(p0) < 6:
                continue

            if M_bg is not None:
                p1_bg = (p0 @ M_bg[:, :2].T) + M_bg[:, 2]
                v_net = p1 - p1_bg
            else:
                v_net = (p1 - p0) - shift_bg

            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            rx_half = max(8.0, 0.5 * (x2 - x1))
            ry_half = max(8.0, 0.5 * (y2 - y1))
            dist2 = ((p0[:, 0] - cx) / rx_half) ** 2 + ((p0[:, 1] - cy) / ry_half) ** 2
            weights = np.exp(-fb_err / 0.85) * np.exp(-0.45 * dist2)
            w_sum = float(np.sum(weights))
            if w_sum <= 1e-6:
                continue
            wn = weights / w_sum

            med_v = np.median(v_net, axis=0)
            dev = np.linalg.norm(v_net - med_v, axis=1)
            mad_v = float(np.median(dev)) + 0.5
            inlier = dev <= 3.5 * mad_v
            if np.count_nonzero(inlier) >= 5:
                p0 = p0[inlier]
                v_net = v_net[inlier]
                wn = weights[inlier] / float(np.sum(weights[inlier]))

            vx_norm = float(np.sum(wn * v_net[:, 0])) / ref_px
            vy_norm = float(np.sum(wn * v_net[:, 1])) / ref_px
            flow_vx[t] = vx_norm
            flow_vy[t] = vy_norm

            rel = (p0 - np.array([cx, cy], dtype=np.float32)) / ref_px
            r_norm2 = np.sum(rel * rel, axis=1)
            valid_r = r_norm2 >= 0.015
            if np.count_nonzero(valid_r) >= 6:
                rel_v = rel[valid_r]
                dv = (v_net[valid_r] / ref_px) - np.array([vx_norm, vy_norm], dtype=np.float32)
                rn = np.sqrt(r_norm2[valid_r])
                unit_r = rel_v / rn[:, None]
                wn_r = wn[valid_r] / max(float(np.sum(wn[valid_r])), 1e-6)
                radial = np.sum(dv * unit_r, axis=1)
                tangential = unit_r[:, 0] * dv[:, 1] - unit_r[:, 1] * dv[:, 0]
                flow_div[t] = float(np.sum(wn_r * radial))
                flow_curl[t] = float(np.sum(wn_r * tangential))

            inlier_ratio = min(1.0, len(p0) / max(float(len(pts_init)) * 0.55, 1.0))
            fb_qual = float(np.clip(1.0 - np.mean(fb_err) / 1.8, 0.0, 1.0))
            flow_conf[t] = float(np.clip(inlier_ratio * fb_qual, 0.0, 1.0))

    workers = min(8, max(1, (os.cpu_count() or 4) // 2))
    chunk_sz = max(90, len(valid_ts) // max(workers * 4, 1))
    chunks = [valid_ts[i:i + chunk_sz] for i in range(0, len(valid_ts), chunk_sz)]
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_compute_batch, ch): len(ch) for ch in chunks}
        for fut in as_completed(futs):
            fut.result()
            done_cnt += futs[fut]
            if progress_cb:
                progress_cb(min(n, done_cnt), n)

    return {
        "flow_vx": flow_vx,
        "flow_vy": flow_vy,
        "flow_div": flow_div,
        "flow_curl": flow_curl,
        "flow_conf": flow_conf,
        "cam_motion": cam_motion,
    }
