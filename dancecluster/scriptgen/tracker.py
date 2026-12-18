"""阶段二（目标追踪）：YOLO-Pose (ONNX CUDA) + ByteTrack 多目标追踪 + 主运动目标自动锁定。

严格在单个 ShotSegment 内独立追踪，绝不跨镜头关联 ID：
  - 支持 yolo11n-pose.onnx / yolov8n-pose.onnx（17 个 COCO 关键点：5/6 双肩、11/12 双髋、13/14 双膝）
  - ByteTrack 双阈值关联（高分框确立轨迹，低分框修补遮挡/运动模糊帧）
  - 主目标评分器：综合「出现时长覆盖率 × 画面中心权重 × 面积权重 × 骨盆运动能量」锁定真正的主体，
    抑制背景站桩配角或观众干扰；短时（≤10 帧）丢检自动线性插值。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import runtime
from .shot_detect import ShotSegment

# COCO 17 关键点索引
KP_NOSE = 0
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_HIP = 11
KP_R_HIP = 12
KP_L_KNEE = 13
KP_R_KNEE = 14


@dataclass
class Detection:
    bbox: np.ndarray      # [x1, y1, x2, y2] 归一化 0..1
    score: float
    kpts: np.ndarray      # shape (17, 3) -> [x_norm, y_norm, conf]


@dataclass
class _Track:
    track_id: int
    last_frame: int
    last_bbox: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    history: dict[int, Detection] = field(default_factory=dict)

    def predict(self, frame_idx: int) -> np.ndarray:
        dt = max(1, min(6, frame_idx - self.last_frame))
        pred = self.last_bbox + self.vel * float(dt)
        return pred

    def update(self, frame_idx: int, det: Detection) -> None:
        dt = max(1, frame_idx - self.last_frame)
        inst_vel = (det.bbox - self.last_bbox) / float(dt)
        self.vel = 0.6 * self.vel + 0.4 * inst_vel
        self.last_bbox = det.bbox.copy()
        self.last_frame = frame_idx
        self.history[frame_idx] = det


def find_yolo_pose_model() -> Path | None:
    mdir = runtime.models_dir()
    for name in ("yolo11n-pose.onnx", "yolov8n-pose.onnx", "yolo11s-pose.onnx", "yolov8s-pose.onnx"):
        p = mdir / name
        if p.is_file():
            return p
    return None


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """boxes_a: (M, 4), boxes_b: (N, 4) -> (M, N) IoU。"""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(1e-8, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(1e-8, (bx2 - bx1) * (by2 - by1))
    return (inter / np.maximum(1e-8, area_a + area_b - inter)).astype(np.float32)


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.50) -> list[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = _box_iou_matrix(boxes[i:i + 1], boxes[rest])[0]
        order = rest[ious <= iou_thresh]
    return keep


def _letterbox_rect(rgb: np.ndarray, target_h: int = 640, target_w: int = 640) -> tuple[np.ndarray, float, int, int]:
    h, w = rgb.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x = (target_w - nw) // 2
    pad_y = (target_h - nh) // 2
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def _decode_yolo_pose_single(
    pred_56xN: np.ndarray,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_thresh: float = 0.20,
) -> list[Detection]:
    """解析 Ultralytics YOLO-Pose 单帧输出 (56, 8400) -> list[Detection]。"""
    if pred_56xN.shape[0] != 56 and pred_56xN.shape[1] == 56:
        pred = pred_56xN
    else:
        pred = pred_56xN.T  # (8400, 56)

    scores = pred[:, 4]
    mask = scores >= conf_thresh
    if not np.any(mask):
        return []
    sub = pred[mask]
    sc = sub[:, 4]

    cx, cy, bw, bh = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
    x1 = (cx - 0.5 * bw - pad_x) / (scale * orig_w)
    y1 = (cy - 0.5 * bh - pad_y) / (scale * orig_h)
    x2 = (cx + 0.5 * bw - pad_x) / (scale * orig_w)
    y2 = (cy + 0.5 * bh - pad_y) / (scale * orig_h)
    boxes = np.stack([
        np.clip(x1, 0.0, 1.0),
        np.clip(y1, 0.0, 1.0),
        np.clip(x2, 0.0, 1.0),
        np.clip(y2, 0.0, 1.0),
    ], axis=1).astype(np.float32)

    keep = _nms_boxes(boxes, sc, iou_thresh=0.50)[:6]
    dets: list[Detection] = []
    for idx in keep:
        kp_raw = sub[idx, 5:].reshape(17, 3).copy()
        kp_raw[:, 0] = np.clip((kp_raw[:, 0] - pad_x) / (scale * orig_w), 0.0, 1.0)
        kp_raw[:, 1] = np.clip((kp_raw[:, 1] - pad_y) / (scale * orig_h), 0.0, 1.0)
        kp_raw[:, 2] = np.clip(kp_raw[:, 2], 0.0, 1.0)
        dets.append(Detection(
            bbox=boxes[idx],
            score=float(sc[idx]),
            kpts=kp_raw.astype(np.float32),
        ))
    return dets


def detect_yolo_pose_frames(
    frames_rgb: list[np.ndarray],
    batch_size: int = 16,
    stride: int = 2,
    progress_cb=None,
) -> tuple[list[list[Detection]], list[list[np.ndarray]], str]:
    """对整段视频帧运行 YOLO-Pose（默认 stride=2 即 15Hz 检测 + 邻帧共享，推理提速 2 倍，高频位移由 30Hz 双向 LK 光流承载）。

    返回：
      - per_frame_detections: 每帧主目标关联前的候选列表
      - all_person_boxes: 每帧画面内所有人物框列表（供背景光流掩码剔除所有人体！）
      - backend_name
    """
    n = len(frames_rgb)
    model_path = find_yolo_pose_model()
    if model_path is None or n == 0:
        return [[] for _ in range(n)], [[] for _ in range(n)], "none_roi_fallback"

    sess = runtime.create_session(model_path, prefer_cuda=True)
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    in_shape = in_meta.shape
    in_is_fp16 = "float16" in in_meta.type
    target_h = int(in_shape[2]) if (len(in_shape) >= 4 and isinstance(in_shape[2], int) and in_shape[2] > 0) else 640
    target_w = int(in_shape[3]) if (len(in_shape) >= 4 and isinstance(in_shape[3], int) and in_shape[3] > 0) else 640
    dynamic_batch = not isinstance(in_shape[0], int) or in_shape[0] != 1
    eff_bs = batch_size if dynamic_batch else 1
    eff_stride = max(1, int(stride))

    orig_h, orig_w = frames_rgb[0].shape[:2]
    sample_indices = list(range(0, n, eff_stride))
    sampled_dets: dict[int, list[Detection]] = {}
    sampled_boxes: dict[int, list[np.ndarray]] = {}

    for start in range(0, len(sample_indices), eff_bs):
        end = min(len(sample_indices), start + eff_bs)
        idx_chunk = sample_indices[start:end]
        batch_tensors = []
        metas = []
        for fi in idx_chunk:
            lb, sc, px, py = _letterbox_rect(frames_rgb[fi], target_h, target_w)
            arr = (lb.astype(np.float32) / 255.0).transpose(2, 0, 1)
            batch_tensors.append(arr)
            metas.append((sc, px, py))
        inp = np.stack(batch_tensors, axis=0)
        if in_is_fp16:
            inp = inp.astype(np.float16)
        out = np.asarray(sess.run(None, {in_name: inp})[0], dtype=np.float32)
        for bi, fi in enumerate(idx_chunk):
            sc, px, py = metas[bi]
            dets = _decode_yolo_pose_single(out[bi], orig_w, orig_h, sc, px, py)
            sampled_dets[fi] = dets
            sampled_boxes[fi] = [d.bbox for d in dets if d.score >= 0.25]
        if progress_cb:
            progress_cb(min(n, idx_chunk[-1] + 1), n)

    all_dets: list[list[Detection]] = []
    all_boxes: list[list[np.ndarray]] = []
    last_b: list[np.ndarray] = []
    for fi in range(n):
        if fi in sampled_dets:
            all_dets.append(sampled_dets[fi])
            last_b = sampled_boxes[fi]
            all_boxes.append(last_b)
        else:
            # 跳帧处由外层 ByteTrack 轨迹线性插值补齐精确位置，背景掩码沿用相邻帧人物框
            all_dets.append([])
            all_boxes.append(last_b)

    active_prov = sess.get_providers()[0] if sess.get_providers() else "ORT"
    return all_dets, all_boxes, f"{model_path.stem}@{30//eff_stride}Hz({active_prov})"


def _greedy_match(tracks: list[_Track], dets: list[Detection], frame_idx: int, min_iou: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))
    t_boxes = np.stack([t.predict(frame_idx) for t in tracks], axis=0)
    d_boxes = np.stack([d.bbox for d in dets], axis=0)
    ious = _box_iou_matrix(t_boxes, d_boxes)

    # 结合中心点距离做轻微辅助，防止快速垂直冲刺时窄框 IoU 跌落
    tcx = 0.5 * (t_boxes[:, 0:1] + t_boxes[:, 2:3])
    tcy = 0.5 * (t_boxes[:, 1:2] + t_boxes[:, 3:4])
    dcx = 0.5 * (d_boxes[:, 0] + d_boxes[:, 2])
    dcy = 0.5 * (d_boxes[:, 1] + d_boxes[:, 3])
    dist = np.sqrt((tcx - dcx) ** 2 + (tcy - dcy) ** 2)
    sim = ious - 0.15 * dist

    matched: list[tuple[int, int]] = []
    used_t: set[int] = set()
    used_d: set[int] = set()
    flat_order = np.argsort(-sim, axis=None)
    for flat_idx in flat_order:
        ti, di = divmod(int(flat_idx), len(dets))
        if ti in used_t or di in used_d:
            continue
        if ious[ti, di] < min_iou:
            continue
        used_t.add(ti)
        used_d.add(di)
        matched.append((ti, di))
    un_t = [i for i in range(len(tracks)) if i not in used_t]
    un_d = [j for j in range(len(dets)) if j not in used_d]
    return matched, un_t, un_d


def _track_dominant_in_shot(
    shot_dets: list[list[Detection]],
    high_thresh: float = 0.40,
    low_thresh: float = 0.18,
    max_age: int = 45,
) -> dict[int, Detection]:
    """单个镜头内运行 ByteTrack 并拼接唯一主运动目标全时段轨迹。

    在长镜头单镜到底视频（如 3~5 分钟无切镜舞啪）中，转身 360° 或短暂特写遮挡可能导致
    轨迹断成多段不同 track_id；通过主目标一致性评分将非重叠的主体轨迹段无缝拼接，
    同时在同一帧出现多人时只保留主角轨迹、排斥背景配角。
    """
    active: list[_Track] = []
    finished: list[_Track] = []
    next_id = 1

    for fi, dets in enumerate(shot_dets):
        high = [d for d in dets if d.score >= high_thresh]
        low = [d for d in dets if low_thresh <= d.score < high_thresh]

        # 阶段 1：高分检测关联活跃轨迹
        m1, un_t1, un_d1 = _greedy_match(active, high, fi, min_iou=0.20)
        for ti, di in m1:
            active[ti].update(fi, high[di])

        # 阶段 2：低分检测修补未匹配活跃轨迹（ByteTrack 核心）
        rem_tracks = [active[ti] for ti in un_t1]
        m2, _, _ = _greedy_match(rem_tracks, low, fi, min_iou=0.25)
        for lti, di in m2:
            rem_tracks[lti].update(fi, low[di])

        # 新建高分轨迹
        for di in un_d1:
            if high[di].score >= high_thresh + 0.03:
                tr = _Track(track_id=next_id, last_frame=fi, last_bbox=high[di].bbox.copy())
                tr.history[fi] = high[di]
                active.append(tr)
                next_id += 1

        still_active: list[_Track] = []
        for tr in active:
            if fi - tr.last_frame <= max_age:
                still_active.append(tr)
            else:
                finished.append(tr)
        active = still_active

    all_tracks = finished + active
    if not all_tracks:
        return {}

    # 对每条轨迹段打分：时长覆盖 × 面积 × 居中度 × (1 + 骨盆运动活跃度)
    n_shot = max(1, len(shot_dets))
    scored: list[tuple[float, float, float, _Track]] = []
    for tr in all_tracks:
        frames = sorted(tr.history.keys())
        if not frames:
            continue
        cov = len(frames) / float(n_shot)
        boxes = np.stack([tr.history[f].bbox for f in frames], axis=0)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        heights = boxes[:, 3] - boxes[:, 1]
        mean_area = float(np.median(areas))
        mean_h = float(np.median(heights))
        cx = float(np.median(0.5 * (boxes[:, 0] + boxes[:, 2])))
        cy = float(np.median(0.5 * (boxes[:, 1] + boxes[:, 3])))
        center_w = max(0.20, 1.0 - 1.15 * np.hypot(cx - 0.5, (cy - 0.52) * 0.7))
        # 抑制仅出现在画面最底边缘的残缺局部框（如第一人称底部静止双腿 cy > 0.82 且高度很矮）
        edge_stub_pen = 0.28 if (cy > 0.82 and mean_h < 0.28) else 1.0

        hip_pts: list[np.ndarray] = []
        for f in frames:
            kp = tr.history[f].kpts
            if kp[KP_L_HIP, 2] > 0.3 and kp[KP_R_HIP, 2] > 0.3:
                hip_pts.append(0.5 * (kp[KP_L_HIP, :2] + kp[KP_R_HIP, :2]))
            else:
                b = tr.history[f].bbox
                hip_pts.append(np.array([0.5 * (b[0] + b[2]), 0.62 * b[3] + 0.38 * b[1]], dtype=np.float32))
        if len(hip_pts) >= 3:
            hp = np.stack(hip_pts, axis=0)
            mot = float(np.percentile(np.linalg.norm(np.diff(hp, axis=0), axis=1), 75))
        else:
            mot = 0.0

        # 运动能量硬门控：静止不动或微弱漂移的背景舞者/海报/雕像 (mot < 0.002) 大幅降权 6~10 倍
        mot_factor = 0.10 + 0.90 * ((mot / (mot + 0.0045)) ** 1.15)
        qual = (max(mean_area, 0.02) ** 0.38) * center_w * edge_stub_pen * mot_factor
        total_sc = (cov ** 0.50) * qual
        scored.append((total_sc, qual, mean_area, tr))

    if not scored:
        return {}

    scored.sort(key=lambda x: x[0], reverse=True)
    anchor_sc, anchor_qual, anchor_area, anchor_tr = scored[0]
    merged: dict[int, Detection] = dict(anchor_tr.history)

    # 按得分从高到低吸收与主角尺度/质量兼容且时间基本不冲突的断段（排除同屏小尺寸背景路人）
    for total_sc, qual, mean_area, tr in scored[1:]:
        if tr.track_id == anchor_tr.track_id:
            continue
        if mean_area < anchor_area * 0.30 or qual < anchor_qual * 0.42:
            continue
        tr_frames = list(tr.history.keys())
        overlap = sum(1 for f in tr_frames if f in merged)
        # 若与已锁定主角轨迹大面积同帧重叠（>20%），说明是同屏第二个人，绝不混入！
        if overlap > max(3, int(0.20 * len(tr_frames))):
            continue
        for f, det in tr.history.items():
            if f not in merged:
                merged[f] = det

    return merged


def build_subject_trajectory(
    frames_rgb: list[np.ndarray],
    shots: list[ShotSegment],
    progress_cb=None,
) -> dict:
    """运行检测与分镜头 ByteTrack，输出全片对齐的主目标框、17 关键点、置信度及全部人物掩码框。"""
    n = len(frames_rgb)
    per_frame_dets, all_person_boxes, backend = detect_yolo_pose_frames(
        frames_rgb, progress_cb=progress_cb
    )

    bboxes = np.zeros((n, 4), dtype=np.float32)
    kpts = np.zeros((n, 17, 3), dtype=np.float32)
    track_conf = np.zeros(n, dtype=np.float32)

    # 默认中心中下部核心框（当为极端 POV 特写、YOLO 未检出完整人形时供光流兜底）
    default_box = np.array([0.18, 0.22, 0.82, 0.94], dtype=np.float32)

    for seg in shots:
        s, e = seg.start_frame, seg.end_frame
        hist = _track_dominant_in_shot(per_frame_dets[s:e + 1])
        if not hist:
            bboxes[s:e + 1] = default_box
            continue

        valid_local = sorted(hist.keys())
        for lf in valid_local:
            gf = s + lf
            d = hist[lf]
            bboxes[gf] = d.bbox
            kpts[gf] = d.kpts
            track_conf[gf] = float(d.score)

        # 填补镜头内 ≤ 12 帧的短时漏检 + 首尾外推框位置（置信度标为插值衰减）
        first_lf, last_lf = valid_local[0], valid_local[-1]
        for lf in range(0, first_lf):
            bboxes[s + lf] = hist[first_lf].bbox
        for lf in range(last_lf + 1, seg.num_frames):
            bboxes[s + lf] = hist[last_lf].bbox
        for idx_v in range(len(valid_local) - 1):
            a_lf, b_lf = valid_local[idx_v], valid_local[idx_v + 1]
            gap = b_lf - a_lf
            if 1 < gap <= 12:
                da, db = hist[a_lf], hist[b_lf]
                for step in range(1, gap):
                    alpha = step / float(gap)
                    gf = s + a_lf + step
                    bboxes[gf] = (1.0 - alpha) * da.bbox + alpha * db.bbox
                    kpts[gf, :, :2] = (1.0 - alpha) * da.kpts[:, :2] + alpha * db.kpts[:, :2]
                    kpts[gf, :, 2] = np.minimum(da.kpts[:, 2], db.kpts[:, 2]) * 0.65
                    track_conf[gf] = min(da.score, db.score) * 0.65
            elif gap > 12:
                for step in range(1, gap):
                    bboxes[s + a_lf + step] = default_box

    return {
        "backend": backend,
        "bboxes": bboxes,                   # (N, 4)
        "keypoints": kpts,                  # (N, 17, 3)
        "track_conf": track_conf,           # (N,)
        "all_person_boxes": all_person_boxes,
    }
