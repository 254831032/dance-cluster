"""阶段一：镜头切镜检测与分段隔离（TransNetV2 ONNX CUDA + 多特征直方图兜底）。

所有后续追踪、双向 LK 光流与滤波归一化严格限制在 ShotSegment 内部，严禁跨切镜边界，
从根源消除切镜瞬间坐标跳变引起的 900+ pos/s 满速毛刺。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import runtime


@dataclass
class ShotSegment:
    index: int
    start_frame: int
    end_frame: int     # 闭区间 [start_frame, end_frame]
    start_ms: float
    end_ms: float

    @property
    def num_frames(self) -> int:
        return max(0, self.end_frame - self.start_frame + 1)


def _find_transnet_model() -> Path | None:
    cand = runtime.models_dir() / "transnetv2.onnx"
    return cand if cand.is_file() else None


def _detect_cuts_transnet(thumbs_rgb_27x48: np.ndarray, threshold: float = 0.42) -> np.ndarray:
    """使用 TransNetV2 ONNX 滑动窗口（100 帧窗口，中心 50 帧有效）检测切镜帧索引。

    thumbs_rgb_27x48: shape (N, 27, 48, 3), uint8 RGB。
    返回切镜起点帧索引（即新镜头的第 1 帧）升序数组。
    """
    model_path = _find_transnet_model()
    if model_path is None or len(thumbs_rgb_27x48) < 4:
        return np.zeros(0, dtype=np.int32)

    sess = runtime.create_session(model_path, prefer_cuda=True)
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    in_type = in_meta.type  # tensor(uint8) 或 tensor(float)

    n = len(thumbs_rgb_27x48)
    pad_head = np.repeat(thumbs_rgb_27x48[:1], 25, axis=0)
    pad_rem = 25 + (50 - (n % 50) if n % 50 != 0 else 0)
    pad_tail = np.repeat(thumbs_rgb_27x48[-1:], pad_rem, axis=0)
    padded = np.concatenate([pad_head, thumbs_rgb_27x48, pad_tail], axis=0)

    preds: list[np.ndarray] = []
    ptr = 0
    while ptr + 100 <= len(padded):
        win = padded[ptr:ptr + 100][None, ...]  # (1, 100, 27, 48, 3)
        if "float" in in_type:
            inp = win.astype(np.float32)
        else:
            inp = win.astype(np.uint8)
        outs = sess.run(None, {in_name: inp})
        p = np.asarray(outs[0], dtype=np.float32).reshape(-1)
        # 若模型输出未过 sigmoid（存在负数或 >1），做一次数值安全 sigmoid
        if p.size and (np.min(p) < -0.01 or np.max(p) > 1.01):
            p = 1.0 / (1.0 + np.exp(-np.clip(p, -20.0, 20.0)))
        preds.append(p[25:75])
        ptr += 50

    scores = np.concatenate(preds, axis=0)[:n]
    # 局部极大值且超过阈值 -> 切镜边界；TransNet 标记的是旧镜头末帧，因此 +1 作为新镜头首帧
    cut_starts: list[int] = []
    above = scores >= threshold
    i = 0
    while i < n:
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and above[j + 1]:
            j += 1
        peak = i + int(np.argmax(scores[i:j + 1]))
        new_start = min(n - 1, peak + 1)
        if new_start > 0:
            cut_starts.append(new_start)
        i = j + 1
    return np.asarray(sorted(set(cut_starts)), dtype=np.int32)


def _frame_signature(rgb_27x48: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """计算 3x3 分块 HSV/亮度直方图 + 低频灰度结构图，供无模型或辅助切镜判定。"""
    hsv = cv2.cvtColor(rgb_27x48, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    hists: list[np.ndarray] = []
    # 3x3 空间网格亮度与色彩统计
    for gy in range(3):
        y0, y1 = gy * 9, (gy + 1) * 9
        for gx in range(3):
            x0, x1 = gx * 16, (gx + 1) * 16
            hv = np.histogram(v_ch[y0:y1, x0:x1], bins=12, range=(0, 256))[0]
            hh = np.histogram(h_ch[y0:y1, x0:x1], bins=8, range=(0, 180))[0]
            hs = np.histogram(s_ch[y0:y1, x0:x1], bins=6, range=(0, 256))[0]
            vec = np.concatenate([hv, hh, hs]).astype(np.float32)
            vec /= max(float(vec.sum()), 1.0)
            hists.append(vec)
    hist_vec = np.concatenate(hists)  # 9 * 26 = 234 维归一化空间颜色直方图
    luma = v_ch.astype(np.float32) / 255.0
    return hist_vec, luma


def _detect_cuts_adaptive(thumbs_rgb_27x48: np.ndarray) -> np.ndarray:
    """多特征自适应切镜检测（同时过滤单帧闪光灯伪切镜）。"""
    n = len(thumbs_rgb_27x48)
    if n < 4:
        return np.zeros(0, dtype=np.int32)

    sigs = [_frame_signature(thumbs_rgb_27x48[i]) for i in range(n)]
    hists = np.stack([s[0] for s in sigs], axis=0)   # (N, 234)
    lumas = np.stack([s[1] for s in sigs], axis=0)   # (N, 27, 48)

    # 相邻帧空间直方图 L1 距离（0 ~ 2*9 -> 均值归一到 0 ~ 1）与结构亮度差
    d_hist = np.mean(np.abs(hists[1:] - hists[:-1]), axis=1) * 13.0  # 约 0 ~ 1
    d_luma = np.mean(np.abs(lumas[1:] - lumas[:-1]), axis=(1, 2))
    score = 0.70 * d_hist + 0.30 * d_luma  # shape (N-1,)

    # 滑动窗口局部中位数与 MAD，适应高动态舞蹈 vs 慢镜头
    win = 15
    cuts: list[int] = []
    for i in range(len(score)):
        lo = max(0, i - win)
        hi = min(len(score), i + win + 1)
        local = score[lo:hi]
        med = float(np.median(local))
        mad = float(np.median(np.abs(local - med))) + 1e-4
        z = (float(score[i]) - med) / (1.4826 * mad)

        if score[i] < 0.23 or z < 5.8:
            continue
        # 局部峰值约束
        if i > 0 and score[i] < score[i - 1]:
            continue
        if i + 1 < len(score) and score[i] < score[i + 1]:
            continue
        # 闪光灯过滤：若 i 帧和 i+2 帧画面很像，说明 i+1 只是单帧爆闪，不是切镜
        if 0 <= i < n - 2:
            bridge_hist = float(np.mean(np.abs(hists[i + 2] - hists[i])) * 13.0)
            if bridge_hist < score[i] * 0.55:
                continue
        cuts.append(i + 1)
    return np.asarray(cuts, dtype=np.int32)


def detect_shots(
    thumbs_rgb_27x48: np.ndarray,
    frame_times_ms: np.ndarray,
    fps: float = 30.0,
    min_shot_sec: float = 0.45,
) -> tuple[list[ShotSegment], str]:
    """输入 (N, 27, 48, 3) 缩略帧序列与精确 PTS 时间戳，输出连续镜头分段列表与使用的后端名。"""
    n = len(thumbs_rgb_27x48)
    if n == 0:
        return [], "empty"

    backend = "adaptive_hsv_grid"
    cuts = np.zeros(0, dtype=np.int32)
    if _find_transnet_model() is not None:
        try:
            cuts = _detect_cuts_transnet(thumbs_rgb_27x48)
            backend = "transnetv2_onnx"
        except Exception:
            cuts = _detect_cuts_adaptive(thumbs_rgb_27x48)
    else:
        cuts = _detect_cuts_adaptive(thumbs_rgb_27x48)

    min_frames = max(6, int(round(min_shot_sec * fps)))
    filtered: list[int] = [0]
    for c in sorted(int(x) for x in cuts):
        if c <= 0 or c >= n:
            continue
        if c - filtered[-1] < min_frames:
            continue
        if n - c < min_frames:
            continue
        filtered.append(c)

    segments: list[ShotSegment] = []
    for idx, s in enumerate(filtered):
        e = (filtered[idx + 1] - 1) if (idx + 1 < len(filtered)) else (n - 1)
        segments.append(ShotSegment(
            index=idx,
            start_frame=s,
            end_frame=e,
            start_ms=float(frame_times_ms[s]),
            end_ms=float(frame_times_ms[e]),
        ))
    return segments, backend
