"""轻量级 1D TCN 残差校准头（特征构造 + ONNX Runtime 推理）。

设计原则：
  - 训练脚本（tools/train_scriptgen/）与生产烘焙器（baker.py）100% 共用
    build_tcn_features()，彻底避免训练/推理特征分布偏移；
  - 采用残差校准：pos_cal = pos_base + 50 * blend * delta，并严格按 shot_bounds
    分段推理，确保切镜边界 0 污染、未知场景稳健回退。
"""

from __future__ import annotations

import numpy as np

from . import runtime

STD_AXES = ("L0", "L1", "L2", "R0", "R1", "R2")
TCN_IN_CHANNELS = 20
TCN_MODEL_NAME = "tcn_calibrator.onnx"


def _safe_1d(arr, n: int, scale: float = 1.0, clip_val: float = 3.0) -> np.ndarray:
    if arr is None:
        return np.zeros(n, dtype=np.float32)
    a = np.asarray(arr, dtype=np.float32).reshape(-1)
    if len(a) != n:
        out = np.zeros(n, dtype=np.float32)
        m = min(n, len(a))
        out[:m] = a[:m]
        a = out
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    if scale != 1.0:
        a = a / float(scale)
    if clip_val > 0:
        a = np.clip(a, -clip_val, clip_val)
    return a.astype(np.float32)


def build_tcn_features(
    signals: dict,
    pos_30hz: dict[str, np.ndarray],
) -> np.ndarray:
    """构造形状为 (20, T) 的标准化 float32 时序特征矩阵。

    通道顺序（共 20 维）：
      0..5   : 物理基线 6 轴位置归一化 (pos - 50) / 50
      6..11  : 物理基线 6 轴一阶差分速度（缩放至 [-2, 2]）
      12..15 : 光流 flow_vx, flow_vy, flow_div, flow_curl
      16..19 : track_conf, flow_conf, onset_env, rms_env
    """
    n = len(signals["frame_times_ms"])
    feats = np.zeros((TCN_IN_CHANNELS, n), dtype=np.float32)

    for i, ax in enumerate(STD_AXES):
        p = pos_30hz.get(ax)
        if p is not None and len(p) == n:
            pn = np.clip((np.asarray(p, dtype=np.float32) - 50.0) / 50.0, -1.0, 1.0)
        else:
            pn = np.zeros(n, dtype=np.float32)
        feats[i] = pn
        vel = np.zeros(n, dtype=np.float32)
        if n >= 2:
            vel[1:] = np.clip((pn[1:] - pn[:-1]) * 6.0, -2.0, 2.0)
        feats[6 + i] = vel

    # 光流四通道使用鲁棒分位数缩放（避免极端镜头拉偏）
    for j, key in enumerate(("flow_vx", "flow_vy", "flow_div", "flow_curl")):
        raw = _safe_1d(signals.get(key), n, scale=1.0, clip_val=0.0)
        p95 = float(np.percentile(np.abs(raw), 95)) if n > 8 else 1.0
        scale = max(p95, 1e-3)
        feats[12 + j] = np.clip(raw / scale, -2.5, 2.5)

    feats[16] = np.clip(_safe_1d(signals.get("track_conf"), n, 1.0, 2.0), 0.0, 1.0)
    feats[17] = np.clip(_safe_1d(signals.get("flow_conf"), n, 1.0, 2.0), 0.0, 1.0)

    for j, key in enumerate(("onset_env", "rms_env")):
        raw = _safe_1d(signals.get(key), n, scale=1.0, clip_val=0.0)
        p95 = float(np.percentile(raw, 95)) if n > 8 else 1.0
        feats[18 + j] = np.clip(raw / max(p95, 1e-3), 0.0, 2.0)

    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def is_available() -> bool:
    return (runtime.models_dir() / TCN_MODEL_NAME).is_file()


def apply_tcn_calibration(
    signals: dict,
    pos_30hz: dict[str, np.ndarray],
    shot_bounds: np.ndarray,
    blend: float = 0.65,
) -> dict[str, np.ndarray]:
    """若存在 tcn_calibrator.onnx，则按镜头分段执行残差校准；否则原样返回。"""
    blend = float(np.clip(blend, 0.0, 1.0))
    if blend <= 0.01 or not is_available():
        return pos_30hz

    sess = runtime.create_session(runtime.models_dir() / TCN_MODEL_NAME, prefer_cuda=True)
    if sess is None:
        return pos_30hz

    n = len(signals["frame_times_ms"])
    if n < 8:
        return pos_30hz

    feats = build_tcn_features(signals, pos_30hz)
    input_name = sess.get_inputs()[0].name
    delta_full = np.zeros((6, n), dtype=np.float32)

    for s, e in shot_bounds:
        s_i, e_i = int(s), int(e)
        seg_len = e_i - s_i + 1
        if seg_len < 8:
            continue
        x_seg = feats[:, s_i:e_i + 1][None, :, :]  # (1, 20, L)
        out = sess.run(None, {input_name: x_seg})[0]  # (1, 6, L)
        d_seg = np.asarray(out[0], dtype=np.float32)
        # 镜头首尾 3 帧渐入渐出，保持切镜 0 毛刺
        m = min(3, seg_len // 3)
        for k in range(m):
            w = (k + 1) / float(m + 1)
            d_seg[:, k] *= w
            d_seg[:, -(k + 1)] *= w
        delta_full[:, s_i:e_i + 1] = d_seg

    calibrated: dict[str, np.ndarray] = {}
    for i, ax in enumerate(STD_AXES):
        if ax not in pos_30hz:
            continue
        base = np.asarray(pos_30hz[ax], dtype=np.float32)
        # 残差限制在 ±0.7 归一化幅度（±35 pos），避免失控
        d_ax = np.clip(delta_full[i], -0.7, 0.7) * (50.0 * blend)
        calibrated[ax] = np.clip(base + d_ax, 2.0, 98.0).astype(np.float32)
    return calibrated
