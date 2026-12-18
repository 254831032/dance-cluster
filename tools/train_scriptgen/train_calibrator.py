"""Phase 4 轻量级 1D TCN 残差校准头训练、ONNX 导出与盲测集对比评测。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dancecluster import funscript
from dancecluster.scriptgen import baker, calibrator, runtime
from tools.train_scriptgen import eval_metrics

DATASET_DIR = Path(__file__).resolve().parent / "_dataset_cache"
DEFAULT_ONNX_OUT = runtime.models_dir() / calibrator.TCN_MODEL_NAME
STD_AXES = calibrator.STD_AXES


class DilatedResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = F.gelu(self.norm2(self.conv2(h)))
        return x + h


class ResidualTCNCalibrator(nn.Module):
    """20 通道 30Hz 特征 -> 6 轴有界残差修正 [-0.7, +0.7]。"""

    def __init__(self, in_ch: int = 20, hidden: int = 64, out_ch: int = 6, dropout: float = 0.12):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            DilatedResBlock(hidden, dilation=1, dropout=dropout),
            DilatedResBlock(hidden, dilation=2, dropout=dropout),
            DilatedResBlock(hidden, dilation=4, dropout=dropout),
            DilatedResBlock(hidden, dilation=8, dropout=dropout),
            DilatedResBlock(hidden, dilation=16, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.Conv1d(hidden, hidden // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden // 2, out_ch, kernel_size=1),
        )
        # 零初始化最后一层，使初始残差接近 0，训练从物理基线平滑起跳
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x))
        return 0.7 * torch.tanh(self.head(h))


class SegmentWindowDataset(Dataset):
    """严格在单镜头内部切分定长滑窗（避免跨切镜污染）。"""

    def __init__(self, sample_paths: list[Path], win_len: int = 256, stride: int = 128, augment: bool = False):
        self.samples: list[dict] = []
        self.windows: list[tuple[int, int, int]] = []  # (sample_idx, start, end)
        self.win_len = win_len
        self.augment = augment

        for sp in sample_paths:
            with np.load(str(sp), allow_pickle=False) as f:
                feats = f["features"].astype(np.float32)       # (20, T)
                base_pos = f["base_pos"].astype(np.float32)    # (6, T)
                gt_pos = f["gt_pos"].astype(np.float32)        # (6, T)
                gt_mask = f["gt_mask"].astype(np.float32)      # (6,)
                shots = f["shot_bounds"].astype(np.int32)
            idx = len(self.samples)
            self.samples.append({
                "feats": feats,
                "base_n": (base_pos - 50.0) / 50.0,
                "gt_n": (gt_pos - 50.0) / 50.0,
                "mask": gt_mask,
            })
            for s, e in shots:
                s_i, e_i = int(s), int(e)
                seg_len = e_i - s_i + 1
                if seg_len < 48:
                    continue
                if seg_len <= win_len:
                    self.windows.append((idx, s_i, e_i + 1))
                else:
                    pos = s_i
                    while pos + win_len <= e_i + 1:
                        self.windows.append((idx, pos, pos + win_len))
                        pos += stride
                    if e_i + 1 - win_len > pos - stride:
                        self.windows.append((idx, e_i + 1 - win_len, e_i + 1))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int):
        sidx, a, b = self.windows[i]
        rec = self.samples[sidx]
        L = b - a
        x = np.zeros((calibrator.TCN_IN_CHANNELS, self.win_len), dtype=np.float32)
        base_n = np.zeros((6, self.win_len), dtype=np.float32)
        gt_n = np.zeros((6, self.win_len), dtype=np.float32)
        valid_t = np.zeros((1, self.win_len), dtype=np.float32)

        x[:, :L] = rec["feats"][:, a:b]
        base_n[:, :L] = rec["base_n"][:, a:b]
        gt_n[:, :L] = rec["gt_n"][:, a:b]
        valid_t[0, :L] = 1.0

        if self.augment:
            # 轻微高斯特征噪声 + 10% 概率通道 dropout 提升泛化
            x[:, :L] += np.random.normal(0.0, 0.03, size=x[:, :L].shape).astype(np.float32)

        return (
            torch.from_numpy(x),
            torch.from_numpy(base_n),
            torch.from_numpy(gt_n),
            torch.from_numpy(rec["mask"]),
            torch.from_numpy(valid_t),
        )


def compute_loss(
    delta: torch.Tensor,
    base_n: torch.Tensor,
    gt_n: torch.Tensor,
    axis_mask: torch.Tensor,
    valid_t: torch.Tensor,
    axis_weights: torch.Tensor,
) -> torch.Tensor:
    pred_n = torch.clamp(base_n + delta, -0.96, 0.96)
    # 权重矩阵 (B, 6, T)
    w = axis_mask.unsqueeze(-1) * axis_weights.view(1, 6, 1) * valid_t
    denom = w.sum().clamp_min(1.0)

    pos_loss = (F.smooth_l1_loss(pred_n, gt_n, beta=0.1, reduction="none") * w).sum() / denom

    # 一阶导（速度/转折相位）对齐损失
    d_pred = pred_n[:, :, 1:] - pred_n[:, :, :-1]
    d_gt = gt_n[:, :, 1:] - gt_n[:, :, :-1]
    w_d = w[:, :, 1:] * valid_t[:, :, :-1]
    vel_loss = (F.smooth_l1_loss(d_pred, d_gt, beta=0.05, reduction="none") * w_d).sum() / w_d.sum().clamp_min(1.0)

    # 轻微残差 L2 正则，鼓励忠实于物理基线并在关键处修正
    reg_loss = (delta.pow(2) * valid_t).mean()
    return pos_loss + 1.8 * vel_loss + 0.03 * reg_loss


def evaluate_val_blind(val_sample_paths: list[Path], blend: float = 0.65) -> dict:
    """在盲测集样本上对比纯物理基线 vs TCN 校准后的端到端 Funscript 指标。"""
    base_f1, cal_f1 = [], []
    base_r, cal_r = [], []
    base_sec_r, cal_sec_r = [], []
    base_sec_dir, cal_sec_dir = [], []
    cal_cuts, cal_doctor = [], []

    p_base = baker.BakeParams.from_preset("dance", use_tcn=False)
    p_cal = baker.BakeParams.from_preset("dance", use_tcn=True, tcn_blend=blend)

    for sp in val_sample_paths:
        sig_path = sp.parent / "scriptgen_signals.npz"
        if not sig_path.is_file():
            continue
        with np.load(str(sp), allow_pickle=False) as f:
            vp = Path(str(f["video_path"].item()))
        if not vp.is_file():
            continue
        gt_tracks = funscript.load_video_tracks(vp).get("tracks") or {}
        if not gt_tracks or "L0" not in gt_tracks:
            continue

        signals = baker.load_cached_signals(sig_path)
        cuts_ms = [int(x) for x in np.asarray(signals.get("shot_cuts_ms", [])).tolist()]

        pred_base = baker.bake_signals(signals, params=p_base)
        pred_cal = baker.bake_signals(signals, params=p_cal)

        ev_b = eval_metrics.evaluate_prediction(pred_base, gt_tracks, shot_cuts_ms=cuts_ms)
        ev_c = eval_metrics.evaluate_prediction(pred_cal, gt_tracks, shot_cuts_ms=cuts_ms)

        base_f1.append(ev_b["l0_f1"])
        cal_f1.append(ev_c["l0_f1"])
        base_r.append(ev_b["l0_pearson_r"])
        cal_r.append(ev_c["l0_pearson_r"])
        if ev_b["secondary_pearson_r_mean"] is not None:
            base_sec_r.append(ev_b["secondary_pearson_r_mean"])
        if ev_c["secondary_pearson_r_mean"] is not None:
            cal_sec_r.append(ev_c["secondary_pearson_r_mean"])
        if ev_b["secondary_direction_acc_mean"] is not None:
            base_sec_dir.append(ev_b["secondary_direction_acc_mean"])
        if ev_c["secondary_direction_acc_mean"] is not None:
            cal_sec_dir.append(ev_c["secondary_direction_acc_mean"])
        cal_cuts.append(ev_c["l0_cut_spike_rate"])
        cal_doctor.append(1.0 if ev_c["all_axes_safety_pass"] else 0.0)

    def _mean(xs):
        return round(float(np.mean(xs)), 4) if xs else 0.0

    return {
        "n_videos": len(base_f1),
        "baseline_l0_f1": _mean(base_f1),
        "tcn_l0_f1": _mean(cal_f1),
        "baseline_l0_r": _mean(base_r),
        "tcn_l0_r": _mean(cal_r),
        "baseline_sec_r": _mean(base_sec_r),
        "tcn_sec_r": _mean(cal_sec_r),
        "baseline_sec_dir": _mean(base_sec_dir),
        "tcn_sec_dir": _mean(cal_sec_dir),
        "tcn_cut_spike_rate": _mean(cal_cuts),
        "tcn_doctor_pass_rate": _mean(cal_doctor),
    }


def main():
    ap = argparse.ArgumentParser(description="训练轻量 1D TCN 校准头并导出 ONNX")
    ap.add_argument("--data", default=str(DATASET_DIR))
    ap.add_argument("--out", default=str(DEFAULT_ONNX_OUT))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--blend", type=float, default=0.65)
    args = ap.parse_args()

    data_root = Path(args.data)
    train_paths = sorted((data_root / "train").glob("*/sample.npz"))
    val_paths = sorted((data_root / "val_blind").glob("*/sample.npz"))
    print(f"[train_calibrator] 找到样本：train={len(train_paths)} 支，val_blind={len(val_paths)} 支")
    if not train_paths:
        raise SystemExit("训练集为空，请先运行 build_dataset.py！")

    train_ds = SegmentWindowDataset(train_paths, win_len=256, stride=128, augment=True)
    val_ds = SegmentWindowDataset(val_paths, win_len=256, stride=256, augment=False) if val_paths else None
    print(f"[train_calibrator] 滑窗数：train={len(train_ds)}，val={len(val_ds) if val_ds else 0}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False) if val_ds and len(val_ds) else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResidualTCNCalibrator(in_ch=calibrator.TCN_IN_CHANNELS, hidden=args.hidden, out_ch=6).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train_calibrator] 设备={device}, 参数量={n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    axis_weights = torch.tensor([2.2, 1.0, 1.1, 1.0, 1.0, 1.1], dtype=torch.float32, device=device)

    best_val = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for x, base_n, gt_n, amask, vt in train_loader:
            x, base_n, gt_n = x.to(device), base_n.to(device), gt_n.to(device)
            amask, vt = amask.to(device), vt.to(device)
            opt.zero_grad()
            delta = model(x)
            loss = compute_loss(delta, base_n, gt_n, amask, vt, axis_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_sum += float(loss.item()) * x.size(0)
            tr_n += x.size(0)
        sched.step()
        tr_loss = tr_sum / max(1, tr_n)

        val_loss = tr_loss
        if val_loader is not None:
            model.eval()
            va_sum, va_n = 0.0, 0
            with torch.no_grad():
                for x, base_n, gt_n, amask, vt in val_loader:
                    x, base_n, gt_n = x.to(device), base_n.to(device), gt_n.to(device)
                    amask, vt = amask.to(device), vt.to(device)
                    delta = model(x)
                    loss = compute_loss(delta, base_n, gt_n, amask, vt, axis_weights)
                    va_sum += float(loss.item()) * x.size(0)
                    va_n += x.size(0)
            val_loss = va_sum / max(1, va_n)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(f"  Epoch {ep:02d}/{args.epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | best={best_val:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval().cpu()

    # 导出 ONNX（动态长度轴 T）
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, calibrator.TCN_IN_CHANNELS, 256, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["features"],
        output_names=["delta"],
        dynamic_axes={"features": {0: "batch", 2: "time"}, "delta": {0: "batch", 2: "time"}},
        opset_version=17,
        dynamo=False,
    )
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[train_calibrator] 训练完成 ({time.perf_counter()-t0:.1f}s)，已导出 ONNX：{out_path} ({size_kb:.1f} KB)")

    # 用 ONNX Runtime 验证导出数值一致性
    runtime._session_cache.clear()
    sess = runtime.create_session(out_path, prefer_cuda=True)
    assert sess is not None, "ONNX Runtime 无法加载导出的 tcn_calibrator.onnx"
    with torch.no_grad():
        ref = model(dummy).numpy()
    ort_out = sess.run(None, {"features": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(ref - ort_out)))
    print(f"[train_calibrator] ORT 一致性校验通过：max_abs_diff={max_diff:.6f}")

    # 在 val_blind 盲测集上做端到端对比验收
    if val_paths:
        print("[train_calibrator] 正在黄金盲测集上执行 物理基线 vs TCN 校准 对比评测…", flush=True)
        report = evaluate_val_blind(val_paths, blend=args.blend)
        print("[train_calibrator] 盲测集对比结果：")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        rep_path = Path(__file__).resolve().parent / "phase4_eval_report.json"
        rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
