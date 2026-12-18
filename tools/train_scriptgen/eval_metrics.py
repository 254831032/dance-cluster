"""多轴 Funscript (6-DOF) 量化评测引擎与黄金基准集审计工具。

支持功能：
  1. 兼容「多文件独立轴（xxx.pitch.funscript 等）」、「单文件内嵌多轴（Funscript 1.1 axes / actions_*）」
     及「混合并存」三种形态的统一加载（复用 dancecluster.funscript.load_video_tracks）。
  2. 核心量化指标：
     - TurnPoint F1（波峰/波谷在 ±tol_ms 容差内的一对一匹配 Precision / Recall / F1 / 中位时间误差）
     - 30Hz 连续轨迹相关性（Pearson r、MAE、RMSE、振幅比、运动方向符号一致率）
     - 切镜无毛刺审计（切镜帧 ±150ms 超速跳变比例）
     - 硬件安全合规审计（单段限速 ≤ max_speed pos/s、连续过密段检测）
  3. 命令行审计黄金基准集并导出结构化清单（benchmark_manifest.json）与人类脚本统计画像。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dancecluster import ffmpeg, funscript  # noqa: E402

STD_AXES = ("L0", "L1", "L2", "R0", "R1", "R2")


def _collapse_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def resolve_video_path(raw_path: str | Path) -> tuple[Path | None, bool]:
    """解析视频路径；若原路径因连续空格被折叠而不存在，在同目录下按空白归一化精准匹配。

    返回 (resolved_path, was_fuzzy_matched)。
    """
    p = Path(str(raw_path).strip())
    if p.is_file():
        return p, False
    parent = p.parent
    if not parent.is_dir():
        return None, False
    target_key = _collapse_ws(p.name)
    matches = [f for f in parent.iterdir() if f.is_file() and _collapse_ws(f.name) == target_key]
    if len(matches) == 1:
        return matches[0], True
    return None, False


def resample_track(
    actions: list[list[int]] | np.ndarray,
    t_start_ms: float,
    t_end_ms: float,
    fps: float = 30.0,
    neutral: float = 50.0,
) -> np.ndarray:
    """将稀疏 [[at_ms, pos], ...] 线性插值到固定采样率序列。"""
    step_ms = 1000.0 / float(fps)
    grid = np.arange(float(t_start_ms), float(t_end_ms) + 1e-6, step_ms, dtype=np.float64)
    if grid.size == 0:
        return np.zeros(0, dtype=np.float32)
    if actions is None or len(actions) == 0:
        return np.full(grid.shape, neutral, dtype=np.float32)
    arr = np.asarray(actions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.full(grid.shape, neutral, dtype=np.float32)
    ts = arr[:, 0]
    ps = arr[:, 1]
    if ts.size == 1:
        return np.full(grid.shape, float(ps[0]), dtype=np.float32)
    vals = np.interp(grid, ts, ps, left=float(ps[0]), right=float(ps[-1]))
    return vals.astype(np.float32)


def extract_turn_points(actions: list[list[int]], min_prominence: float = 4.0) -> list[tuple[int, int, int]]:
    """提取真实波峰（+1）与波谷（-1）转折点：返回 [(at_ms, pos, kind), ...]。

    采用最小显著度（min_prominence）迟滞滤波，忽略平坦区与微小抖动伪拐点。
    """
    if not actions or len(actions) < 3:
        return []
    # 先合并连续相同位置的平台段（取平台起点作为拐点时间）
    pts: list[tuple[int, float]] = [(int(actions[0][0]), float(actions[0][1]))]
    for at, pos in actions[1:]:
        at_i, pos_f = int(at), float(pos)
        if at_i <= pts[-1][0]:
            continue
        pts.append((at_i, pos_f))
    if len(pts) < 3:
        return []

    turns: list[tuple[int, int, int]] = []
    anchor_at, anchor_pos = pts[0]
    cand_at, cand_pos = pts[0]
    direction = 0  # +1 上升寻峰，-1 下降寻谷

    for at, pos in pts[1:]:
        if direction == 0:
            if pos - anchor_pos >= min_prominence:
                direction = 1
                cand_at, cand_pos = at, pos
            elif anchor_pos - pos >= min_prominence:
                direction = -1
                cand_at, cand_pos = at, pos
            else:
                # 尚未确立方向时更新更极端起点
                if pos < anchor_pos:
                    anchor_at, anchor_pos = at, pos
                elif pos > anchor_pos:
                    anchor_at, anchor_pos = at, pos
        elif direction == 1:
            if pos >= cand_pos:
                cand_at, cand_pos = at, pos
            elif cand_pos - pos >= min_prominence:
                turns.append((int(cand_at), int(round(cand_pos)), 1))
                direction = -1
                anchor_at, anchor_pos = cand_at, cand_pos
                cand_at, cand_pos = at, pos
        else:
            if pos <= cand_pos:
                cand_at, cand_pos = at, pos
            elif pos - cand_pos >= min_prominence:
                turns.append((int(cand_at), int(round(cand_pos)), -1))
                direction = 1
                anchor_at, anchor_pos = cand_at, cand_pos
                cand_at, cand_pos = at, pos
    return turns


def _match_sorted_times(pred_t: list[int], gt_t: list[int], tol_ms: int) -> tuple[int, list[int]]:
    """两个升序时间戳序列在 ±tol_ms 内的一对一最近邻单调匹配。"""
    if not pred_t or not gt_t:
        return 0, []
    used_gt = [False] * len(gt_t)
    errors: list[int] = []
    j_start = 0
    for pt in pred_t:
        while j_start < len(gt_t) and gt_t[j_start] < pt - tol_ms:
            j_start += 1
        best_j = -1
        best_err = tol_ms + 1
        j = j_start
        while j < len(gt_t) and gt_t[j] <= pt + tol_ms:
            if not used_gt[j]:
                err = abs(pt - gt_t[j])
                if err < best_err:
                    best_err = err
                    best_j = j
            j += 1
        if best_j >= 0:
            used_gt[best_j] = True
            errors.append(best_err)
    return len(errors), errors


def turn_point_f1(
    pred_actions: list[list[int]],
    gt_actions: list[list[int]],
    tol_ms: int = 65,
    min_prominence: float = 4.0,
) -> dict:
    """计算波峰对波峰、波谷对波谷的转折点命中 Precision / Recall / F1。"""
    p_turns = extract_turn_points(pred_actions, min_prominence=min_prominence)
    g_turns = extract_turn_points(gt_actions, min_prominence=min_prominence)

    p_peaks = [t for t, _, k in p_turns if k == 1]
    g_peaks = [t for t, _, k in g_turns if k == 1]
    p_vals = [t for t, _, k in p_turns if k == -1]
    g_vals = [t for t, _, k in g_turns if k == -1]

    hit_pk, err_pk = _match_sorted_times(p_peaks, g_peaks, tol_ms)
    hit_vl, err_vl = _match_sorted_times(p_vals, g_vals, tol_ms)

    hits = hit_pk + hit_vl
    n_pred = len(p_turns)
    n_gt = len(g_turns)
    prec = hits / n_pred if n_pred > 0 else (1.0 if n_gt == 0 else 0.0)
    rec = hits / n_gt if n_gt > 0 else (1.0 if n_pred == 0 else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    all_err = err_pk + err_vl
    med_err = float(np.median(all_err)) if all_err else None
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "pred_turns": n_pred,
        "gt_turns": n_gt,
        "matched_turns": hits,
        "median_timing_err_ms": round(med_err, 1) if med_err is not None else None,
    }


def trajectory_metrics(
    pred_actions: list[list[int]],
    gt_actions: list[list[int]],
    fps: float = 30.0,
) -> dict:
    """在 30Hz 均匀时间网格上评估连续曲线相关系数、误差与运动方向一致率。"""
    if not gt_actions or len(gt_actions) < 2:
        return {"pearson_r": 0.0, "mae": 0.0, "rmse": 0.0, "amp_ratio": 0.0, "direction_acc": 0.0}
    t0 = float(gt_actions[0][0])
    t1 = float(gt_actions[-1][0])
    if pred_actions:
        t0 = min(t0, float(pred_actions[0][0]))
        t1 = max(t1, float(pred_actions[-1][0]))
    if t1 - t0 < 100.0:
        return {"pearson_r": 0.0, "mae": 0.0, "rmse": 0.0, "amp_ratio": 0.0, "direction_acc": 0.0}

    y_gt = resample_track(gt_actions, t0, t1, fps=fps)
    y_pr = resample_track(pred_actions, t0, t1, fps=fps)
    diff = y_pr - y_gt
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))

    std_gt = float(np.std(y_gt))
    std_pr = float(np.std(y_pr))
    if std_gt < 1e-5 or std_pr < 1e-5:
        r = 0.0
    else:
        r = float(np.corrcoef(y_pr, y_gt)[0, 1])
        if not np.isfinite(r):
            r = 0.0

    # 活跃段运动方向一致率（仅统计真实速度显著非零的帧）
    v_gt = np.diff(y_gt)
    v_pr = np.diff(y_pr)
    active_mask = np.abs(v_gt) >= 0.35
    if np.any(active_mask):
        dir_acc = float(np.mean(np.sign(v_pr[active_mask]) == np.sign(v_gt[active_mask])))
    else:
        dir_acc = 1.0

    return {
        "pearson_r": round(r, 4),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "amp_ratio": round(std_pr / max(std_gt, 1e-4), 3),
        "direction_acc": round(dir_acc, 4),
    }


def safety_audit(
    actions: list[list[int]],
    max_speed: float = 400.0,
    tight_dt_ms: int = 40,
    min_tight_run: int = 3,
) -> dict:
    """对齐 Funscript Doctor 的物理安全合规审计。"""
    if not actions or len(actions) < 2:
        return {
            "pass": True,
            "overspeed_segments": 0,
            "tight_runs": 0,
            "max_speed": 0.0,
            "p95_speed": 0.0,
        }
    speeds: list[float] = []
    overspeed = 0
    tight_runs = 0
    cur_tight = 0
    for i in range(1, len(actions)):
        dt = int(actions[i][0]) - int(actions[i - 1][0])
        dp = abs(int(actions[i][1]) - int(actions[i - 1][1]))
        if dt <= 0:
            overspeed += 1
            continue
        spd = dp / (dt / 1000.0)
        speeds.append(spd)
        if spd > max_speed + 1e-6:
            overspeed += 1
        if dt < tight_dt_ms:
            cur_tight += 1
        else:
            if cur_tight >= min_tight_run:
                tight_runs += 1
            cur_tight = 0
    if cur_tight >= min_tight_run:
        tight_runs += 1

    arr_s = np.asarray(speeds, dtype=np.float64) if speeds else np.zeros(1)
    return {
        "pass": (overspeed == 0 and tight_runs == 0),
        "overspeed_segments": overspeed,
        "tight_runs": tight_runs,
        "max_speed": round(float(np.max(arr_s)), 1),
        "p95_speed": round(float(np.percentile(arr_s, 95)), 1),
    }


def cut_spike_audit(
    actions: list[list[int]],
    shot_cuts_ms: list[int] | None,
    max_cut_speed: float = 380.0,
    window_ms: int = 150,
) -> dict:
    """检查切镜时间点 ±window_ms 内是否存在超速瞬移毛刺。"""
    if not shot_cuts_ms or not actions or len(actions) < 2:
        return {"cuts_checked": 0, "spike_cuts": 0, "spike_rate": 0.0}
    cuts = sorted(int(c) for c in shot_cuts_ms)
    spike_cuts = 0
    for c in cuts:
        lo, hi = c - window_ms, c + window_ms
        spiked = False
        for i in range(1, len(actions)):
            t0, p0 = int(actions[i - 1][0]), int(actions[i - 1][1])
            t1, p1 = int(actions[i][0]), int(actions[i][1])
            if t1 < lo:
                continue
            if t0 > hi:
                break
            dt = max(1, t1 - t0)
            spd = abs(p1 - p0) / (dt / 1000.0)
            if spd > max_cut_speed and abs(p1 - p0) >= 25:
                spiked = True
                break
        if spiked:
            spike_cuts += 1
    return {
        "cuts_checked": len(cuts),
        "spike_cuts": spike_cuts,
        "spike_rate": round(spike_cuts / len(cuts), 4),
    }


def evaluate_prediction(
    pred_tracks: dict[str, list[list[int]]],
    gt_tracks: dict[str, list[list[int]]],
    shot_cuts_ms: list[int] | None = None,
    tol_ms: int = 65,
    max_speed: float = 400.0,
) -> dict:
    """对单个视频的全部六轴预测结果与真实多轴脚本进行综合评分。"""
    per_axis: dict[str, dict] = {}
    sec_corrs: list[float] = []
    sec_dirs: list[float] = []
    all_safe = True

    for ax in STD_AXES:
        gt = gt_tracks.get(ax)
        pr = pred_tracks.get(ax, [])
        safe = safety_audit(pr, max_speed=max_speed) if pr else None
        if safe and not safe["pass"]:
            all_safe = False
        if not gt:
            continue
        tp = turn_point_f1(pr, gt, tol_ms=tol_ms)
        tj = trajectory_metrics(pr, gt, fps=30.0)
        cs = cut_spike_audit(pr, shot_cuts_ms, max_cut_speed=max_speed)
        per_axis[ax] = {
            "turn_point": tp,
            "trajectory": tj,
            "safety": safe or safety_audit([], max_speed=max_speed),
            "cut_spike": cs,
        }
        if ax != "L0":
            sec_corrs.append(tj["pearson_r"])
            sec_dirs.append(tj["direction_acc"])

    l0 = per_axis.get("L0", {})
    l0_f1 = l0.get("turn_point", {}).get("f1", 0.0)
    l0_r = l0.get("trajectory", {}).get("pearson_r", 0.0)
    l0_cut = l0.get("cut_spike", {}).get("spike_rate", 0.0)
    sec_r_mean = round(float(np.mean(sec_corrs)), 4) if sec_corrs else None
    sec_dir_mean = round(float(np.mean(sec_dirs)), 4) if sec_dirs else None

    return {
        "l0_f1": l0_f1,
        "l0_pearson_r": l0_r,
        "secondary_pearson_r_mean": sec_r_mean,
        "secondary_direction_acc_mean": sec_dir_mean,
        "l0_cut_spike_rate": l0_cut,
        "all_axes_safety_pass": all_safe,
        "axes": per_axis,
    }


def _load_db_meta_cache(db_path: Path | None) -> dict[str, dict]:
    if not db_path or not db_path.is_file():
        return {}
    out: dict[str, dict] = {}
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        for r in con.execute("SELECT path, duration, width, height, fps, has_audio FROM videos"):
            out[str(Path(r["path"])).lower()] = dict(r)
    finally:
        con.close()
    return out


def audit_benchmark_list(
    list_path: str | Path,
    out_manifest: str | Path,
    db_path: str | Path | None = r"E:\VamDiffCache\dancecluster.db",
    val_ratio: float = 0.2,
) -> dict:
    """审计基准测试集 txt，生成固定 80/20 训练/盲测划分清单与真实人工脚本统计画像。"""
    lp = Path(list_path)
    raw_lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    db_meta = _load_db_meta_cache(Path(db_path) if db_path else None)

    seen_paths: set[str] = set()
    duplicate_lines: list[str] = []
    unresolved: list[str] = []
    fuzzy_resolved: list[dict] = []
    entries: list[dict] = []

    mode_counter: Counter = Counter()
    axis_presence: Counter = Counter()
    l0_speeds_p95: list[float] = []
    l0_cadence_hz: list[float] = []
    l0_amp_spans: list[float] = []
    total_duration_sec = 0.0

    for raw in raw_lines:
        vp, was_fuzzy = resolve_video_path(raw)
        if vp is None:
            unresolved.append(raw)
            continue
        norm_key = str(vp.resolve()).lower()
        if norm_key in seen_paths:
            duplicate_lines.append(str(vp))
            continue
        seen_paths.add(norm_key)
        if was_fuzzy:
            fuzzy_resolved.append({"input": raw, "resolved": str(vp)})

        # 视频元数据：优先查已有 DB，缺失才调 ffprobe
        meta = db_meta.get(str(vp).lower())
        if not meta:
            try:
                meta = ffmpeg.probe(vp)
            except Exception:
                meta = {"duration": 0.0, "width": 0, "height": 0, "fps": 0.0, "has_audio": 1}

        bundle = funscript.load_video_tracks(vp)
        tracks = bundle["tracks"]
        mode = bundle["mode"]
        mode_counter[mode] += 1

        axes_summary: dict[str, dict] = {}
        for ax, acts in tracks.items():
            axis_presence[ax] += 1
            st = funscript._stats(acts)
            sf = safety_audit(acts, max_speed=400.0)
            turns = extract_turn_points(acts, min_prominence=4.0)
            pos_arr = np.asarray([p for _, p in acts], dtype=np.float32)
            span = float(np.percentile(pos_arr, 95) - np.percentile(pos_arr, 5)) if pos_arr.size >= 2 else 0.0
            axes_summary[ax] = {
                "actions": st["count"],
                "turns": len(turns),
                "duration_ms": st["duration_ms"],
                "mean_speed": st["speed"],
                "p95_speed": sf["p95_speed"],
                "max_speed": sf["max_speed"],
                "p95_p5_span": round(span, 1),
            }
            if ax == "L0" and st["duration_ms"] >= 5000 and len(turns) >= 4:
                l0_speeds_p95.append(sf["p95_speed"])
                # 完整往复频率（1 个周期 = 1 峰 + 1 谷 = 2 个转折点）
                cyc_hz = (len(turns) / 2.0) / (st["duration_ms"] / 1000.0)
                l0_cadence_hz.append(cyc_hz)
                l0_amp_spans.append(span)

        # 基于路径哈希做确定性 80/20 训练/盲测划分（可复现、不随文件顺序波动）
        h_val = int(hashlib.md5(norm_key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
        split = "val_blind" if h_val < val_ratio else "train"

        dur = float(meta.get("duration") or 0.0)
        total_duration_sec += dur
        entries.append({
            "video_path": str(vp),
            "name": vp.name,
            "split": split,
            "duration_sec": round(dur, 2),
            "width": int(meta.get("width") or 0),
            "height": int(meta.get("height") or 0),
            "fps": round(float(meta.get("fps") or 0.0), 2),
            "has_audio": bool(meta.get("has_audio", True)),
            "script_mode": mode,
            "script_files": bundle["files"],
            "axes": list(tracks.keys()),
            "axes_stats": axes_summary,
        })

    split_counts = Counter(e["split"] for e in entries)
    profile = {
        "input_lines": len(raw_lines),
        "unique_valid_videos": len(entries),
        "duplicate_lines_skipped": duplicate_lines,
        "fuzzy_whitespace_resolved": fuzzy_resolved,
        "unresolved_paths": unresolved,
        "total_duration_hours": round(total_duration_sec / 3600.0, 2),
        "split_counts": dict(split_counts),
        "script_mode_counts": dict(mode_counter),
        "axis_coverage": {ax: int(axis_presence.get(ax, 0)) for ax in STD_AXES},
        "ground_truth_l0_profile": {
            "cadence_hz_p10_p50_p90": [
                round(float(np.percentile(l0_cadence_hz, q)), 2) for q in (10, 50, 90)
            ] if l0_cadence_hz else [],
            "p95_speed_median_p90": [
                round(float(np.percentile(l0_speeds_p95, q)), 1) for q in (50, 90)
            ] if l0_speeds_p95 else [],
            "amplitude_span_p50_p90": [
                round(float(np.percentile(l0_amp_spans, q)), 1) for q in (50, 90)
            ] if l0_amp_spans else [],
        },
    }

    manifest = {
        "version": 1,
        "source_list": str(lp),
        "summary": profile,
        "items": entries,
    }
    out_p = Path(out_manifest)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return profile


def main() -> int:
    ap = argparse.ArgumentParser(description="多轴 Funscript 量化评测与黄金基准集审计工具")
    ap.add_argument("--audit-benchmark", type=str, help="基准测试集 txt 路径")
    ap.add_argument(
        "--out",
        type=str,
        default=str(ROOT_DIR / "tools" / "train_scriptgen" / "benchmark_manifest.json"),
        help="输出的基准清单 JSON 路径",
    )
    args = ap.parse_args()
    if args.audit_benchmark:
        prof = audit_benchmark_list(args.audit_benchmark, args.out)
        print(json.dumps(prof, ensure_ascii=False, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
