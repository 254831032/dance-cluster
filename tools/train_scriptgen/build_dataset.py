"""Phase 4 离线数据集构建器：批量提取基准视频的视觉/光流信号与真实多轴 GT 标签。

特点：
  - 支持断点续跑：已提取完成的视频自动跳过；
  - 统一复用 dancecluster.funscript.load_video_tracks 与 scriptgen.calibrator.build_tcn_features，
    确保训练与生产推理特征 100% 一致；
  - 支持 --limit N / --split train|val|all 灵活控制抽样规模。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dancecluster import funscript
from dancecluster.scriptgen import baker, calibrator, service

STD_AXES = calibrator.STD_AXES
MANIFEST_PATH = Path(__file__).resolve().parent / "benchmark_manifest.json"
DATASET_DIR = Path(__file__).resolve().parent / "_dataset_cache"


def _video_uid(video_path: str) -> str:
    h = hashlib.sha1(video_path.lower().encode("utf-8")).hexdigest()[:10]
    stem = Path(video_path).stem[:32]
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
    return f"{safe}_{h}"


def _sample_gt_tracks(video_path: Path, times_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """将人工多轴 Funscript 线性插值到 30Hz 帧时间网格，返回 (gt_pos[6,T], gt_mask[6])。"""
    n = len(times_ms)
    gt_pos = np.full((6, n), 50.0, dtype=np.float32)
    gt_mask = np.zeros(6, dtype=np.float32)
    loaded = funscript.load_video_tracks(video_path).get("tracks") or {}
    if not loaded:
        return gt_pos, gt_mask
    for i, ax in enumerate(STD_AXES):
        acts = loaded.get(ax)
        if not acts or len(acts) < 4:
            continue
        arr = np.asarray(acts, dtype=np.float64)
        ts = arr[:, 0]
        ps = np.clip(arr[:, 1], 0.0, 100.0)
        # 确保时间单调递增
        order = np.argsort(ts, kind="mergesort")
        ts, ps = ts[order], ps[order]
        uniq_t, uniq_idx = np.unique(ts, return_index=True)
        uniq_p = ps[uniq_idx]
        if len(uniq_t) < 2:
            continue
        interp = np.interp(times_ms, uniq_t, uniq_p, left=uniq_p[0], right=uniq_p[-1])
        gt_pos[i] = interp.astype(np.float32)
        gt_mask[i] = 1.0
    return gt_pos, gt_mask


def process_one(item: dict, out_root: Path, quality: str = "fast", force: bool = False) -> dict:
    vp = Path(item["video_path"])
    split = str(item.get("split") or "train")
    uid = _video_uid(str(vp))
    item_dir = out_root / split / uid
    sample_path = item_dir / "sample.npz"

    if sample_path.is_file() and not force:
        return {"uid": uid, "name": vp.name, "split": split, "status": "cached"}

    if not vp.is_file():
        return {"uid": uid, "name": vp.name, "split": split, "status": "missing"}

    t0 = time.perf_counter()
    item_dir.mkdir(parents=True, exist_ok=True)
    signals = service.analyze_video(
        vp, cache_dir=item_dir, analysis_fps=30.0, quality=quality, force_recompute=force
    )
    times_ms = np.asarray(signals["frame_times_ms"], dtype=np.float64)
    shot_bounds = np.asarray(signals["shot_bounds"], dtype=np.int32)

    # 统一使用 dance 默认物理基线构造训练输入特征（不含 TCN）
    base_params = baker.BakeParams.from_preset("dance", use_tcn=False)
    pos_30hz, _ = baker.compute_base_positions(signals, base_params)
    feats = calibrator.build_tcn_features(signals, pos_30hz)

    base_pos = np.full((6, len(times_ms)), 50.0, dtype=np.float32)
    for i, ax in enumerate(STD_AXES):
        if ax in pos_30hz:
            base_pos[i] = pos_30hz[ax]

    gt_pos, gt_mask = _sample_gt_tracks(vp, times_ms)
    if float(gt_mask.sum()) < 1.0:
        return {"uid": uid, "name": vp.name, "split": split, "status": "no_gt"}

    np.savez_compressed(
        str(sample_path),
        video_path=np.array(str(vp)),
        split=np.array(split),
        frame_times_ms=times_ms.astype(np.float32),
        shot_bounds=shot_bounds,
        features=feats,          # (20, T)
        base_pos=base_pos,       # (6, T)
        gt_pos=gt_pos,           # (6, T)
        gt_mask=gt_mask,         # (6,)
    )
    dt = time.perf_counter() - t0
    return {
        "uid": uid,
        "name": vp.name,
        "split": split,
        "status": "ok",
        "frames": int(len(times_ms)),
        "axes": int(gt_mask.sum()),
        "sec": round(dt, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="构建 Phase 4 TCN 校准头训练/盲测特征集")
    ap.add_argument("--manifest", default=str(MANIFEST_PATH))
    ap.add_argument("--out", default=str(DATASET_DIR))
    ap.add_argument("--split", choices=("train", "val_blind", "all"), default="all")
    ap.add_argument("--quality", choices=("fast", "accurate"), default="fast")
    ap.add_argument("--limit", type=int, default=0, help="最多处理多少支视频（0=全部）")
    ap.add_argument("--max-duration", type=float, default=600.0, help="跳过超过该秒数的超长视频以控时")
    ap.add_argument("--workers", type=int, default=1, help="并发提取进程数（推荐 2，显存占用低）")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    items = manifest.get("items") or []
    if args.split != "all":
        items = [x for x in items if x.get("split") == args.split]
    if args.max_duration > 0:
        items = [x for x in items if float(x.get("duration_sec") or 0) <= args.max_duration]
    # 优先处理时长适中（20s~240s）的视频，训练覆盖面更广
    items.sort(key=lambda x: (x.get("split") != "val_blind", float(x.get("duration_sec") or 0)))
    if args.limit > 0:
        items = items[:args.limit]

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    workers = max(1, int(args.workers))
    print(f"[build_dataset] 目标={len(items)} 支视频 (split={args.split}, quality={args.quality}, workers={workers}, out={out_root})", flush=True)
    t_all = time.perf_counter()
    ok_cnt = cached_cnt = err_cnt = 0

    def _log_res(i: int, res: dict):
        nonlocal ok_cnt, cached_cnt, err_cnt
        st = res["status"]
        if st == "ok":
            ok_cnt += 1
            print(f"  [{i}/{len(items)}] OK {res['split']:9s} {res['name']} ({res['frames']}f, {res['axes']}ax, {res['sec']}s)", flush=True)
        elif st == "cached":
            cached_cnt += 1
            if i % 15 == 0 or i == len(items):
                print(f"  [{i}/{len(items)}] CACHED {res['split']:9s} {res['name']}", flush=True)
        else:
            err_cnt += 1
            print(f"  [{i}/{len(items)}] SKIP({st}) {res['name']}", flush=True)

    if workers <= 1:
        for i, item in enumerate(items, 1):
            try:
                _log_res(i, process_one(item, out_root, quality=args.quality, force=args.force))
            except Exception as exc:
                err_cnt += 1
                print(f"  [{i}/{len(items)}] ERR {item.get('name')}: {exc}", flush=True)
    else:
        done_i = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(process_one, it, out_root, args.quality, args.force): it for it in items}
            for fut in as_completed(futs):
                done_i += 1
                it = futs[fut]
                try:
                    _log_res(done_i, fut.result())
                except Exception as exc:
                    err_cnt += 1
                    print(f"  [{done_i}/{len(items)}] ERR {it.get('name')}: {exc}", flush=True)

    print(f"[build_dataset] 完成：新增={ok_cnt}, 复用缓存={cached_cnt}, 跳过/失败={err_cnt}, 总耗时={time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
