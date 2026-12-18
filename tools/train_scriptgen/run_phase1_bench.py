"""Phase 1 端到端基准评测脚本：在黄金盲测集上实测生成耗时、烘焙耗时及 6 轴量化得分。"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dancecluster import funscript  # noqa: E402
from dancecluster.scriptgen import baker, runtime, service  # noqa: E402
from tools.train_scriptgen import eval_metrics as em  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="运行 Phase 1 多轴生成管线量化盲测")
    ap.add_argument(
        "--manifest",
        type=str,
        default=str(ROOT_DIR / "tools" / "train_scriptgen" / "benchmark_manifest.json"),
    )
    ap.add_argument("--limit", type=int, default=5, help="评测盲测集视频数量（0 表示全部 val_blind）")
    ap.add_argument("--preset", type=str, default="dance")
    ap.add_argument(
        "--cache-root",
        type=str,
        default=str(ROOT_DIR / "tools" / "train_scriptgen" / "_bench_cache"),
    )
    args = ap.parse_args()

    print("=== Hardware Status ===")
    hw = runtime.hardware_status()
    print(json.dumps(hw, ensure_ascii=False, indent=2))

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    val_items = [it for it in manifest["items"] if it["split"] == "val_blind"]
    if args.limit > 0:
        val_items = val_items[: args.limit]

    cache_root = Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    results = []
    for idx, it in enumerate(val_items, 1):
        vp = Path(it["video_path"])
        cdir = cache_root / f"v_{idx:03d}_{vp.stem[:32]}"
        gt_bundle = funscript.load_video_tracks(vp)
        gt_tracks = gt_bundle["tracks"]

        params = baker.BakeParams.from_preset(args.preset)
        t0 = time.perf_counter()
        gen = service.generate_for_video(vp, cache_dir=cdir, params=params, analysis_fps=30.0)
        dt = time.perf_counter() - t0

        # 同时测试反转 L0 是否明显更优（用于诊断不同拍摄视角下上下极性约定）
        params_inv = baker.BakeParams.from_preset(args.preset, invert_l0=True)
        tracks_inv = service.bake_from_cache(cdir, params=params_inv)

        ev_norm = em.evaluate_prediction(gen["tracks"], gt_tracks, shot_cuts_ms=gen["shot_cuts_ms"])
        ev_inv = em.evaluate_prediction(tracks_inv, gt_tracks, shot_cuts_ms=gen["shot_cuts_ms"])

        print(
            f"[{idx}/{len(val_items)}] {vp.name} ({it['duration_sec']:.0f}s, {it['width']}x{it['height']})\n"
            f"  time={dt:.2f}s (bake={gen['bake_ms']:.1f}ms), shots={gen['num_shots']}, bpm={gen['tempo_bpm']:.1f}\n"
            f"  L0 F1={ev_norm['l0_f1']:.3f} (inv={ev_inv['l0_f1']:.3f}) | "
            f"L0 r={ev_norm['l0_pearson_r']:.3f} | "
            f"Sec r={ev_norm['secondary_pearson_r_mean']} | Sec dir={ev_norm['secondary_direction_acc_mean']} | "
            f"cut_spike={ev_norm['l0_cut_spike_rate']:.3f} | safety={ev_norm['all_axes_safety_pass']}"
        )
        results.append({
            "name": vp.name,
            "duration_sec": it["duration_sec"],
            "elapsed_sec": round(dt, 2),
            "bake_ms": gen["bake_ms"],
            "num_shots": gen["num_shots"],
            "eval": ev_norm,
            "eval_inverted_l0": {"l0_f1": ev_inv["l0_f1"], "l0_pearson_r": ev_inv["l0_pearson_r"]},
        })

    if results:
        mean_f1 = float(np.mean([r["eval"]["l0_f1"] for r in results]))
        best_polarity_f1 = float(np.mean([max(r["eval"]["l0_f1"], r["eval_inverted_l0"]["l0_f1"]) for r in results]))
        mean_bake = float(np.mean([r["bake_ms"] for r in results]))
        all_safe = all(r["eval"]["all_axes_safety_pass"] for r in results)
        max_cut_spike = max(r["eval"]["l0_cut_spike_rate"] for r in results)
        print("\n=== Summary ===")
        print(
            f"Videos={len(results)} | Mean L0 F1={mean_f1:.3f} (best-polarity={best_polarity_f1:.3f}) | "
            f"Mean Bake={mean_bake:.1f}ms | CutSpikeMax={max_cut_spike:.3f} | AllSafetyPass={all_safe}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
