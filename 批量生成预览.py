"""并行批量生成静音预览 preview.mp4（3 路并发，跳过已生成）。"""
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

from dancecluster import ffmpeg
from dancecluster.db import Store
from dancecluster.pipeline import db_path
from dancecluster.config import AppConfig, load_settings

cfg = AppConfig()
cfg.cache_dir = load_settings().get("cache_dir", "") or "E:/VamDiffCache"
store = Store(db_path(cfg))
rows = store.all_videos()
store.close()

todo = []
for r in rows:
    p = Path(r["cache_dir"]) / "preview.mp4"
    if not p.exists() and Path(r["path"]).exists():
        todo.append(r)

print(f"需要生成 {len(todo)} 个预览（3 路并行）")

def gen(r):
    p = Path(r["cache_dir"]) / "preview.mp4"
    try:
        ffmpeg.extract_preview_video(r["path"], p, duration=cfg.clip.duration)
        return r["name"]
    except Exception as e:
        return None

n = 0
t0 = time.time()
with ThreadPoolExecutor(max_workers=3) as ex:
    for name in ex.map(gen, todo):
        n += 1
        if name:
            elapsed = time.time() - t0
            eta = elapsed / n * (len(todo) - n) if n else 0
            print(f"[{n}/{len(todo)}] {name[:36]}  (剩余约 {eta/60:.0f} 分钟)")
        else:
            print(f"[{n}/{len(todo)}] 失败")

print(f"完成: {n}/{len(todo)}")
