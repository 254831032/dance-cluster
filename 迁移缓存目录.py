"""迁移缓存目录：从「按文件名」改为「完整路径哈希」。

- 唯一归属的旧目录：直接改名保留缓存（不用重新提取）；
- 重名冲突（多个视频共用一个旧目录，数据已污染）：标记重新提取。
"""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

from dancecluster.db import Store
from dancecluster.pipeline import db_path, _cache_dir
from dancecluster.config import AppConfig, load_settings

cfg = AppConfig()
cfg.cache_dir = load_settings().get("cache_dir", "") or "E:/VamDiffCache"

store = Store(db_path(cfg))
rows = store.conn.execute("SELECT id, path, cache_dir FROM videos").fetchall()

old_map = defaultdict(list)
for r in rows:
    old_map[r["cache_dir"]].append(r["id"])

moved = 0
unchanged = 0
reset_ids = []
for r in rows:
    old = Path(r["cache_dir"])
    new = _cache_dir(cfg, r["path"])
    if str(old) == str(new):
        unchanged += 1
        continue
    store.conn.execute("UPDATE videos SET cache_dir = ? WHERE id = ?", (str(new), r["id"]))
    if len(old_map[r["cache_dir"]]) == 1:
        # 唯一归属：改名保留缓存
        if old.exists() and not new.exists():
            try:
                old.rename(new)
                moved += 1
            except Exception:
                pass
        if not new.exists():
            reset_ids.append(r["id"])
    else:
        # 重名冲突：缓存已污染，重新提取
        reset_ids.append(r["id"])
store.conn.commit()

for vid in reset_ids:
    store.reset_video(vid)
store.conn.commit()
store.close()

print(f"总视频: {len(rows)}")
print(f"无需迁移: {unchanged}")
print(f"改名保留缓存: {moved}")
print(f"需重新提取(重名冲突/缓存缺失): {len(reset_ids)}")
