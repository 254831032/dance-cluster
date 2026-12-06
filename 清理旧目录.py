"""清理旧孤儿缓存目录：只删除数据库 cache_dir 里已不再引用的目录。"""
import sys
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

from dancecluster.db import Store
from dancecluster.pipeline import db_path
from dancecluster.config import AppConfig, load_settings

cfg = AppConfig()
cfg.cache_dir = load_settings().get("cache_dir", "") or "E:/VamDiffCache"
root = Path(cfg.cache_dir)

store = Store(db_path(cfg))
keep = {str(Path(r["cache_dir"])) for r in store.conn.execute("SELECT cache_dir FROM videos").fetchall()}
store.close()

to_delete = []
freed = 0
for d in root.iterdir():
    if d.is_dir() and str(d) not in keep:
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        freed += size
        to_delete.append((d, size))

for d, _ in to_delete:
    shutil.rmtree(d, ignore_errors=True)

print(f"保留目录(数据库引用): {len(keep)}")
print(f"删除旧孤儿目录: {len(to_delete)} 个")
print(f"释放空间: {freed / 1024 / 1024 / 1024:.2f} GB")
