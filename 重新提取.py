"""重新提取 + 重新分组（处理迁移后标记为 pending 的重名冲突视频）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

from dancecluster import pipeline
from dancecluster.config import AppConfig, load_settings

cfg = AppConfig()
cfg.cache_dir = load_settings().get("cache_dir", "") or "E:/VamDiffCache"

records = pipeline.process_pending(cfg, with_pose=False)
print(f"重新提取: {len(records)} 个")
res = pipeline.group(records, cfg)
print("重新分组完成")
