"""视频自动生成多轴 Funscript (6-DOF) 生产引擎包。"""

from . import baker, calibrator, pelvis_tracker
from .baker import BakeParams, STD_AXES, bake_signals
from .runtime import hardware_status
from .service import (
    analyze_video,
    bake_from_cache,
    generate_for_video,
    has_valid_cache,
    signals_cache_path,
    tracks_to_funscript_files,
)

__all__ = [
    "baker",
    "BakeParams",
    "STD_AXES",
    "bake_signals",
    "hardware_status",
    "analyze_video",
    "bake_from_cache",
    "generate_for_video",
    "has_valid_cache",
    "signals_cache_path",
    "tracks_to_funscript_files",
]
