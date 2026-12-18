"""funscript 关联与解析。

一个视频可能对应多个 funscript（多轴）。有两种形态：
  1. 多文件：xxx.funscript（主轴）、xxx.r0.funscript（附加轴）… 文件名后缀 = 轴
  2. 单文件多轴：一个 .funscript 内同时含多个轴轨道，必须按内容判断

命名约定：
    xxx.funscript            → 主轴
    xxx.twist.funscript      → 附加轴

轴数按「文件内容」判断，不按文件数量：
  - 单文件里若检测到多个轴轨道 → 算多轴
  - 多文件 → 一定是多轴
"""

from __future__ import annotations

import json
from pathlib import Path

EXT = ".funscript"

# 键名/自然轴名 -> 标准 TCode v0.3 六轴映射（与 osr.py / funscript_tool.html / Funscript 1.1 标准完全一致）：
#   L0 = 上下 (stroke / heave / main)
#   L1 = 前后 (surge)
#   L2 = 左右 (sway)
#   R0 = 扭转 (twist / yaw)
#   R1 = 侧倾 (roll)
#   R2 = 俯仰 (pitch)
AXIS_ALIASES = {
    # 主轴 / 上下（stroke、heave、main）
    "actions": "L0", "l0": "L0", "stroke": "L0", "main": "L0", "heave": "L0",
    # 前后（surge）
    "l1": "L1", "surge": "L1",
    # 左右（sway）
    "l2": "L2", "sway": "L2",
    # 扭转（twist / yaw）
    "r0": "R0", "twist": "R0", "yaw": "R0",
    # 侧倾（roll）
    "r1": "R1", "roll": "R1",
    # 俯仰（pitch）
    "r2": "R2", "pitch": "R2",
    "v0": "V0", "v1": "V1",
}


def find_for(video_path: str | Path) -> list[tuple[str, Path]]:
    """找某视频关联的 funscript 文件，返回 [(axis, path)]，main 排最前。"""
    video = Path(video_path)
    stem = video.stem
    folder = video.parent
    if not stem or not folder.is_dir():
        return []
    prefix = (stem + ".").lower()
    try:
        entries = list(folder.iterdir())
    except OSError:
        return []

    found: list[tuple[str, Path]] = []
    for p in entries:
        if not p.is_file():
            continue
        low = p.name.lower()
        if not low.endswith(EXT) or not low.startswith(prefix):
            continue
        mid = p.name[len(stem) + 1 : -len(EXT)]
        axis = mid if mid else "main"
        found.append((axis, p))

    found.sort(key=lambda x: (x[0] != "main", x[0].lower()))
    return found


def _is_action_list(v) -> bool:
    """判断某个值是否是「动作轨道」：非空数组、元素是 {at/pos} 或 {time/value} 或 {t/p}。"""
    if not isinstance(v, list) or not v:
        return False
    first = v[0]
    if not isinstance(first, dict):
        return False
    has_t = ("at" in first) or ("time" in first) or ("t" in first)
    has_p = ("pos" in first) or ("value" in first) or ("p" in first)
    return has_t and has_p


def _axis_name(key: str) -> str:
    """把键名映射成标准轴名；未知键名原样返回（仍算一个独立轴）。"""
    k = key.lower().strip()
    if k in AXIS_ALIASES:
        return AXIS_ALIASES[k]
    if k.startswith("actions_"):
        suffix = k[len("actions_"):].lower().strip()
        return AXIS_ALIASES.get(suffix, suffix)
    return k


def _norm_action(a) -> list[int] | None:
    if not isinstance(a, dict):
        return None
    at = a.get("at", a.get("time", a.get("t")))
    pos = a.get("pos", a.get("value", a.get("p")))
    if at is None or pos is None:
        return None
    try:
        return [int(at), int(pos)]
    except (TypeError, ValueError):
        return None


def _iter_embedded_axes(data: dict) -> list[tuple[str, list]]:
    """统一提取单文件 JSON 内的全部轴轨道（兼容 Funscript 1.1 axes 数组、actions_* 键及嵌套字典）。"""
    found: list[tuple[str, list]] = []
    if not isinstance(data, dict):
        return found

    # 1) 顶层动作数组（如 actions、actions_pitch、L0、pitch 等）
    for key, val in data.items():
        if key in ("metadata", "axes", "chapters", "bookmarks"):
            continue
        if _is_action_list(val):
            ax = _axis_name(key).upper()
            if ax:
                found.append((ax, val))

    # 2) Funscript 1.1 标准内嵌多轴：{"axes": [{"id": "L1", "actions": [...]}, ...]}
    raw_axes = data.get("axes")
    if isinstance(raw_axes, list):
        for item in raw_axes:
            if not isinstance(item, dict):
                continue
            raw_id = item.get("id") or item.get("axis") or item.get("name")
            acts = item.get("actions")
            if raw_id and _is_action_list(acts):
                ax = _axis_name(str(raw_id)).upper()
                if ax:
                    found.append((ax, acts))
    elif isinstance(raw_axes, dict):
        # 兼容 {"axes": {"L1": [...], "R2": {"actions": [...]}}}
        for raw_id, item in raw_axes.items():
            acts = item.get("actions") if isinstance(item, dict) else item
            if _is_action_list(acts):
                ax = _axis_name(str(raw_id)).upper()
                if ax:
                    found.append((ax, acts))
    return found


def detect_axes(data) -> list[str]:
    """从解析后的 JSON 判断里面有哪些轴（按内容，兼容多文件与单文件内嵌多轴）。"""
    axes: list[str] = []
    if isinstance(data, list):
        # 情况 F：顶层就是动作数组，每个动作带 axis
        for a in data:
            if isinstance(a, dict) and a.get("axis"):
                ax = _axis_name(str(a["axis"])).upper()
                if ax and ax not in axes:
                    axes.append(ax)
        return axes
    if not isinstance(data, dict):
        return []

    for ax, _ in _iter_embedded_axes(data):
        if ax not in axes:
            axes.append(ax)

    # metadata.axes 做补充（仅在没有实际数组时兜底）
    if not axes:
        meta = data.get("metadata")
        if isinstance(meta, dict) and isinstance(meta.get("axes"), list):
            for a in meta["axes"]:
                ax = _axis_name(str(a)).upper()
                if ax and ax not in axes:
                    axes.append(ax)
    return axes


def _extract_actions(data, axis: str | None = None) -> list[list[int]]:
    """从 data 里取某个轴的动作列表（axis=None 取第一个动作轨道）。"""
    target = axis.upper() if axis else None
    if isinstance(data, list):
        out = []
        for a in data:
            ax = _axis_name(str(a.get("axis", ""))).upper() if isinstance(a, dict) else ""
            if target is None or ax == target:
                n = _norm_action(a)
                if n:
                    out.append(n)
        return out
    if not isinstance(data, dict):
        return []

    chosen = None
    for ax, val in _iter_embedded_axes(data):
        if target is None or ax == target:
            chosen = val
            break
    if chosen is None:
        return []
    out = []
    for a in chosen:
        n = _norm_action(a)
        if n:
            out.append(n)
    # 保证按时间戳升序并去除完全重复的时间戳（保留后者）
    if len(out) >= 2 and any(out[i][0] <= out[i - 1][0] for i in range(1, len(out))):
        out.sort(key=lambda x: x[0])
        dedup: list[list[int]] = []
        for pt in out:
            if dedup and dedup[-1][0] == pt[0]:
                dedup[-1] = pt
            else:
                dedup.append(pt)
        out = dedup
    return out


def _stats(acts: list[list[int]]) -> dict:
    count = len(acts)
    duration = acts[-1][0] - acts[0][0] if count >= 2 else 0
    speed = 0.0
    if count >= 2 and duration > 0:
        total = sum(abs(acts[i][1] - acts[i - 1][1]) for i in range(1, count))
        speed = total / (duration / 1000.0)
    return {"count": count, "duration_ms": duration, "speed": round(speed, 1)}


def parse(path: str | Path, max_actions: int | None = None) -> dict:
    """解析一个 funscript 文件，返回其内部轴 + 主轴动作。

    返回字段：
      axes       检测到的轴列表（按内容）
      actions    主轴（优先 L0）的动作，供画曲线
      count      主轴动作数
      duration_ms / speed  主轴统计
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"axes": [], "actions": [], "count": 0, "duration_ms": 0, "speed": 0.0}

    axes = detect_axes(data)
    main_axis = "L0" if "L0" in axes else (axes[0] if axes else None)
    acts = _extract_actions(data, main_axis)

    stats = _stats(acts)
    out_actions = acts
    if max_actions and len(acts) > max_actions:
        step = len(acts) / max_actions
        out_actions = [acts[int(i * step)] for i in range(max_actions)]

    return {
        "axes": axes,
        "actions": out_actions,
        "count": stats["count"],
        "duration_ms": stats["duration_ms"],
        "speed": stats["speed"],
    }


def parse_tracks(path: str | Path) -> dict[str, list[list[int]]]:
    """解析文件，返回 {axis: [actions]} 全部轴轨道。"""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}
    tracks: dict[str, list[list[int]]] = {}
    for ax in detect_axes(data):
        acts = _extract_actions(data, ax)
        if acts:
            tracks[ax] = acts
    return tracks


def load_video_tracks(video_path: str | Path) -> dict:
    """统一加载某视频关联的全部轴轨道（兼容多文件独立轴、单文件内嵌 axes、以及两者并存）。

    去重优先级：若某标准轴同时存在于独立文件（如 xxx.pitch.funscript）与主文件内嵌 axes 中，
    优先采用独立文件（便于用户在编辑器中单轴修改覆盖），未覆盖的轴由主文件内嵌轨道补齐。
    返回：
      {
        "mode": "none" | "single" | "multifile" | "embedded" | "hybrid",
        "files": [str, ...],
        "tracks": {"L0": [[at, pos], ...], "L1": ..., ...},
      }
    """
    files = find_for(video_path)
    if not files:
        return {"mode": "none", "files": [], "tracks": {}}

    tracks: dict[str, list[list[int]]] = {}
    has_sidecar = False
    has_embedded_extra = False

    # 先读主文件（含可能的单文件内嵌多轴）
    for axis_from_name, p in files:
        if axis_from_name == "main":
            tmap = parse_tracks(p)
            if any(k != "L0" for k in tmap):
                has_embedded_extra = True
            tracks.update(tmap)

    # 再读独立轴文件（覆盖主文件同轴内嵌数据，避免双份重复）
    for axis_from_name, p in files:
        if axis_from_name and axis_from_name != "main":
            tmap = parse_tracks(p)
            acts = tmap.get("L0") or (next(iter(tmap.values())) if tmap else None)
            if acts:
                has_sidecar = True
                std_ax = _axis_name(axis_from_name).upper()
                tracks[std_ax] = acts

    if not tracks:
        return {"mode": "none", "files": [str(p) for _, p in files], "tracks": {}}

    if has_sidecar and has_embedded_extra:
        mode = "hybrid"
    elif has_sidecar:
        mode = "multifile"
    elif has_embedded_extra:
        mode = "embedded"
    else:
        mode = "single"

    # 按标准六轴顺序排列
    order = {"L0": 0, "L1": 1, "L2": 2, "R0": 3, "R1": 4, "R2": 5}
    ordered = dict(sorted(tracks.items(), key=lambda kv: (order.get(kv[0], 99), kv[0])))
    return {
        "mode": mode,
        "files": [str(p) for _, p in files],
        "tracks": ordered,
    }


def scan(video_path: str | Path) -> dict:
    """扫描并返回概要：轴数按「文件内容」统计（不按文件数量）。"""
    files = find_for(video_path)
    all_axes: list[str] = []
    detail = []
    for axis_from_name, p in files:
        info = parse(p)
        if axis_from_name and axis_from_name != "main":
            # 带轴后缀的文件：轴名以文件名后缀为准（内容 actions 一律是 L0）
            inner = [_axis_name(axis_from_name)]
        else:
            # 主文件：可能是单文件多轴（按内容），否则主轴 L0
            inner = info["axes"] or ["L0"]
        for ax in inner:
            if ax not in all_axes:
                all_axes.append(ax)
        detail.append({
            "axis": axis_from_name,
            "path": str(p),
            "count": info["count"],
            "duration_ms": info["duration_ms"],
            "speed": info["speed"],
            "axes": inner,
        })
    return {"count": len(all_axes), "axes": all_axes, "files": detail}


def level(count: int) -> str:
    """把轴数归到 none / single / multi。"""
    if count <= 0:
        return "none"
    if count == 1:
        return "single"
    return "multi"


def validate(path: str | Path) -> dict:
    """校验一个 funscript 是否正确。

    返回 {ok, errors, warnings, axes, count}：
      errors   —— 致命错误（无法解析 / 无轨道 / 越界 / 负时间戳）
      warnings —— 可容忍问题（时间戳非递增、空轨道）
    """
    p = Path(path)
    errors: list[str] = []
    warnings: list[str] = []
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as e:
        return {"ok": False, "errors": [f"读取失败：{e}"], "warnings": [], "axes": [], "count": 0}
    try:
        json.loads(raw)
    except json.JSONDecodeError as e:
        return {"ok": False, "errors": [f"JSON 解析失败：{e}"], "warnings": [], "axes": [], "count": 0}

    tracks = parse_tracks(p)
    if not tracks:
        return {"ok": False, "errors": ["没有检测到任何动作轨道"], "warnings": [], "axes": [], "count": 0}

    total = 0
    for ax, acts in tracks.items():
        if not acts:
            warnings.append(f"轴 {ax} 动作列表为空")
            continue
        total += len(acts)
        prev_at: int | None = None
        for at, pos in acts:
            if at < 0:
                errors.append(f"轴 {ax} 含负时间戳 {at}ms")
            if pos < 0 or pos > 100:
                errors.append(f"轴 {ax} 含越界位置 {pos}（应在 0~100）")
            if prev_at is not None and at < prev_at:
                warnings.append(f"轴 {ax} 时间戳非递增（{prev_at} -> {at}ms）")
            prev_at = at

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "axes": list(tracks.keys()),
        "count": total,
    }


def merge(video_path: str | Path, out_path: str | Path) -> dict:
    """把视频的多轴脚本合并成单个多轴 funscript（脚本输出）。

    输出格式：{"actions": [...], "actions_pitch": [...], "actions_roll": [...], ...}
    主文件（xxx.funscript）作为 actions，带轴后缀的文件作为 actions_<轴名>。
    """
    files = find_for(video_path)
    if not files:
        return {"ok": False, "error": "没有找到关联脚本"}
    merged: dict = {}
    axes: list[str] = []
    errors: list[str] = []
    for axis_from_name, fp in files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as e:
            errors.append(f"{axis_from_name}: {e}")
            continue
        actions = data.get("actions", [])
        if axis_from_name == "main":
            merged["actions"] = actions
            axes.append("L0")
        else:
            merged[f"actions_{axis_from_name}"] = actions
            axes.append(_axis_name(axis_from_name))
    if not merged:
        return {"ok": False, "error": "没有可合并的轨道", "errors": errors}
    out = Path(out_path)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    except OSError as e:
        return {"ok": False, "error": f"写入失败：{e}", "path": str(out), "axes": axes}
    return {"ok": True, "path": str(out), "axes": axes, "count": len(axes), "errors": errors}
