"""文件系统管理引擎（虚拟管理 + 直连真实磁盘操作）。

职责：
- 扫描已导入根目录（library_folders）形成真实目录树；
- 汇总每个视频的完整关联资产（视频本体、同级多轴 .funscript、源脚本备份、历史修订、
  媒体/AI/骨盆随动缓存占用及源文件缺失检测）；
- 提供安全的直连磁盘操作：
  1. 资源管理器定位（explorer /select）；
  2. 真实重命名（自动同步重命名同级所有 .funscript 与源脚本备份，并更新数据库）；
  3. 真实移动（自动同步移动同级 .funscript 与源脚本备份，并更新数据库）；
  4. 删除到 Windows 回收站（SHFileOperationW FOF_ALLOWUNDO，可恢复）；
  5. 伴生脚本单独导入/删除、缺失源文件重新关联、按项精准清理缓存。
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import funscript, scripts

_ILLEGAL_WIN_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_RESERVED_WIN_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

# 伴生缓存分类规则
_AI_CACHE_FILES = {"scriptgen_signals.npz", "scriptgen_meta.json"}
_PELVIS_CACHE_FILES = {"pelvis_signals.npz", "pelvis_gvhmr.npz", "pelvis_meta.json"}


def _norm_key(p: str | Path) -> str:
    try:
        return os.path.normcase(os.path.normpath(str(p)))
    except Exception:
        return str(p).lower()


def _validate_filename_part(name: str, label: str = "名称") -> str:
    clean = (name or "").strip().rstrip(".")
    if not clean:
        raise ValueError(f"{label}不能为空")
    if clean in {".", ".."} or _ILLEGAL_WIN_CHARS.search(clean):
        raise ValueError(f"{label}包含非法字符（不能含 \\ / : * ? \" < > |）")
    if clean.upper().split(".")[0] in _RESERVED_WIN_NAMES:
        raise ValueError(f"{label}不能使用 Windows 保留名称：{clean}")
    return clean


def _fmt_mtime(ts: float | None) -> str:
    if not ts:
        return ""
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return ""


def _dir_size_and_count(d: Path) -> tuple[int, int]:
    total = 0
    cnt = 0
    if not d.is_dir():
        return 0, 0
    try:
        for root, _dirs, files in os.walk(d):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                    cnt += 1
                except OSError:
                    pass
    except OSError:
        pass
    return total, cnt


# ---------- Windows 回收站 & 资源管理器定位 ----------
def send_to_recycle_bin(paths: list[str | Path]) -> list[str]:
    """将文件/目录移入 Windows 回收站（可恢复）。非 Windows 回退直接删除。"""
    existing = [str(Path(p).resolve()) for p in paths if p and Path(p).exists()]
    if not existing:
        return []
    if sys.platform != "win32":
        for p in existing:
            pp = Path(p)
            if pp.is_dir():
                shutil.rmtree(pp, ignore_errors=True)
            else:
                pp.unlink(missing_ok=True)
        return existing

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", wintypes.LPCWSTR),
            ("pTo", wintypes.LPCWSTR),
            ("fFlags", wintypes.WORD),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        ]

    FO_DELETE = 3
    FOF_SILENT = 0x0004
    FOF_NOCONFIRMATION = 0x0010
    FOF_ALLOWUNDO = 0x0040
    FOF_NOERRORUI = 0x0400

    joined = "\0".join(existing) + "\0\0"
    op = SHFILEOPSTRUCTW()
    op.hwnd = 0
    op.wFunc = FO_DELETE
    op.pFrom = joined
    op.pTo = None
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_NOERRORUI | FOF_SILENT
    rc = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if rc != 0:
        raise OSError(f"移入 Windows 回收站失败（错误码 {rc}），请检查文件是否被其他程序占用")
    return existing


def reveal_in_explorer(target_path: str | Path) -> bool:
    """在系统文件资源管理器中打开并高亮选中文件或打开目录。"""
    p = Path(target_path)
    if sys.platform == "win32":
        if p.is_file():
            subprocess.Popen(["explorer.exe", f"/select,{str(p)}"])
            return True
        if p.is_dir():
            subprocess.Popen(["explorer.exe", str(p)])
            return True
        if p.parent.is_dir():
            subprocess.Popen(["explorer.exe", str(p.parent)])
            return True
        return False
    target = p if p.is_dir() else p.parent
    if not target.is_dir():
        return False
    cmd = ["open", str(target)] if sys.platform == "darwin" else ["xdg-open", str(target)]
    subprocess.Popen(cmd)
    return True


# ---------- 缓存占用统计与精准清理 ----------
def _thumbs_for_video(cache_root: Path, video_id: int) -> list[Path]:
    tdir = cache_root / "thumbs"
    if not tdir.is_dir():
        return []
    return list(tdir.glob(f"{int(video_id)}_*"))


def _scan_thumbs_index(cache_root: Path) -> dict[int, tuple[int, int]]:
    """一次扫描 thumbs 目录，按 video_id 汇总缩略图字节数与数量（避免 N 次 glob）。"""
    out: dict[int, tuple[int, int]] = {}
    tdir = cache_root / "thumbs"
    if not tdir.is_dir():
        return out
    try:
        for entry in os.scandir(tdir):
            if not entry.is_file():
                continue
            name = entry.name
            us = name.find("_")
            if us <= 0:
                continue
            prefix = name[:us]
            if not prefix.isdigit():
                continue
            vid = int(prefix)
            try:
                sz = entry.stat().st_size
            except OSError:
                continue
            prev_sz, prev_cnt = out.get(vid, (0, 0))
            out[vid] = (prev_sz + sz, prev_cnt + 1)
    except OSError:
        pass
    return out


def inspect_video_cache_breakdown(
    cache_root: Path,
    row: dict,
    thumbs_index: dict[int, tuple[int, int]] | None = None,
) -> dict:
    """按类别统计单个视频的缓存占用（bytes + 文件数）。"""
    vid = int(row["id"])
    cd = Path(row["cache_dir"]) if row.get("cache_dir") else None
    ai_bytes = pelvis_bytes = media_bytes = 0
    ai_cnt = pelvis_cnt = media_cnt = 0

    if cd and cd.is_dir():
        try:
            for entry in os.scandir(cd):
                if not entry.is_file():
                    continue
                try:
                    sz = entry.stat().st_size
                except OSError:
                    continue
                fn = entry.name.lower()
                if fn in _AI_CACHE_FILES or fn.startswith("scriptgen"):
                    ai_bytes += sz
                    ai_cnt += 1
                elif fn in _PELVIS_CACHE_FILES or fn.startswith("pelvis"):
                    pelvis_bytes += sz
                    pelvis_cnt += 1
                else:
                    media_bytes += sz
                    media_cnt += 1
        except OSError:
            pass

    if thumbs_index is not None:
        tb, tc = thumbs_index.get(vid, (0, 0))
        media_bytes += tb
        media_cnt += tc
    else:
        for tf in _thumbs_for_video(cache_root, vid):
            try:
                media_bytes += tf.stat().st_size
                media_cnt += 1
            except OSError:
                pass

    hdir = scripts.history_dir_for(cache_root, vid)
    hist_bytes, _hist_files = _dir_size_and_count(hdir)
    hist_revs = len(scripts._load_manifest(cache_root, vid)) if hdir.is_dir() else 0

    return {
        "media_bytes": media_bytes,
        "media_count": media_cnt,
        "ai_bytes": ai_bytes,
        "ai_count": ai_cnt,
        "pelvis_bytes": pelvis_bytes,
        "pelvis_count": pelvis_cnt,
        "history_bytes": hist_bytes,
        "history_revs": hist_revs,
        "total_cache_bytes": media_bytes + ai_bytes + pelvis_bytes + hist_bytes,
    }


def clean_video_caches(cache_root: Path, rows: list[dict], scopes: list[str]) -> dict:
    """按指定范围（ai / pelvis / history / media）清理视频缓存，严格限制在 cache_root 内。"""
    allowed = {s for s in scopes if s in {"ai", "pelvis", "history", "media"}}
    if not allowed:
        return {"freed_bytes": 0, "deleted_files": 0, "touched_videos": 0}

    resolved_root = cache_root.resolve()
    freed = 0
    deleted = 0
    touched = 0

    def _safe_unlink(p: Path) -> int:
        try:
            p.resolve().relative_to(resolved_root)
        except Exception:
            return 0
        try:
            sz = p.stat().st_size if p.is_file() else 0
            p.unlink(missing_ok=True)
            return sz
        except OSError:
            return 0

    for row in rows:
        vid = int(row["id"])
        v_freed = 0
        cd = Path(row["cache_dir"]) if row.get("cache_dir") else None
        if cd and cd.is_dir():
            try:
                cd.resolve().relative_to(resolved_root)
                for entry in list(cd.iterdir()):
                    if not entry.is_file():
                        continue
                    fn = entry.name.lower()
                    is_ai = fn in _AI_CACHE_FILES or fn.startswith("scriptgen")
                    is_pelvis = fn in _PELVIS_CACHE_FILES or fn.startswith("pelvis")
                    if (is_ai and "ai" in allowed) or (is_pelvis and "pelvis" in allowed) or (not is_ai and not is_pelvis and "media" in allowed):
                        sz = _safe_unlink(entry)
                        if sz > 0 or not entry.exists():
                            v_freed += sz
                            deleted += 1
            except Exception:
                pass

        if "media" in allowed:
            for tf in _thumbs_for_video(cache_root, vid):
                sz = _safe_unlink(tf)
                if sz > 0 or not tf.exists():
                    v_freed += sz
                    deleted += 1

        if "history" in allowed:
            hdir = scripts.history_dir_for(cache_root, vid)
            if hdir.is_dir():
                try:
                    hdir.resolve().relative_to(resolved_root)
                    hb, hc = _dir_size_and_count(hdir)
                    shutil.rmtree(hdir, ignore_errors=True)
                    v_freed += hb
                    deleted += hc
                except Exception:
                    pass

        if v_freed > 0:
            freed += v_freed
            touched += 1

    return {"freed_bytes": freed, "deleted_files": deleted, "touched_videos": touched}


# ---------- 已导入根目录树 & 概览构建 ----------
def build_disk_tree(roots: list[str], videos: list[dict], max_depth: int = 4) -> list[dict]:
    """以 library_folders 为根构建真实目录树，并统计每个目录及其子目录内的已导入视频数。"""
    dir_direct: dict[str, int] = {}
    for v in videos:
        parent = str(Path(v["path"]).parent)
        k = _norm_key(parent)
        dir_direct[k] = dir_direct.get(k, 0) + 1

    ignore_names = {
        scripts.BACKUP_DIR.lower(), scripts.RECYCLE_DIR.lower(),
        "__pycache__", ".git", "$recycle.bin", "system volume information",
        "recovery", "windows", "program files", "program files (x86)",
    }

    # 预计算包含已导入视频的祖先路径集合，避免扫描无关海量磁盘子目录
    active_ancestors: set[str] = set()
    for v in videos:
        cur = Path(v["path"]).parent
        for _ in range(20):
            ck = _norm_key(cur)
            if ck in active_ancestors:
                break
            active_ancestors.add(ck)
            if cur.parent == cur:
                break
            cur = cur.parent

    def _walk_node(path_obj: Path, depth: int, is_root: bool, only_active: bool = False) -> dict:
        p_str = str(path_obj)
        k = _norm_key(p_str)
        exists = path_obj.is_dir()
        children: list[dict] = []
        sub_total = dir_direct.get(k, 0)
        if exists and depth < max_depth:
            try:
                entries = sorted(
                    (e for e in os.scandir(p_str) if e.is_dir(follow_symlinks=False)),
                    key=lambda e: e.name.lower(),
                )
                for e in entries:
                    low = e.name.lower()
                    if e.name.startswith(".") or e.name.startswith("$") or low in ignore_names:
                        continue
                    ek = _norm_key(e.path)
                    if only_active and ek not in active_ancestors:
                        continue
                    child = _walk_node(Path(e.path), depth + 1, False, only_active=only_active)
                    if only_active and child["total_count"] == 0:
                        continue
                    children.append(child)
                    sub_total += child["total_count"]
            except OSError:
                pass
        return {
            "path": p_str,
            "name": path_obj.name or p_str,
            "is_root": is_root,
            "exists": exists,
            "direct_count": dir_direct.get(k, 0),
            "total_count": sub_total,
            "children": children,
        }

    tree: list[dict] = []
    seen: set[str] = set()
    explicit_resolved: list[Path] = []
    for r in roots:
        rk = _norm_key(r)
        if rk in seen:
            continue
        seen.add(rk)
        rp = Path(r)
        try:
            explicit_resolved.append(rp.resolve())
        except Exception:
            explicit_resolved.append(rp)
        tree.append(_walk_node(rp, 0, True))

    # 若有已导入视频不在 library_folders 登记目录下（例如单文件导入或曾移除根目录），
    # 自动归并其真实父目录作为目录树根展示，避免「已导入目录」为空。
    extra_parents: list[Path] = []
    extra_seen: set[str] = set()
    for v in videos:
        parent = Path(v["path"]).parent
        pk = _norm_key(parent)
        if pk in extra_seen:
            continue
        under_explicit = False
        try:
            pres = parent.resolve()
        except Exception:
            pres = parent
        for er in explicit_resolved:
            try:
                pres.relative_to(er)
                under_explicit = True
                break
            except Exception:
                pass
        if not under_explicit:
            extra_seen.add(pk)
            extra_parents.append(parent)

    # 若 extra_parents 中某目录是另一个目录的子目录，则只以最上层目录为根避免重复展示
    extra_parents.sort(key=lambda p: len(p.parts))
    top_extra: list[Path] = []
    for ep in extra_parents:
        try:
            ep_res = ep.resolve()
        except Exception:
            ep_res = ep
        covered = False
        for tp in top_extra:
            try:
                ep_res.relative_to(tp.resolve())
                covered = True
                break
            except Exception:
                pass
        if not covered:
            top_extra.append(ep)

    for ep in top_extra:
        ek = _norm_key(ep)
        if ek in seen:
            continue
        seen.add(ek)
        # 反推盘符/外层目录时只展开含已导入视频的子目录，既极速又不混入无关系统文件夹
        node = _walk_node(ep, 0, True, only_active=True)
        node["inferred"] = True
        tree.append(node)

    return tree


def _parse_axes(raw) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw if x]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            v = json.loads(s)
            if isinstance(v, list):
                return [str(x) for x in v if x]
        except Exception:
            pass
        return [x.strip() for x in s.split(",") if x.strip()]
    return []


def build_overview(store, cache_root: Path) -> dict:
    """构建文件系统管理主视图所需的全部数据（轻量单次返回）。"""
    roots = store.list_folders()
    vfolders = store.list_virtual_folders()
    vf_map = store.video_virtual_folders()
    cat_map = store.video_categories()
    rows = store.list_videos_meta()
    thumbs_index = _scan_thumbs_index(cache_root)

    items: list[dict] = []
    total_video_bytes = 0
    total_cache_bytes = 0
    missing_count = 0
    with_script_count = 0
    with_ai_or_pelvis = 0

    for r in rows:
        vid = int(r["id"])
        p = Path(r["path"])
        exists = False
        size = 0
        mtime = ""
        mtime_ts = 0.0
        try:
            st = p.stat()
            exists = True
            size = int(st.st_size)
            mtime_ts = float(st.st_mtime)
            mtime = _fmt_mtime(mtime_ts)
        except OSError:
            missing_count += 1

        # 轻量扫描单视频缓存总计（共享一次扫描的 thumbs_index）
        cb = inspect_video_cache_breakdown(cache_root, r, thumbs_index=thumbs_index)
        total_video_bytes += size
        total_cache_bytes += cb["total_cache_bytes"]
        axes = _parse_axes(r.get("funscript_axes"))
        fs_cnt = int(r.get("funscript_count") or 0)
        if fs_cnt > 0:
            with_script_count += 1
        has_ai = cb["ai_bytes"] > 0
        has_pelvis = cb["pelvis_bytes"] > 0
        if has_ai or has_pelvis:
            with_ai_or_pelvis += 1

        items.append({
            "id": vid,
            "name": r["name"],
            "stem": p.stem,
            "ext": p.suffix.lower(),
            "path": r["path"],
            "dir": str(p.parent),
            "exists": exists,
            "size": size,
            "mtime": mtime,
            "mtime_ts": mtime_ts,
            "duration": float(r.get("duration") or 0.0),
            "width": int(r.get("width") or 0),
            "height": int(r.get("height") or 0),
            "fps": float(r.get("fps") or 0.0),
            "status": r.get("status") or "pending",
            "funscript_count": fs_cnt,
            "funscript_axes": axes,
            "vfolder_ids": vf_map.get(vid, []),
            "category_ids": cat_map.get(vid, []),
            "cache_bytes": cb["total_cache_bytes"],
            "ai_bytes": cb["ai_bytes"],
            "pelvis_bytes": cb["pelvis_bytes"],
            "history_bytes": cb["history_bytes"],
            "history_revs": cb["history_revs"],
            "media_bytes": cb["media_bytes"],
            "has_ai_cache": has_ai,
            "has_pelvis_cache": has_pelvis,
        })

    disk_tree = build_disk_tree(roots, items)
    return {
        "ok": True,
        "roots": roots,
        "disk_tree": disk_tree,
        "virtual_folders": vfolders,
        "items": items,
        "summary": {
            "total_videos": len(items),
            "total_video_bytes": total_video_bytes,
            "total_cache_bytes": total_cache_bytes,
            "missing_count": missing_count,
            "with_script_count": with_script_count,
            "without_script_count": len(items) - with_script_count,
            "with_ai_or_pelvis": with_ai_or_pelvis,
        },
    }


def inspect_video_assets(store, cache_root: Path, video_id: int) -> dict | None:
    """获取单个视频的完整资产详情（供右侧检查器展示与直连操作）。"""
    row = store.get_meta_by_id(int(video_id))
    if not row:
        return None
    p = Path(row["path"])
    exists = False
    size = 0
    mtime = ""
    try:
        st = p.stat()
        exists = True
        size = int(st.st_size)
        mtime = _fmt_mtime(st.st_mtime)
    except OSError:
        pass

    # 伴生 .funscript 列表
    companion_scripts: list[dict] = []
    script_bytes = 0
    if p.parent.is_dir():
        for axis, sp in funscript.find_for(p):
            try:
                sst = sp.stat()
                ssz = int(sst.st_size)
                smt = _fmt_mtime(sst.st_mtime)
            except OSError:
                ssz = 0
                smt = ""
            script_bytes += ssz
            companion_scripts.append({
                "axis": axis,
                "name": sp.name,
                "path": str(sp),
                "size": ssz,
                "mtime": smt,
            })

    # 源脚本备份目录
    bdir = scripts.backup_dir_for(p)
    b_bytes, b_cnt = _dir_size_and_count(bdir)
    cache_info = inspect_video_cache_breakdown(cache_root, row)
    hist_info = scripts.list_history(cache_root, int(video_id), row["path"])

    return {
        "ok": True,
        "id": int(row["id"]),
        "name": row["name"],
        "stem": p.stem,
        "ext": p.suffix,
        "path": row["path"],
        "dir": str(p.parent),
        "exists": exists,
        "size": size,
        "mtime": mtime,
        "duration": float(row.get("duration") or 0.0),
        "width": int(row.get("width") or 0),
        "height": int(row.get("height") or 0),
        "fps": float(row.get("fps") or 0.0),
        "status": row.get("status") or "pending",
        "vfolder_ids": store.video_virtual_folders_for(int(video_id)),
        "scripts": companion_scripts,
        "script_bytes": script_bytes,
        "source_backup": {
            "exists": bdir.is_dir() and b_cnt > 0,
            "path": str(bdir),
            "count": b_cnt,
            "bytes": b_bytes,
        },
        "history": {
            "count": len(hist_info.get("revisions", [])),
            "bytes": cache_info["history_bytes"],
            "revisions": hist_info.get("revisions", [])[:15],
        },
        "cache": cache_info,
    }


# ---------- 直连真实文件操作 ----------
def _sync_funscript_meta(store, video_id: int, video_path: str | Path) -> dict:
    files = funscript.find_for(video_path)
    axes = [a for a, _ in files]
    store.set_funscript(int(video_id), len(files), axes)
    return {"count": len(files), "axes": axes}


def rename_video_and_companions(store, video_id: int, new_stem: str) -> dict:
    """真实重命名视频本体，并同步重命名同级全部伴生 .funscript 与源脚本备份目录。"""
    row = store.get_meta_by_id(int(video_id))
    if not row:
        raise FileNotFoundError("视频不存在")
    old_v = Path(row["path"])
    if not old_v.is_file():
        raise FileNotFoundError(f"原视频文件不存在，无法重命名：{old_v}")

    clean_stem = _validate_filename_part(new_stem, "新文件名")
    # 若用户不小心带了原扩展名，去掉重复扩展名
    if old_v.suffix and clean_stem.lower().endswith(old_v.suffix.lower()):
        clean_stem = clean_stem[: -len(old_v.suffix)].strip()
        clean_stem = _validate_filename_part(clean_stem, "新文件名")

    new_v = old_v.with_name(clean_stem + old_v.suffix)
    if _norm_key(new_v) == _norm_key(old_v):
        return {"id": int(video_id), "path": str(old_v), "name": old_v.name, "renamed_scripts": []}
    if new_v.exists():
        raise FileExistsError(f"目标文件已存在：{new_v.name}")

    siblings = funscript.find_for(old_v)
    script_pairs: list[tuple[Path, Path]] = []
    for _axis, sp in siblings:
        rest = sp.name[len(old_v.stem):]  # 保留原 .surge.funscript / .funscript 后缀
        dst_sp = sp.with_name(clean_stem + rest)
        if dst_sp.exists() and _norm_key(dst_sp) != _norm_key(sp):
            raise FileExistsError(f"目标伴生脚本已存在：{dst_sp.name}")
        script_pairs.append((sp, dst_sp))

    old_bdir = scripts.backup_dir_for(old_v)
    new_bdir = scripts.backup_dir_for(new_v)
    move_bdir = old_bdir.is_dir() and not new_bdir.exists()

    moved: list[tuple[Path, Path]] = []
    try:
        old_v.rename(new_v)
        moved.append((old_v, new_v))
        for src_sp, dst_sp in script_pairs:
            src_sp.rename(dst_sp)
            moved.append((src_sp, dst_sp))
        if move_bdir:
            old_bdir.rename(new_bdir)
            moved.append((old_bdir, new_bdir))
        store.update_video_path(int(video_id), str(new_v))
        _sync_funscript_meta(store, int(video_id), new_v)
    except Exception:
        # 任一步骤失败则逆序回滚磁盘改名，保证视频与脚本不失配
        for orig, dest in reversed(moved):
            try:
                if dest.exists() and not orig.exists():
                    dest.rename(orig)
            except Exception:
                pass
        raise

    return {
        "id": int(video_id),
        "path": str(new_v),
        "name": new_v.name,
        "renamed_scripts": [d.name for _, d in script_pairs],
    }


def move_videos_and_companions(store, video_ids: list[int], dest_dir: str | Path) -> dict:
    """真实移动视频及全部同级伴生 .funscript + 源脚本备份到目标目录，并同步数据库。"""
    dest = Path(dest_dir)
    if not dest.is_dir():
        raise FileNotFoundError(f"目标目录不存在：{dest}")

    moved_items: list[dict] = []
    errors: list[str] = []

    for vid in [int(x) for x in video_ids]:
        row = store.get_meta_by_id(vid)
        if not row:
            continue
        old_v = Path(row["path"])
        if not old_v.is_file():
            errors.append(f"{row['name']}：源文件缺失")
            continue
        if _norm_key(old_v.parent) == _norm_key(dest):
            continue
        new_v = dest / old_v.name
        if new_v.exists():
            errors.append(f"{row['name']}：目标目录已存在同名文件")
            continue

        siblings = funscript.find_for(old_v)
        script_pairs: list[tuple[Path, Path]] = []
        conflict = False
        for _axis, sp in siblings:
            dst_sp = dest / sp.name
            if dst_sp.exists():
                errors.append(f"{row['name']}：目标目录已存在脚本 {sp.name}")
                conflict = True
                break
            script_pairs.append((sp, dst_sp))
        if conflict:
            continue

        old_bdir = scripts.backup_dir_for(old_v)
        new_bdir = scripts.backup_dir_for(new_v)

        done_pairs: list[tuple[Path, Path]] = []
        try:
            shutil.move(str(old_v), str(new_v))
            done_pairs.append((old_v, new_v))
            for src_sp, dst_sp in script_pairs:
                shutil.move(str(src_sp), str(dst_sp))
                done_pairs.append((src_sp, dst_sp))
            if old_bdir.is_dir() and not new_bdir.exists():
                new_bdir.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(old_bdir), str(new_bdir))
                done_pairs.append((old_bdir, new_bdir))
            store.update_video_path(vid, str(new_v))
            _sync_funscript_meta(store, vid, new_v)
            moved_items.append({"id": vid, "path": str(new_v), "scripts": len(script_pairs)})
        except Exception as e:
            for orig, dst in reversed(done_pairs):
                try:
                    if dst.exists() and not orig.exists():
                        shutil.move(str(dst), str(orig))
                except Exception:
                    pass
            errors.append(f"{row['name']}：{e}")

    # 如果目标目录不在任何已导入根目录下，自动登记到 library_folders 避免视频在目录树里消失
    if moved_items:
        roots = store.list_folders()
        dest_res = dest.resolve()
        under_root = False
        for r in roots:
            try:
                dest_res.relative_to(Path(r).resolve())
                under_root = True
                break
            except Exception:
                pass
        if not under_root:
            store.add_folder(str(dest_res))

    return {"moved": moved_items, "errors": errors}


def create_real_subfolder(parent_dir: str | Path, name: str) -> str:
    parent = Path(parent_dir)
    if not parent.is_dir():
        raise FileNotFoundError(f"上级目录不存在：{parent}")
    clean = _validate_filename_part(name, "文件夹名称")
    target = parent / clean
    if target.exists():
        raise FileExistsError(f"目录已存在：{clean}")
    target.mkdir(parents=False, exist_ok=False)
    return str(target)


def delete_companion_script(store, video_id: int, script_path: str | Path) -> dict:
    """将指定伴生 .funscript 移入 Windows 回收站并同步更新数据库轴信息。"""
    row = store.get_meta_by_id(int(video_id))
    if not row:
        raise FileNotFoundError("视频不存在")
    v = Path(row["path"])
    target = Path(script_path)
    allowed = {_norm_key(sp): sp for _a, sp in funscript.find_for(v)}
    tk = _norm_key(target)
    if tk not in allowed:
        raise ValueError("该文件不是当前视频的伴生脚本，拒绝删除")
    send_to_recycle_bin([allowed[tk]])
    meta = _sync_funscript_meta(store, int(video_id), v)
    return {"deleted": allowed[tk].name, **meta}


def import_companion_scripts(store, video_id: int, src_paths: list[str | Path]) -> dict:
    """将外部 .funscript 复制到视频同级目录（单文件按主轴命名，多文件自动识别轴后缀）。"""
    row = store.get_meta_by_id(int(video_id))
    if not row:
        raise FileNotFoundError("视频不存在")
    v = Path(row["path"])
    if not v.parent.is_dir():
        raise FileNotFoundError(f"视频所在目录不存在：{v.parent}")

    axis_tokens = ("surge", "sway", "twist", "roll", "pitch", "l0", "l1", "l2", "r0", "r1", "r2", "vib", "vibe")
    copied: list[str] = []
    for raw in src_paths:
        sp = Path(raw)
        if not sp.is_file() or sp.suffix.lower() != ".funscript":
            continue
        # 识别轴后缀（如 foo.surge.funscript -> .surge）
        stem_no_ext = sp.stem
        parts = stem_no_ext.rsplit(".", 1)
        if len(parts) == 2 and parts[1].lower() in axis_tokens:
            suffix = "." + parts[1].lower()
            if suffix == ".l0":
                suffix = ""
        else:
            suffix = ""
        dst = v.parent / f"{v.stem}{suffix}.funscript"
        if _norm_key(sp) != _norm_key(dst):
            shutil.copy2(sp, dst)
        copied.append(dst.name)

    meta = _sync_funscript_meta(store, int(video_id), v)
    return {"copied": copied, **meta}


def relink_missing_video(store, video_id: int, new_path: str | Path) -> dict:
    """将源文件缺失的视频重新关联到新的本地视频路径（保留虚拟目录/分类/历史）。"""
    np = Path(new_path)
    if not np.is_file():
        raise FileNotFoundError(f"所选视频文件不存在：{np}")
    res = store.update_video_path(int(video_id), str(np))
    meta = _sync_funscript_meta(store, int(video_id), np)
    return {**res, **meta}


def delete_videos_with_mode(store, cache_root: Path, video_ids: list[int], mode: str = "library_only") -> dict:
    """删除视频：library_only（仅移出库+清缓存）或 recycle（源文件+伴生脚本进回收站+移出库+清缓存）。"""
    ids = [int(x) for x in video_ids]
    if not ids:
        return {"deleted_ids": [], "recycled": [], "freed_cache_bytes": 0}
    meta_map = store.get_meta_by_ids(ids)
    rows = [meta_map[i] for i in ids if i in meta_map]

    recycled: list[str] = []
    if mode == "recycle":
        to_recycle: list[Path] = []
        for r in rows:
            vp = Path(r["path"])
            if vp.exists():
                to_recycle.append(vp)
            for _axis, sp in funscript.find_for(vp):
                if sp.exists():
                    to_recycle.append(sp)
            bdir = scripts.backup_dir_for(vp)
            if bdir.is_dir():
                to_recycle.append(bdir)
        recycled = send_to_recycle_bin(to_recycle)
    else:
        for r in rows:
            try:
                if not scripts.has_source(r["path"]):
                    recycled.extend(str(x) for x in scripts.recycle_sibling_scripts(r["path"]))
            except Exception:
                pass

    # 清理全部应用内缓存 + 历史备份
    c_res = clean_video_caches(cache_root, rows, ["ai", "pelvis", "history", "media"])
    # 清理空视频缓存子目录
    resolved_root = cache_root.resolve()
    for r in rows:
        cd = Path(r["cache_dir"]) if r.get("cache_dir") else None
        if cd and cd.is_dir():
            try:
                cd.resolve().relative_to(resolved_root)
                shutil.rmtree(cd, ignore_errors=True)
            except Exception:
                pass

    store.delete_videos(ids)
    return {
        "deleted_ids": ids,
        "recycled": recycled,
        "freed_cache_bytes": c_res["freed_bytes"],
    }
