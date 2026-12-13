"""脚本管理：源脚本备份、关联、激活（原子替换）。

安全原则：
- 源脚本 master 放在「视频目录/源脚本备份/<视频名>/」，只读，永不写删。
- 视频同级的 xxx.funscript 系列永远是「工作副本」，可随时覆盖/删除。
- 激活 = 从 master 复制到临时文件 + 原子替换，中途失败不会损坏现有文件。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import funscript

BACKUP_DIR = "源脚本备份"
RECYCLE_DIR = "待回收脚本"
MAX_HISTORY_REVISIONS = 50


def backup_dir_for(video_path: str | Path) -> Path:
    """源脚本备份目录：<视频目录>/源脚本备份/<视频名>/"""
    v = Path(video_path)
    return v.parent / BACKUP_DIR / v.stem


def _axis_suffix(axis: str) -> str:
    """备份文件名里的轴 -> 同级文件后缀。main -> 无后缀，r0 -> .r0。"""
    return "" if axis == "main" else axis


def source_files(video_path: str | Path) -> list[tuple[str, Path]]:
    """源脚本备份目录里已有的轴文件 [(axis, path)]。"""
    d = backup_dir_for(video_path)
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.glob("*.funscript")):
        out.append((p.stem, p))
    return out


def has_source(video_path: str | Path) -> bool:
    return bool(source_files(video_path))


def ensure_source_backup(video_path: str | Path) -> bool:
    """若视频有脚本且尚未备份，则复制进备份目录（唯一一次写 master）。

    返回 True 表示本次创建了备份；已存在则返回 False（master 不可覆盖）。
    """
    v = Path(video_path)
    if has_source(v):
        return False
    files = funscript.find_for(v)
    if not files:
        return False
    d = backup_dir_for(v)
    try:
        d.mkdir(parents=True, exist_ok=True)
        for axis, src in files:
            dst = d / f"{axis}.funscript"
            if not dst.exists():
                shutil.copy2(src, dst)
    except OSError:
        return False  # 源目录只读等情况：备份失败但不影响激活回退
    return True


def import_source(video_path: str | Path, script_path: str | Path) -> bool:
    """把外部 funscript 复制进备份目录作为源（对无脚本视频）。"""
    v = Path(video_path)
    src = Path(script_path)
    if not src.is_file():
        raise FileNotFoundError(f"脚本文件不存在：{src}")
    d = backup_dir_for(v)
    if has_source(v):
        raise FileExistsError("该视频已有源脚本，不能重复导入")
    d.mkdir(parents=True, exist_ok=True)
    # 单文件导入默认当作主轴
    shutil.copy2(src, d / "main.funscript")
    return True


def _sibling_targets(video_path: str | Path) -> list[tuple[str, Path]]:
    """返回该视频同级的所有脚本文件（匹配前缀），用于识别要清理的旧文件。"""
    v = Path(video_path)
    return funscript.find_for(v)


def activate(video_path: str | Path, source_video_path: str | Path) -> bool:
    """把 source 的源脚本复制到 video 同级（原子替换 + 清理旧轴文件）。

    source 的 master 只读；video 同级的旧脚本会被替换/清理（它们是工作副本）。
    """
    v = Path(video_path)
    src_dir = backup_dir_for(source_video_path)
    if not src_dir.is_dir():
        # 备份目录不存在（还没备份 / 源目录只读建不了），先尝试现场备份
        try:
            ensure_source_backup(source_video_path)
        except Exception:
            pass
    if src_dir.is_dir():
        src_axes = [(p.stem, p) for p in sorted(src_dir.glob("*.funscript"))]
    else:
        # 备份建不出来时，直接回退用源视频同级的脚本文件
        src_axes = funscript.find_for(source_video_path)
    if not src_axes:
        raise FileNotFoundError(f"源脚本不存在：{source_video_path}")

    stem = v.stem
    new_targets: set[Path] = set()
    temps: list[tuple[Path, Path]] = []
    try:
        for axis, p in src_axes:
            suffix = _axis_suffix(axis)
            target = v.with_name(stem + (f".{suffix}" if suffix else "") + ".funscript")
            tmp = v.with_name(target.name + ".tmp")
            shutil.copy2(p, tmp)
            temps.append((tmp, target))
            new_targets.add(target)
        # 统一原子替换
        for tmp, target in temps:
            tmp.replace(target)
    except PermissionError as e:
        for tmp, _ in temps:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
        raise PermissionError(f"目标目录没有写入权限，无法激活脚本：{v.parent}") from e
    except Exception:
        for tmp, _ in temps:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
        raise

    # 清理本次未覆盖的旧轴文件（工作副本，可安全删）
    for _, old in _sibling_targets(v):
        if old not in new_targets:
            try:
                old.unlink(missing_ok=True)
            except OSError:
                pass
    return True


def recycle_sibling_scripts(video_path: str | Path) -> list[Path]:
    """把视频同级的脚本移进 待回收脚本/<文件名>/ 下（非源视频删除时用）。

    返回实际移动到的目标路径列表。源目录只读时跳过并返回空。
    """
    v = Path(video_path)
    files = funscript.find_for(v)
    if not files:
        return []
    dest_dir = v.parent / RECYCLE_DIR / v.name
    moved: list[Path] = []
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return []
    for _axis, src in files:
        dst = dest_dir / src.name
        if dst.exists():
            continue
        try:
            shutil.move(str(src), str(dst))
            moved.append(dst)
        except OSError:
            continue
    return moved


# ---------------------------------------------------------------------------
# 编辑写回 + 历史版本 + 回滚管理
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def history_dir_for(cache_dir: str | Path, video_id: int) -> Path:
    """某视频的脚本历史根目录：<cache_dir>/script_history/<video_id>/"""
    return Path(cache_dir) / "script_history" / str(int(video_id))


def _manifest_path(cache_dir: str | Path, video_id: int) -> Path:
    return history_dir_for(cache_dir, video_id) / "manifest.json"


def _load_manifest(cache_dir: str | Path, video_id: int) -> list[dict]:
    mp = _manifest_path(cache_dir, video_id)
    if not mp.is_file():
        return []
    try:
        data = json.loads(mp.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_manifest(cache_dir: str | Path, video_id: int, items: list[dict]) -> None:
    mp = _manifest_path(cache_dir, video_id)
    mp.parent.mkdir(parents=True, exist_ok=True)
    tmp = mp.with_name("manifest.json.tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(mp)


def _content_hash(file_items: list[tuple[str, bytes]]) -> str:
    """对一组 (filename, raw_bytes) 计算稳定的内容指纹（忽略大小写文件名顺序）。"""
    h = hashlib.sha256()
    for name, raw in sorted(file_items, key=lambda x: x[0].lower()):
        h.update(name.lower().encode("utf-8"))
        h.update(b"\0")
        h.update(raw)
        h.update(b"\0")
    return h.hexdigest()[:16]


def _count_actions_in_bytes(raw: bytes) -> tuple[int, list[str]]:
    """估算单个 funscript 的动作点数与轴名。"""
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception:
        return 0, []
    total = 0
    axes: list[str] = []
    if isinstance(data, dict):
        if isinstance(data.get("actions"), list):
            total += len(data["actions"])
            axes.append("L0")
        if isinstance(data.get("axes"), list):
            for ax in data["axes"]:
                if isinstance(ax, dict) and isinstance(ax.get("actions"), list):
                    total += len(ax["actions"])
                    axes.append(str(ax.get("id") or "axis"))
        for k, v in data.items():
            if k.startswith("actions_") and isinstance(v, list):
                total += len(v)
                axes.append(k[len("actions_"):])
    return total, axes


def _read_current_siblings(video_path: str | Path) -> list[tuple[str, bytes]]:
    """读取视频同级当前全部关联 funscript 的原始字节。"""
    out: list[tuple[str, bytes]] = []
    for _axis, p in funscript.find_for(video_path):
        try:
            out.append((p.name, p.read_bytes()))
        except OSError:
            continue
    return out


def _normalize_target_filename(video_path: str | Path, raw_name: str, used: set[str]) -> str:
    """把要写回的文件名规范化为视频同级合法脚本名（<stem>[.<axis>].funscript）。"""
    v = Path(video_path)
    stem = v.stem
    base = Path(str(raw_name or "")).name.strip()
    if not base.lower().endswith(".funscript"):
        base = base.removesuffix(".json") + ".funscript" if base else f"{stem}.funscript"
    low = base.lower()
    prefix = (stem + ".").lower()
    if low == (stem + ".funscript").lower() or (low.startswith(prefix) and low.endswith(".funscript")):
        cand = base
    else:
        # 保留已知轴后缀（如 foo.roll.funscript -> <stem>.roll.funscript）
        no_ext = base[: -len(".funscript")]
        dot = no_ext.rfind(".")
        axis_suf = ""
        if dot > 0:
            tail = no_ext[dot + 1 :]
            if tail.lower() in funscript.AXIS_ALIASES:
                axis_suf = "." + tail
        cand = f"{stem}{axis_suf}.funscript"
    if cand.lower() in used:
        no_ext = cand[: -len(".funscript")]
        idx = 2
        while f"{no_ext}_{idx}.funscript".lower() in used:
            idx += 1
        cand = f"{no_ext}_{idx}.funscript"
    used.add(cand.lower())
    return cand


def _create_revision(
    cache_dir: str | Path,
    video_id: int,
    file_items: list[tuple[str, bytes]],
    kind: str,
    note: str = "",
) -> dict:
    """把一组脚本文件落盘为一条不可变历史版本，并更新 manifest.json。"""
    rev_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    rev_dir = history_dir_for(cache_dir, video_id) / rev_id
    rev_dir.mkdir(parents=True, exist_ok=True)
    files_meta = []
    for fname, raw in file_items:
        safe_name = Path(fname).name
        (rev_dir / safe_name).write_bytes(raw)
        act_cnt, axes = _count_actions_in_bytes(raw)
        files_meta.append({
            "filename": safe_name,
            "size": len(raw),
            "actions": act_cnt,
            "axes": axes,
        })
    entry = {
        "id": rev_id,
        "created_at": _now_iso(),
        "kind": kind,
        "note": note,
        "hash": _content_hash(file_items),
        "files": files_meta,
    }
    manifest = _load_manifest(cache_dir, video_id)
    manifest.append(entry)
    # 超过上限时裁剪最早的非初始备份版本，永远保留第一条初始备份
    if len(manifest) > MAX_HISTORY_REVISIONS:
        keep_first = manifest[0] if manifest and manifest[0].get("kind") == "backup" else None
        tail_limit = MAX_HISTORY_REVISIONS - (1 if keep_first else 0)
        rest = manifest[1:] if keep_first else manifest
        dropped = rest[:-tail_limit] if tail_limit > 0 else rest
        kept = ([keep_first] if keep_first else []) + (rest[-tail_limit:] if tail_limit > 0 else [])
        for old in dropped:
            shutil.rmtree(history_dir_for(cache_dir, video_id) / str(old.get("id", "")), ignore_errors=True)
        manifest = kept
    _save_manifest(cache_dir, video_id, manifest)
    return entry


def _atomic_write_siblings(
    video_path: str | Path, file_items: list[tuple[str, bytes]]
) -> tuple[list[str], list[str]]:
    """原子写回一组脚本文件到视频同级目录，并清理未覆盖的旧轴文件。返回 (written, removed_old)。"""
    v = Path(video_path)
    if not v.parent.is_dir():
        raise FileNotFoundError(f"视频所在目录不存在：{v.parent}")
    new_targets: set[Path] = set()
    temps: list[tuple[Path, Path]] = []
    written: list[str] = []
    try:
        for fname, raw in file_items:
            target = v.with_name(Path(fname).name)
            tmp = v.with_name(target.name + ".tmp")
            tmp.write_bytes(raw)
            temps.append((tmp, target))
            new_targets.add(target.resolve())
            written.append(target.name)
        for tmp, target in temps:
            tmp.replace(target)
    except PermissionError as e:
        for tmp, _ in temps:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
        raise PermissionError(f"目标目录没有写入权限，无法写回脚本：{v.parent}") from e
    except Exception:
        for tmp, _ in temps:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
        raise

    removed_old: list[str] = []
    for _axis, old in _sibling_targets(v):
        try:
            old_res = old.resolve()
        except OSError:
            old_res = old
        if old_res not in new_targets:
            try:
                old.unlink(missing_ok=True)
                removed_old.append(old.name)
            except OSError:
                pass
    return written, removed_old


def list_history(cache_dir: str | Path, video_id: int, video_path: str | Path) -> dict:
    """列出某视频的脚本历史版本（倒序），标注当前磁盘生效版本及原始源脚本备份。"""
    current_files = _read_current_siblings(video_path)
    cur_hash = _content_hash(current_files) if current_files else ""
    manifest = _load_manifest(cache_dir, video_id)
    revs = []
    for item in reversed(manifest):
        rev_dir = history_dir_for(cache_dir, video_id) / str(item.get("id", ""))
        if not rev_dir.is_dir():
            continue
        revs.append({
            **item,
            "is_current": bool(cur_hash and item.get("hash") == cur_hash),
        })

    src_list = source_files(video_path)
    src_items: list[tuple[str, bytes]] = []
    src_meta: list[dict] = []
    v = Path(video_path)
    for axis, p in src_list:
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        suffix = _axis_suffix(axis)
        target_name = v.stem + (f".{suffix}" if suffix else "") + ".funscript"
        src_items.append((target_name, raw))
        act_cnt, axes = _count_actions_in_bytes(raw)
        src_meta.append({"filename": target_name, "size": len(raw), "actions": act_cnt, "axes": axes})
    src_hash = _content_hash(src_items) if src_items else ""

    return {
        "current_hash": cur_hash,
        "current_files": [name for name, _ in current_files],
        "has_source_backup": bool(src_items),
        "source_backup": {
            "id": "__source__",
            "is_current": bool(cur_hash and src_hash == cur_hash),
            "files": src_meta,
        } if src_items else None,
        "revisions": revs,
    }


def writeback(
    cache_dir: str | Path,
    video_id: int,
    video_path: str | Path,
    files: list[dict],
    note: str = "",
) -> dict:
    """把编辑器中的脚本直接写回视频同级目录，自动保护旧脚本并写入历史版本。"""
    if not files:
        raise ValueError("没有可写回的脚本数据")
    v = Path(video_path)
    if not v.parent.is_dir():
        raise FileNotFoundError(f"视频所在目录不存在：{v.parent}")

    # 1) 校验全部 JSON 并规范化目标文件名（对齐视频 stem）
    used: set[str] = set()
    prepared: list[tuple[str, bytes]] = []
    for f in files:
        text = str(f.get("text") or "")
        try:
            json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"脚本 JSON 格式无效（{f.get('filename', '')}）：{e}") from e
        target_name = _normalize_target_filename(v, str(f.get("filename") or ""), used)
        prepared.append((target_name, text.encode("utf-8")))

    # 2) 写前保护：确保原始源备份存在 + 若当前磁盘脚本尚未入历史，先存一条写前快照
    try:
        ensure_source_backup(v)
    except Exception:
        pass
    current_files = _read_current_siblings(v)
    manifest = _load_manifest(cache_dir, video_id)
    if current_files:
        cur_hash = _content_hash(current_files)
        last_hash = manifest[-1].get("hash") if manifest else ""
        if cur_hash != last_hash:
            first_label = "初始旧脚本备份（首次写回前）" if not manifest else "写回前旧脚本快照"
            _create_revision(cache_dir, video_id, current_files, kind="backup", note=first_label)

    # 3) 原子写回并清理不再存在的旧轴文件
    written, removed_old = _atomic_write_siblings(v, prepared)

    # 4) 记录本次写回版本
    rev_note = (note or "").strip() or f"编辑器写回（{len(written)} 个文件）"
    if removed_old:
        rev_note += f" · 已清理旧轨 {', '.join(removed_old)}"
    revision = _create_revision(cache_dir, video_id, prepared, kind="save", note=rev_note)
    return {
        "written": written,
        "removed_old": removed_old,
        "revision": revision,
        "history": list_history(cache_dir, video_id, v),
    }


def rollback(
    cache_dir: str | Path,
    video_id: int,
    video_path: str | Path,
    revision_id: str,
) -> dict:
    """回滚某视频的脚本到指定历史版本（或 __source__ 原始源脚本备份）。"""
    v = Path(video_path)
    if not v.parent.is_dir():
        raise FileNotFoundError(f"视频所在目录不存在：{v.parent}")

    restore_items: list[tuple[str, bytes]] = []
    target_label = ""

    if revision_id == "__source__":
        src_list = source_files(v)
        if not src_list:
            raise FileNotFoundError("该视频没有原始源脚本备份")
        for axis, p in src_list:
            suffix = _axis_suffix(axis)
            target_name = v.stem + (f".{suffix}" if suffix else "") + ".funscript"
            restore_items.append((target_name, p.read_bytes()))
        target_label = "原始源脚本备份"
    else:
        manifest = _load_manifest(cache_dir, video_id)
        entry = next((m for m in manifest if m.get("id") == revision_id), None)
        if entry is None:
            raise FileNotFoundError(f"历史版本不存在：{revision_id}")
        rev_dir = history_dir_for(cache_dir, video_id) / revision_id
        if not rev_dir.is_dir():
            raise FileNotFoundError(f"历史版本文件缺失：{revision_id}")
        for fm in entry.get("files") or []:
            fp = rev_dir / Path(fm["filename"]).name
            if fp.is_file():
                restore_items.append((fp.name, fp.read_bytes()))
        if not restore_items:
            raise FileNotFoundError(f"历史版本为空：{revision_id}")
        target_label = f"{entry.get('created_at', revision_id)}（{entry.get('note') or entry.get('kind')}）"

    # 回滚前先保护当前磁盘状态（若尚未记录），保证回滚本身也能撤销
    current_files = _read_current_siblings(v)
    manifest = _load_manifest(cache_dir, video_id)
    if current_files:
        cur_hash = _content_hash(current_files)
        last_hash = manifest[-1].get("hash") if manifest else ""
        if cur_hash != last_hash:
            _create_revision(cache_dir, video_id, current_files, kind="backup", note="回滚前自动快照")

    restored, removed_old = _atomic_write_siblings(v, restore_items)
    revision = _create_revision(
        cache_dir,
        video_id,
        restore_items,
        kind="rollback",
        note=f"回滚至 {target_label}",
    )
    return {
        "restored": restored,
        "removed_old": removed_old,
        "revision": revision,
        "history": list_history(cache_dir, video_id, v),
    }
