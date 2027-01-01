r"""GVHMR + SMPL 3D 人体网格骨盆刚体位姿提取封装（独立 CUDA 子环境解耦调用）。

通过子进程调用 E:\dance-native\.venv-gvhmr 中的 GVHMR（YOLOv8x + ViTPose-H + HMR2.0 + GVHMR ROPE Transformer），
直接提取重力对齐世界坐标系下的 SMPL 骨盆 6-DOF 刚体轨迹（global_orient / global_transl）与高精度 2D 骨盆锚点。
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from .. import ffmpeg

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

# COCO-17 索引：左右肩(5,6)、左右髋(11,12)、左右膝(13,14)、左右踝(15,16)
COCO_VIS_INDICES = (5, 6, 11, 12, 13, 14, 15, 16)


def gvhmr_paths() -> tuple[Path, Path]:
    py = Path(os.environ.get("DANCECLUSTER_GVHMR_PYTHON", r"E:\dance-native\.venv-gvhmr\Scripts\python.exe"))
    script = Path(os.environ.get("DANCECLUSTER_GVHMR_SCRIPT", r"E:\dance-native\GVHMR\run_pelvis_gvhmr.py"))
    return py, script


def is_gvhmr_ready() -> bool:
    py, script = gvhmr_paths()
    ckpt = script.parent / "inputs" / "checkpoints" / "gvhmr" / "gvhmr_siga24_release.ckpt"
    return py.is_file() and script.is_file() and ckpt.is_file()


def _rodrigues_batch(rotvecs: np.ndarray) -> np.ndarray:
    """将 (N, 3) 轴角旋转批量转为 (N, 3, 3) 旋转矩阵。"""
    n = len(rotvecs)
    mats = np.zeros((n, 3, 3), dtype=np.float32)
    for i in range(n):
        R, _ = cv2.Rodrigues(rotvecs[i].astype(np.float64))
        mats[i] = R.astype(np.float32)
    return mats


def _rotmat_to_quat_wy(r: np.ndarray) -> tuple[float, float]:
    """从单个 3x3 旋转矩阵提取单位四元数的 (w, y) 分量（用于绕重力 Y 轴的 Swing-Twist 分解）。"""
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return 0.25 * s, float(r[0, 2] - r[2, 0]) / s
    if r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + float(r[0, 0] - r[1, 1] - r[2, 2]))) * 2.0
        return float(r[2, 1] - r[1, 2]) / s, float(r[0, 1] + r[1, 0]) / s
    if r[1, 1] > r[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + float(r[1, 1] - r[0, 0] - r[2, 2]))) * 2.0
        return float(r[0, 2] - r[2, 0]) / s, 0.25 * s
    s = math.sqrt(max(1e-12, 1.0 + float(r[2, 2] - r[0, 0] - r[1, 1]))) * 2.0
    return float(r[1, 0] - r[0, 1]) / s, float(r[1, 2] + r[2, 1]) / s


def _rotmats_to_pelvis_euler(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从 SMPL 重力对齐骨盆旋转矩阵 R (N, 3, 3) 提取完全解耦的 (yaw, roll, pitch) 弧度。

    采用绕世界重力 Y 轴的 Swing-Twist 分解（R = R_y(yaw) @ R_swing）：
    1. 用四元数 (w, y) 分量提取纯粹绕重力轴的水平扭转角 yaw，消除大俯仰+侧倾时的 24°~55° 虚假偏航串扰；
    2. 左乘 R_y(-yaw) 剥离水平偏航，在人物自身局部坐标系提取纯正的 Roll (左右侧倾) 与 Pitch (前后俯仰)。
    """
    n = len(R)
    yaw = np.zeros(n, dtype=np.float32)
    roll = np.zeros(n, dtype=np.float32)
    pitch = np.zeros(n, dtype=np.float32)
    for i in range(n):
        r = R[i]
        qw, qy = _rotmat_to_quat_wy(r)
        if math.hypot(qw, qy) > 1e-6:
            y_ang = 2.0 * math.atan2(qy, qw)
        else:
            ez = r[:, 2]
            y_ang = math.atan2(float(ez[0]), float(ez[2]))
        yaw[i] = y_ang

        cy, sy = math.cos(-y_ang), math.sin(-y_ang)
        Ry_inv = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        r_loc = Ry_inv @ r
        ey_loc = r_loc[:, 1]

        roll[i] = math.atan2(float(ey_loc[0]), max(1e-4, float(ey_loc[1])))
        pitch[i] = math.atan2(float(ey_loc[2]), max(1e-4, float(ey_loc[1])))

    yaw = np.unwrap(yaw.astype(np.float64)).astype(np.float32)
    return yaw, roll, pitch


def _body_pose_to_spine_twist(body_pose: np.ndarray) -> np.ndarray:
    """从 SMPL-X body_pose (L, 63) 提取骨盆相对胸腔的纯扭转角 twist = atan2(Q02, Q22)（弧度）。

    SMPL-X 脊柱运动链：pelvis → spine1 (idx 2, [6:9]) → spine2 (idx 5, [15:18]) → spine3/chest (idx 8, [24:27])。
    R_chest = R_pelvis @ R_s1 @ R_s2 @ R_s3 ⇒ Q = R_chest^T @ R_pelvis = (R_s1 @ R_s2 @ R_s3)^T。
    天然对人物整体转身、绕圈与镜头旋转完全不变，彻底杜绝转身串进 R0 扭转轴。
    """
    bp = np.asarray(body_pose, dtype=np.float32)
    n = len(bp)
    if bp.ndim != 2 or bp.shape[1] < 27 or n == 0:
        return np.zeros(n, dtype=np.float32)
    R_s1 = _rodrigues_batch(bp[:, 6:9])
    R_s2 = _rodrigues_batch(bp[:, 15:18])
    R_s3 = _rodrigues_batch(bp[:, 24:27])
    R_chest_rel = R_s1 @ R_s2 @ R_s3          # (N, 3, 3)
    Q = np.swapaxes(R_chest_rel, -1, -2)      # Q = R_chest^T @ R_pelvis
    twist = np.arctan2(Q[:, 0, 2], Q[:, 2, 2]).astype(np.float32)
    return twist


def _fill_short_gaps(vals: np.ndarray, valid: np.ndarray, max_gap: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """对缺失关键点仅在有效观测间补齐短缺口（<= max_gap 帧），长缺口保留无效标记，杜绝把 (0,0) 线性插值成半路尖刺。"""
    n = len(valid)
    out = vals.astype(np.float32, copy=True)
    v_out = valid.astype(bool, copy=True)
    if n < 2 or v_out.all() or (not v_out.any()):
        return out, v_out
    idx = np.flatnonzero(v_out)
    for k in range(len(idx) - 1):
        a, b = int(idx[k]), int(idx[k + 1])
        gap = b - a - 1
        if 0 < gap <= max_gap:
            t = np.linspace(0.0, 1.0, gap + 2, dtype=np.float32)[1:-1]
            if out.ndim == 1:
                out[a + 1:b] = out[a] + (out[b] - out[a]) * t
            else:
                out[a + 1:b] = out[a] + (out[b] - out[a]) * t[:, None]
            v_out[a + 1:b] = True
    return out, v_out


def _resample_series(
    arr: np.ndarray,
    src_n: int,
    dst_n: int,
    cubic: bool = False,
    src_fps: float | None = None,
    dst_fps: float | None = None,
) -> np.ndarray:
    """将 (src_n, ...) 时序数组按严格物理时间戳平滑重采样到 (dst_n, ...)。
    使用真实时间轴 i/src_fps -> j/dst_fps（消除 linspace 拉伸带来的 33.3ms 末帧滞后），
    并用 PCHIP 保单调分段三次插值替代 CubicSpline，平滑无振铃、切镜边界零过冲。
    """
    if src_n == dst_n or src_n < 2 or dst_n < 2:
        return arr.astype(np.float32, copy=True)
    if src_fps and dst_fps and src_fps > 0 and dst_fps > 0:
        x_src = np.arange(src_n, dtype=np.float64) / float(src_fps)
        x_dst = np.minimum(np.arange(dst_n, dtype=np.float64) / float(dst_fps), x_src[-1])
    else:
        x_src = np.linspace(0.0, 1.0, src_n, dtype=np.float64)
        x_dst = np.linspace(0.0, 1.0, dst_n, dtype=np.float64)
    orig_shape = arr.shape[1:]
    flat = arr.reshape(src_n, -1).astype(np.float64)
    out = np.empty((dst_n, flat.shape[1]), dtype=np.float32)
    for c in range(flat.shape[1]):
        col = flat[:, c]
        fin = np.isfinite(col)
        if not fin.any():
            out[:, c] = 0.0
        elif not fin.all():
            # 若存在 NaN（长缺口标记），仅用有效点插值并把缺口区间置 NaN，避免 0 值污染
            idx_v = np.flatnonzero(fin)
            if len(idx_v) >= 2:
                interp_v = np.interp(x_dst, x_src[idx_v], col[idx_v])
                # 距离最近有效源帧超过 1.2 个源帧步长则保持 NaN
                step_s = (x_src[1] - x_src[0]) if src_n >= 2 else 1.0
                pos = np.searchsorted(x_src[idx_v], x_dst)
                d_left = np.where(pos > 0, np.abs(x_dst - x_src[idx_v[np.clip(pos - 1, 0, len(idx_v) - 1)]]), 1e9)
                d_right = np.where(pos < len(idx_v), np.abs(x_src[idx_v[np.clip(pos, 0, len(idx_v) - 1)]] - x_dst), 1e9)
                bad = np.minimum(d_left, d_right) > (1.25 * step_s)
                interp_v[bad] = np.nan
                out[:, c] = interp_v.astype(np.float32)
            else:
                out[:, c] = np.nan
        elif cubic and src_n >= 4:
            pchip = PchipInterpolator(x_src, col)
            out[:, c] = pchip(x_dst).astype(np.float32)
        else:
            out[:, c] = np.interp(x_dst, x_src, col).astype(np.float32)
    return out.reshape((dst_n,) + orig_shape)


def run_gvhmr_on_video(
    video_path: str | Path,
    analysis_fps: float = 30.0,
    hmr_fps: float = 15.0,
    static_cam: bool = False,
    ctx=None,
) -> dict:
    """在独立 CUDA 子环境中运行 GVHMR + SMPL（FP16 + 15fps 3D 动捕 -> 30fps 三次样条重采样）。"""
    py, script = gvhmr_paths()
    if not is_gvhmr_ready():
        raise RuntimeError(f"GVHMR 环境未就绪：{py} / {script}")

    vp = Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"视频不存在：{vp}")

    eff_hmr_fps = float(min(analysis_fps, max(10.0, hmr_fps)))

    with tempfile.TemporaryDirectory(prefix="dc_gvhmr_") as tmpdir:
        tmp_mp4 = Path(tmpdir) / "input_hmr.mp4"
        out_npz = Path(tmpdir) / "gvhmr_out.npz"

        if ctx:
            ctx.set_phase("scanning", f"GVHMR 预处理转码 ({eff_hmr_fps:.0f}fps)：{vp.name}")
            ctx.log(f"准备 {eff_hmr_fps:.0f}fps/720p 标准输入流供 GVHMR + SMPL (FP16) 推理：{vp.name}")

        vf = f"fps={eff_hmr_fps:.4f},scale='if(gt(ih,720),-2,iw)':'if(gt(ih,720),720,ih)'"
        transcoded = False
        if ffmpeg._nvenc_available():
            cmd_nv = [
                ffmpeg.ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
                *ffmpeg._hwaccel(),
                "-i", str(vp),
                "-vf", vf,
                "-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", "24", "-an",
                str(tmp_mp4),
            ]
            if subprocess.run(cmd_nv, creationflags=_NO_WINDOW).returncode == 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size > 1024:
                transcoded = True
        if not transcoded:
            cmd_ff = [
                ffmpeg.ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(vp),
                "-vf", vf,
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-an",
                str(tmp_mp4),
            ]
            subprocess.run(cmd_ff, check=True, creationflags=_NO_WINDOW)
        if ctx:
            ctx.check_cancel()

        if ctx:
            ctx.set_phase("extracting", f"GVHMR + SMPL 3D 骨盆动捕：{vp.name}", total=100)
            ctx.log("启动 RTX CUDA 子进程：YOLOv8x -> ViTPose-H -> HMR2.0 -> GVHMR 3D SMPL")

        cmd = [str(py), str(script), "--video", str(tmp_mp4), "--out", str(out_npz)]
        if static_cam:
            cmd.append("--static-cam")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_NO_WINDOW,
        )
        assert proc.stdout is not None
        last_lines: list[str] = []
        try:
            for raw_line in proc.stdout:
                if ctx:
                    ctx.check_cancel()
                line = raw_line.strip()
                if not line:
                    continue
                if "[GVHMR]" in line:
                    last_lines.append(line)
                    if ctx:
                        ctx.log(line)
                        if "[1/4]" in line:
                            ctx.progress(12, 100, "GVHMR [1/4] YOLOv8x 主目标追踪与场景预判", "extracting")
                        elif "[1.5/4]" in line:
                            ctx.progress(28, 100, "GVHMR [1.5/4] SAM 2.1 像素级抠人追踪", "extracting")
                        elif "[2/4]" in line:
                            ctx.progress(48, 100, "GVHMR [2/4] HMR2.0 3D 视觉特征", "extracting")
                        elif "[3/4]" in line:
                            ctx.progress(72, 100, "GVHMR [3/4] ViTPose-H 关键点", "extracting")
                        elif "[4/4]" in line:
                            ctx.progress(90, 100, "GVHMR [4/4] SMPL 全局骨盆解算", "extracting")
                elif "%|" not in line:
                    last_lines.append(line)
            rc = proc.wait()
        except BaseException:
            proc.kill()
            raise

        if rc != 0 or not out_npz.is_file():
            tail = " | ".join(last_lines[-6:])
            raise RuntimeError(f"GVHMR 推理失败 (code={rc})：{tail}")

        with np.load(str(out_npz), allow_pickle=False) as f:
            g_orient = f["global_orient"].astype(np.float32)  # (L, 3)
            g_transl = f["global_transl"].astype(np.float32)  # (L, 3)
            c_orient = f["incam_orient"].astype(np.float32)   # (L, 3)
            c_transl = f["incam_transl"].astype(np.float32)   # (L, 3)
            body_pose = f["body_pose"].astype(np.float32) if "body_pose" in f else np.zeros((len(g_orient), 63), dtype=np.float32)
            kp2d = f["kp2d"].astype(np.float32)               # (L, 17, 3)
            bbx_xyxy = f["bbx_xyxy"].astype(np.float32)       # (L, 4)
            w_img = max(1, int(f["width"]))
            h_img = max(1, int(f["height"]))
            has_smplx_pp = bool(f.get("has_smplx_postproc", False))

    n = len(g_orient)
    aspect_wh = float(w_img) / float(h_img)
    R_glob = _rodrigues_batch(g_orient)
    yaw_3d, roll_3d, pitch_3d = _rotmats_to_pelvis_euler(R_glob)
    twist_spine_3d = _body_pose_to_spine_twist(body_pose)

    # 从相机系旋转 incam_orient 提取人物相对镜头的朝向余弦 facing_sign：
    # SMPL 相机系 (X右, Y下, Z入屏)：正对镜头时人物前向向量指向镜头 (-Z_cam) -> facing_sign ≈ -1；
    # 背对镜头时指向屏内 (+Z_cam) -> facing_sign ≈ +1；纯侧身 -> ≈ 0。
    R_cam = _rodrigues_batch(c_orient)
    facing_sign = np.clip(R_cam[:, 2, 2], -1.0, 1.0).astype(np.float32)

    # 先求帧间世界速度 (vx, vz)，再投影到逐帧平滑骨盆朝向并积分得到局部 surge_3d / sway_3d：
    # 彻底避免人物偏离原点转身时，把静止位置旋转进 surge/sway 产生虚假位移！
    y_3d = g_transl[:, 1].copy()
    win_y = min(max(5, n // 8), 31) | 1
    if n >= win_y:
        yaw_ref = np.convolve(np.pad(yaw_3d, (win_y // 2, win_y // 2), mode="edge"), np.ones(win_y) / win_y, mode="valid")
    else:
        yaw_ref = yaw_3d
    if n >= 2:
        vx_w = np.diff(g_transl[:, 0].astype(np.float64))
        vz_w = np.diff(g_transl[:, 2].astype(np.float64))
        yaw_mid = 0.5 * (yaw_ref[:-1].astype(np.float64) + yaw_ref[1:].astype(np.float64))
        fwd_x, fwd_z = np.sin(yaw_mid), np.cos(yaw_mid)
        right_x, right_z = np.cos(yaw_mid), -np.sin(yaw_mid)
        dsurge = vx_w * fwd_x + vz_w * fwd_z
        dsway = vx_w * right_x + vz_w * right_z
        surge_3d = np.concatenate([[0.0], np.cumsum(dsurge)]).astype(np.float32)
        sway_3d = np.concatenate([[0.0], np.cumsum(dsway)]).astype(np.float32)
    else:
        surge_3d = np.zeros(n, dtype=np.float32)
        sway_3d = np.zeros(n, dtype=np.float32)

    # 从 ViTPose-H kp2d 提取精准 2D 骨盆锚点、各向同性躯干高、局部坐标轴与置信度：
    # 全部 2D 长度与方向在等尺度高度坐标 (x * aspect_wh, y) 中计算，彻底消除横屏(16:9)/竖屏(9:16) 3.2x 尺度畸变！
    pelvis_xy = np.full((n, 2), np.nan, dtype=np.float32)
    pelvis_valid = np.zeros(n, dtype=bool)
    torso_h = np.full(n, np.nan, dtype=np.float32)
    torso_valid = np.zeros(n, dtype=bool)
    skel_2d = np.full((n, len(COCO_VIS_INDICES), 2), np.nan, dtype=np.float32)
    skel_valid = np.zeros((n, len(COCO_VIS_INDICES)), dtype=bool)
    pelvis_axes_2d = np.zeros((n, 2, 2), dtype=np.float32)
    pelvis_axes_2d[:, 0, 0] = 1.0
    pelvis_axes_2d[:, 1, 1] = -1.0
    pose_conf = np.zeros(n, dtype=np.float32)

    for i in range(n):
        k = kp2d[i]
        lh, rh = k[11], k[12]
        ls, rs = k[5], k[6]
        hip_c = 0.5 * (float(lh[2]) + float(rh[2]))
        sh_c = 0.5 * (float(ls[2]) + float(rs[2]))
        pose_conf[i] = float(np.clip(0.65 * hip_c + 0.35 * sh_c, 0.0, 1.0))

        px = 0.5 * (lh[0] + rh[0]) / float(w_img)
        py = 0.5 * (lh[1] + rh[1]) / float(h_img)
        if hip_c > 0.15:
            pelvis_xy[i] = (float(np.clip(px, 0.0, 1.0)), float(np.clip(py, 0.0, 1.0)))
            pelvis_valid[i] = True

        for idx_o, c_idx in enumerate(COCO_VIS_INDICES):
            if k[c_idx, 2] > 0.15:
                skel_2d[i, idx_o, 0] = float(np.clip(k[c_idx, 0] / w_img, 0.0, 1.0))
                skel_2d[i, idx_o, 1] = float(np.clip(k[c_idx, 1] / h_img, 0.0, 1.0))
                skel_valid[i, idx_o] = True

        if hip_c > 0.15 and sh_c > 0.15:
            sx = 0.5 * (ls[0] + rs[0]) / float(w_img)
            sy = 0.5 * (ls[1] + rs[1]) / float(h_img)
            # 在等尺度像素比例 (dx * aspect_wh, dy) 下计算真实躯干长度与正交基
            dx_iso = (sx - pelvis_xy[i, 0]) * aspect_wh
            dy_iso = sy - pelvis_xy[i, 1]
            th = math.hypot(dx_iso, dy_iso)
            if th > 0.03:
                torso_h[i] = th
                torso_valid[i] = True
                vy_iso = np.array([dx_iso, dy_iso], dtype=np.float32)
                vx_iso = np.array([(rh[0] - lh[0]) / float(h_img), (rh[1] - lh[1]) / float(h_img)], dtype=np.float32)
                ny = float(np.linalg.norm(vy_iso))
                nx = float(np.linalg.norm(vx_iso))
                if ny > 1e-5:
                    pelvis_axes_2d[i, 1] = vy_iso / ny
                if nx > 1e-5:
                    pelvis_axes_2d[i, 0] = vx_iso / nx

    # 缺失关键点平滑补齐：先补齐短缺口，再兜底剩余缺失帧，杜绝 (0,0) 插值尖刺与 bbox 硬切换阶跃
    pelvis_xy, pelvis_valid = _fill_short_gaps(pelvis_xy, pelvis_valid, max_gap=10)
    for i in range(n):
        if not pelvis_valid[i]:
            x1, y1, x2, y2 = bbx_xyxy[i]
            pelvis_xy[i] = (
                float(np.clip(0.5 * (x1 + x2) / w_img, 0.0, 1.0)),
                float(np.clip((y1 + 0.56 * (y2 - y1)) / h_img, 0.0, 1.0)),
            )

    torso_h, torso_valid = _fill_short_gaps(torso_h, torso_valid, max_gap=10)
    if torso_valid.any():
        med_th = float(np.median(torso_h[torso_valid]))
        torso_h = np.where(torso_valid, torso_h, med_th).astype(np.float32)
    else:
        torso_h = np.full(n, 0.25, dtype=np.float32)

    for j in range(len(COCO_VIS_INDICES)):
        skel_2d[:, j, :], skel_valid[:, j] = _fill_short_gaps(skel_2d[:, j, :], skel_valid[:, j], max_gap=6)
        skel_2d[~skel_valid[:, j], j, :] = np.nan

    bbx_norm = bbx_xyxy / np.array([w_img, h_img, w_img, h_img], dtype=np.float32)
    dst_n = max(2, int(round(n * (analysis_fps / eff_hmr_fps)))) if eff_hmr_fps < analysis_fps - 0.5 else n
    if dst_n != n:
        rs_kw = {"src_fps": eff_hmr_fps, "dst_fps": analysis_fps}
        y_3d = _resample_series(y_3d, n, dst_n, cubic=True, **rs_kw)
        surge_3d = _resample_series(surge_3d, n, dst_n, cubic=True, **rs_kw)
        sway_3d = _resample_series(sway_3d, n, dst_n, cubic=True, **rs_kw)
        yaw_3d = _resample_series(yaw_3d, n, dst_n, cubic=True, **rs_kw)
        twist_spine_3d = _resample_series(twist_spine_3d, n, dst_n, cubic=True, **rs_kw)
        roll_3d = _resample_series(roll_3d, n, dst_n, cubic=True, **rs_kw)
        pitch_3d = _resample_series(pitch_3d, n, dst_n, cubic=True, **rs_kw)
        facing_sign = np.clip(_resample_series(facing_sign, n, dst_n, cubic=False, **rs_kw), -1.0, 1.0)
        pelvis_xy = np.clip(_resample_series(pelvis_xy, n, dst_n, cubic=False, **rs_kw), 0.0, 1.0)
        torso_h = np.maximum(0.03, _resample_series(torso_h, n, dst_n, cubic=False, **rs_kw))
        skel_2d = _resample_series(skel_2d, n, dst_n, cubic=False, **rs_kw)
        skel_valid_dst = np.isfinite(skel_2d[:, :, 0]) & np.isfinite(skel_2d[:, :, 1])
        skel_2d = np.where(skel_valid_dst[:, :, None], np.clip(np.nan_to_num(skel_2d, nan=0.0), 0.0, 1.0), 0.0).astype(np.float32)
        pelvis_axes_2d = _resample_series(pelvis_axes_2d, n, dst_n, cubic=False, **rs_kw)
        pose_conf = np.clip(_resample_series(pose_conf, n, dst_n, cubic=False, **rs_kw), 0.0, 1.0)
        bbx_norm = np.clip(_resample_series(bbx_norm, n, dst_n, cubic=False, **rs_kw), 0.0, 1.0)
        g_orient = _resample_series(g_orient, n, dst_n, cubic=True, **rs_kw)
        g_transl = _resample_series(g_transl, n, dst_n, cubic=True, **rs_kw)
        c_orient = _resample_series(c_orient, n, dst_n, cubic=True, **rs_kw)
        c_transl = _resample_series(c_transl, n, dst_n, cubic=True, **rs_kw)
    else:
        skel_valid_dst = skel_valid
        skel_2d = np.where(skel_valid_dst[:, :, None], np.clip(np.nan_to_num(skel_2d, nan=0.0), 0.0, 1.0), 0.0).astype(np.float32)

    smpl_tag = "SMPL-X" if has_smplx_pp else "SMPL"
    fps_tag = f"{eff_hmr_fps:.0f}->{analysis_fps:.0f}fps" if dst_n != n else f"{analysis_fps:.0f}fps"
    return {
        "n_frames": dst_n,
        "aspect_wh": float(aspect_wh),
        "facing_sign": facing_sign,
        "pelvis_xy": pelvis_xy,
        "torso_h": torso_h,
        "skel_2d": skel_2d,
        "skel_valid": skel_valid_dst.astype(np.uint8),
        "pelvis_axes_2d": pelvis_axes_2d,
        "pose3d_conf": pose_conf,
        "y_3d": y_3d,
        "surge_3d": surge_3d,
        "sway_3d": sway_3d,
        "yaw_3d": yaw_3d,
        "twist_spine_3d": twist_spine_3d,
        "roll_3d": roll_3d,
        "pitch_3d": pitch_3d,
        "global_orient": g_orient,
        "global_transl": g_transl,
        "incam_orient": c_orient,
        "incam_transl": c_transl,
        "bbx_xyxy": bbx_norm,
        "backend": f"GVHMR + {smpl_tag} (CUDA FP16 · {fps_tag})",
    }
