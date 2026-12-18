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


def _rotmats_to_pelvis_euler(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从 SMPL 重力对齐骨盆旋转矩阵 R (N, 3, 3) 提取完全解耦的 (yaw, roll, pitch) 弧度。

    关键修正：先左乘 R_y(-yaw) 剥离水平偏航角，将旋转矩阵转到「人物自身水平朝向坐标系」，
    确保无论人物正面、背面、侧身或转身，Pitch 永远是纯粹前后俯仰、Roll 永远是纯粹左右侧倾，
    绝不串扰、绝不背身反号！
    """
    n = len(R)
    yaw = np.zeros(n, dtype=np.float32)
    roll = np.zeros(n, dtype=np.float32)
    pitch = np.zeros(n, dtype=np.float32)
    for i in range(n):
        r = R[i]
        ez = r[:, 2]
        # 1) 提取水平偏航角 Yaw (R0 扭转)：局部前向向量在水平面 (x, z) 的方位角
        y_ang = math.atan2(float(ez[0]), float(ez[2]))
        yaw[i] = y_ang

        # 2) 左乘 R_y(-y_ang) 剥离水平偏航，得到人物自身水平局部系 R_loc
        cy, sy = math.cos(-y_ang), math.sin(-y_ang)
        Ry_inv = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        r_loc = Ry_inv @ r
        ey_loc = r_loc[:, 1]  # 局部脊柱向上向量

        # 3) 在人物自身局部系提取纯正的 Roll (左右侧倾) 与 Pitch (前后俯仰)
        roll[i] = math.atan2(float(ey_loc[0]), max(1e-4, float(ey_loc[1])))
        pitch[i] = math.atan2(float(ey_loc[2]), max(1e-4, float(ey_loc[1])))

    yaw = np.unwrap(yaw.astype(np.float64)).astype(np.float32)
    return yaw, roll, pitch


def _resample_series(arr: np.ndarray, src_n: int, dst_n: int, cubic: bool = False) -> np.ndarray:
    """将 (src_n, ...) 时序数组平滑重采样到 (dst_n, ...)。
    使用 PCHIP 保单调分段三次插值替代 CubicSpline，平滑无振铃、切镜边界零过冲。
    """
    if src_n == dst_n or src_n < 2 or dst_n < 2:
        return arr.astype(np.float32, copy=True)
    x_src = np.linspace(0.0, 1.0, src_n, dtype=np.float64)
    x_dst = np.linspace(0.0, 1.0, dst_n, dtype=np.float64)
    orig_shape = arr.shape[1:]
    flat = arr.reshape(src_n, -1).astype(np.float64)
    out = np.empty((dst_n, flat.shape[1]), dtype=np.float32)
    for c in range(flat.shape[1]):
        if cubic and src_n >= 4:
            pchip = PchipInterpolator(x_src, flat[:, c])
            out[:, c] = pchip(x_dst).astype(np.float32)
        else:
            out[:, c] = np.interp(x_dst, x_src, flat[:, c]).astype(np.float32)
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
                            ctx.progress(15, 100, "GVHMR [1/4] YOLOv8x 主目标追踪", "extracting")
                        elif "[2/4]" in line:
                            ctx.progress(40, 100, "GVHMR [2/4] ViTPose-H 关键点", "extracting")
                        elif "[3/4]" in line:
                            ctx.progress(70, 100, "GVHMR [3/4] HMR2.0 3D 特征", "extracting")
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
            kp2d = f["kp2d"].astype(np.float32)               # (L, 17, 3)
            bbx_xyxy = f["bbx_xyxy"].astype(np.float32)       # (L, 4)
            w_img = max(1, int(f["width"]))
            h_img = max(1, int(f["height"]))
            has_smplx_pp = bool(f.get("has_smplx_postproc", False))

    n = len(g_orient)
    R_glob = _rodrigues_batch(g_orient)
    yaw_3d, roll_3d, pitch_3d = _rotmats_to_pelvis_euler(R_glob)

    # 将全局平移沿「逐帧平滑骨盆朝向」投影，避免转身或多镜头切机位后 L1(前后) 与 L2(左右) 互换/反号
    y_3d = g_transl[:, 1].copy()
    # 用滑动窗口平滑逐帧朝向作为局部水平参考基
    win_y = min(max(5, n // 8), 31) | 1
    if n >= win_y:
        yaw_ref = np.convolve(np.pad(yaw_3d, (win_y // 2, win_y // 2), mode="edge"), np.ones(win_y) / win_y, mode="valid")
    else:
        yaw_ref = yaw_3d
    dx_w = g_transl[:, 0] - float(np.median(g_transl[:, 0]))
    dz_w = g_transl[:, 2] - float(np.median(g_transl[:, 2]))
    fwd_x, fwd_z = np.sin(yaw_ref), np.cos(yaw_ref)
    right_x, right_z = np.cos(yaw_ref), -np.sin(yaw_ref)
    surge_3d = (dx_w * fwd_x + dz_w * fwd_z).astype(np.float32)
    sway_3d = (dx_w * right_x + dz_w * right_z).astype(np.float32)

    # 从 ViTPose-H kp2d 提取精准 2D 骨盆锚点、躯干骨骼、局部坐标轴与置信度
    pelvis_xy = np.full((n, 2), 0.5, dtype=np.float32)
    torso_h = np.full(n, 0.25, dtype=np.float32)
    skel_2d = np.zeros((n, len(COCO_VIS_INDICES), 2), dtype=np.float32)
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
        else:
            x1, y1, x2, y2 = bbx_xyxy[i]
            pelvis_xy[i] = (
                float(np.clip(0.5 * (x1 + x2) / w_img, 0.0, 1.0)),
                float(np.clip((y1 + 0.56 * (y2 - y1)) / h_img, 0.0, 1.0)),
            )

        for idx_o, c_idx in enumerate(COCO_VIS_INDICES):
            if k[c_idx, 2] > 0.15:
                skel_2d[i, idx_o, 0] = float(np.clip(k[c_idx, 0] / w_img, 0.0, 1.0))
                skel_2d[i, idx_o, 1] = float(np.clip(k[c_idx, 1] / h_img, 0.0, 1.0))

        if hip_c > 0.15 and sh_c > 0.15:
            sx = 0.5 * (ls[0] + rs[0]) / float(w_img)
            sy = 0.5 * (ls[1] + rs[1]) / float(h_img)
            th = math.hypot(pelvis_xy[i, 0] - sx, pelvis_xy[i, 1] - sy)
            if th > 0.03:
                torso_h[i] = th
                vy = np.array([sx - pelvis_xy[i, 0], sy - pelvis_xy[i, 1]], dtype=np.float32)
                vx = np.array([(rh[0] - lh[0]) / w_img, (rh[1] - lh[1]) / h_img], dtype=np.float32)
                ny = float(np.linalg.norm(vy))
                nx = float(np.linalg.norm(vx))
                if ny > 1e-5:
                    pelvis_axes_2d[i, 1] = vy / ny
                if nx > 1e-5:
                    pelvis_axes_2d[i, 0] = vx / nx

    bbx_norm = bbx_xyxy / np.array([w_img, h_img, w_img, h_img], dtype=np.float32)
    dst_n = max(2, int(round(n * (analysis_fps / eff_hmr_fps)))) if eff_hmr_fps < analysis_fps - 0.5 else n
    if dst_n != n:
        y_3d = _resample_series(y_3d, n, dst_n, cubic=True)
        surge_3d = _resample_series(surge_3d, n, dst_n, cubic=True)
        sway_3d = _resample_series(sway_3d, n, dst_n, cubic=True)
        yaw_3d = _resample_series(yaw_3d, n, dst_n, cubic=True)
        roll_3d = _resample_series(roll_3d, n, dst_n, cubic=True)
        pitch_3d = _resample_series(pitch_3d, n, dst_n, cubic=True)
        pelvis_xy = np.clip(_resample_series(pelvis_xy, n, dst_n, cubic=False), 0.0, 1.0)
        torso_h = np.maximum(0.03, _resample_series(torso_h, n, dst_n, cubic=False))
        skel_2d = np.clip(_resample_series(skel_2d, n, dst_n, cubic=False), 0.0, 1.0)
        pelvis_axes_2d = _resample_series(pelvis_axes_2d, n, dst_n, cubic=False)
        pose_conf = np.clip(_resample_series(pose_conf, n, dst_n, cubic=False), 0.0, 1.0)
        bbx_norm = np.clip(_resample_series(bbx_norm, n, dst_n, cubic=False), 0.0, 1.0)
        g_orient = _resample_series(g_orient, n, dst_n, cubic=True)
        g_transl = _resample_series(g_transl, n, dst_n, cubic=True)
        c_orient = _resample_series(c_orient, n, dst_n, cubic=True)
        c_transl = _resample_series(c_transl, n, dst_n, cubic=True)

    smpl_tag = "SMPL-X" if has_smplx_pp else "SMPL"
    fps_tag = f"{eff_hmr_fps:.0f}->{analysis_fps:.0f}fps" if dst_n != n else f"{analysis_fps:.0f}fps"
    return {
        "n_frames": dst_n,
        "pelvis_xy": pelvis_xy,
        "torso_h": torso_h,
        "skel_2d": skel_2d,
        "pelvis_axes_2d": pelvis_axes_2d,
        "pose3d_conf": pose_conf,
        "y_3d": y_3d,
        "surge_3d": surge_3d,
        "sway_3d": sway_3d,
        "yaw_3d": yaw_3d,
        "roll_3d": roll_3d,
        "pitch_3d": pitch_3d,
        "global_orient": g_orient,
        "global_transl": g_transl,
        "incam_orient": c_orient,
        "incam_transl": c_transl,
        "bbx_xyxy": bbx_norm,
        "backend": f"GVHMR + {smpl_tag} (CUDA FP16 · {fps_tag})",
    }
