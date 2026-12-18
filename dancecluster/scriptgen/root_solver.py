"""阶段三（六轴解算与虚拟根部指向约束）：多源运动置信度融合 + Virtual Root Pointing Constraint。

几何物理模型：
  1. 躯干主轴光流投影：将 2D 屏幕净光流 (flow_vx, flow_vy) 投影到人体躯干实时 2D 轴向 spine_dir_2d
     与其正交横向轴 lat_dir_2d 上，使舞者侧倾 35°、斜躺或斜机位时依然准确提取沿身体纵轴的往复运动。
  2. 相机跟随自适应补偿：当虚拟相机锁定骨盆跟随运镜（屏幕净光流变弱，但 3D 髋-膝屈伸 leg_drive_v 显著活跃）时，
     自动上调 3D 关节屈伸驱动权重，解决 VAM 绑定骨盆机位下的漏检。
  3. 虚拟根部指向约束（Virtual Root Pointing Constraint）：
     - 以骨盆下方固定虚拟锚点 O_root 构建指向锥体；
     - 校准镜面极性（正面面向镜头时画面右移 +vx -> TCode L2/R1/R0 负向，背对/后入 facing_z < 0 时自动翻转横向符号！）；
     - 锥体机械防卡死包络：当主轴 L0 接近顶底极值（<15 或 >85）时，自动按余弦包络收缩副轴横向/倾角偏移幅度，
       符合真实 OSR6 六连杆并联机构的工作空间物理边界。
"""

from __future__ import annotations

import numpy as np


def solve_6dof_velocities(signals: dict, preset: str = "dance", invert_l0: bool = False) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """从缓存信号字典融合解算 6 轴速度序列 (L0, L1, L2, R0, R1, R2) 及联合置信度。"""
    flow_vx = np.asarray(signals["flow_vx"], dtype=np.float32)
    flow_vy = np.asarray(signals["flow_vy"], dtype=np.float32)
    flow_div = np.asarray(signals["flow_div"], dtype=np.float32)
    flow_curl = np.asarray(signals["flow_curl"], dtype=np.float32)
    flow_conf = np.asarray(signals["flow_conf"], dtype=np.float32)
    track_conf = np.asarray(signals["track_conf"], dtype=np.float32)
    n = len(flow_vy)

    # 读取 Phase 2 新增的 3D 骨盆运动学信号（兼容 Phase 1 旧缓存缺省回退）
    if "spine_dir_2d" in signals:
        spine_dir = np.asarray(signals["spine_dir_2d"], dtype=np.float32)
    else:
        spine_dir = np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (n, 1))

    p3d_conf = np.asarray(signals.get("pose3d_conf", np.zeros(n)), dtype=np.float32)
    facing_z = np.asarray(signals.get("pelvis_facing_z", np.ones(n)), dtype=np.float32)
    leg_drive_v = np.asarray(signals.get("leg_drive_v", np.zeros(n)), dtype=np.float32)
    yaw_v_3d = np.asarray(signals.get("yaw_v_3d", np.zeros(n)), dtype=np.float32)
    roll_v_3d = np.asarray(signals.get("roll_v_3d", np.zeros(n)), dtype=np.float32)
    pitch_v_3d = np.asarray(signals.get("pitch_v_3d", np.zeros(n)), dtype=np.float32)
    surge_v_3d = np.asarray(signals.get("surge_v_3d", np.zeros(n)), dtype=np.float32)

    # 1) 将净光流投影到人体躯干纵轴 u_spine (向下指向骨盆) 与正交横向轴 u_lat (向右)
    ux, uy = spine_dir[:, 0], spine_dir[:, 1]
    lx, ly = uy, -ux  # 顺时针旋转 90°：当 spine=(0,1) 竖直向下时，u_lat=(1,0) 指向画面右方
    v_flow_axial = -(flow_vx * ux + flow_vy * uy)   # 沿躯干向上为 +L0，向下坐落为 -L0
    v_flow_lat = flow_vx * lx + flow_vy * ly        # 沿骨盆横向朝画面右移动为正

    # 2) 主轴 L0 融合：亚像素净光流为主（85%），相机跟随导致屏幕流变弱而 3D 腿髋屈伸显著时自动补强
    flow_rms = float(np.sqrt(np.mean(v_flow_axial ** 2)) + 1e-6)
    leg_rms = float(np.sqrt(np.mean(leg_drive_v ** 2)) + 1e-6)
    if preset == "pov":
        w_leg = 0.06
    else:
        # 若 3D 腿部屈伸活跃但屏幕净流偏小（典型骨盆跟随相机），将 3D 关节权重平滑提升至最高 0.35
        ratio = np.clip((leg_rms * 0.25) / flow_rms, 0.0, 1.0)
        w_leg = float(0.12 + 0.23 * ratio)

    v_l0 = (1.0 - w_leg) * v_flow_axial + w_leg * (leg_drive_v * (flow_rms / leg_rms))
    if invert_l0:
        v_l0 = -v_l0

    # 3) 朝向感知镜面极性校准：
    #    正面面向相机 (facing_z >= -0.15) 时，画面向右 (+v_flow_lat) 对应体感左移 (-L2 / -R1 / -R0)；
    #    背对镜头/后入视角 (facing_z < -0.25) 时，左右与体感同向 (+1)。
    mirror_sign = np.where(facing_z < -0.25, 1.0, -1.0).astype(np.float32)
    # 平滑符号过渡防止临界翻转跳变
    if n >= 15:
        mirror_sign = np.convolve(mirror_sign, np.ones(15, dtype=np.float32) / 15.0, mode="same")

    # 4) 六轴解算 + 虚拟根部指向约束耦合：
    #    - L2 (左右 Sway)：经镜面校准的骨盆横向净速度
    v_l2 = mirror_sign * v_flow_lat

    #    - L1 (前后 Surge)：光流径向扩张散度 (靠近镜头扩张 > 0) + 3D 骨盆深度推进 + 少量上下联动指向分量
    v_l1 = 0.65 * flow_div + 0.25 * surge_v_3d + 0.12 * v_l0

    #    - R1 (侧倾 Roll)：虚拟根部指向锥约束（骨盆左右摆动时根部自然同相倾斜）+ 3D 双髋侧倾角速度 + 局部旋度
    v_r1 = 0.52 * v_l2 - 0.32 * roll_v_3d - 0.16 * flow_curl

    #    - R2 (俯仰 Pitch)：3D 躯干俯仰角速度 + 虚拟根部前后/上下指向耦合（实测真实脚本 R2 与 L0/L1 正向同相耦合！）
    v_r2 = 0.40 * pitch_v_3d + 0.35 * v_l1 + 0.25 * v_l0

    #    - R0 (扭转 Twist)：3D 骨盆水平偏航角速度 + 横向摆动切向扭转耦合
    v_r0 = 0.48 * (mirror_sign * yaw_v_3d) + 0.36 * v_l2 - 0.16 * flow_curl

    joint_conf = np.clip(np.maximum(flow_conf, np.maximum(track_conf * 0.7, p3d_conf)), 0.0, 1.0)
    return {
        "L0": v_l0.astype(np.float32),
        "L1": v_l1.astype(np.float32),
        "L2": v_l2.astype(np.float32),
        "R0": v_r0.astype(np.float32),
        "R1": v_r1.astype(np.float32),
        "R2": v_r2.astype(np.float32),
    }, joint_conf


def apply_virtual_root_workspace_cone(tracks_pos_30hz: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """虚拟根部指向锥与 OSR6 六连杆并联工作空间几何保护：

    当主轴 L0 接近上止点 (>82) 或下止点 (<18) 时，真实并联舵机可用摆角收窄；
    按平滑余弦锥包络收缩副轴偏离中心 (50) 的幅度，既消除舵机极限干涉，又让运动轨迹呈自然椭圆纺锤形。
    """
    if "L0" not in tracks_pos_30hz:
        return tracks_pos_30hz
    l0 = tracks_pos_30hz["L0"]
    # 距离中位 50 的归一化偏离度 u in [0, 1]
    u = np.clip(np.abs(l0 - 50.0) / 50.0, 0.0, 1.0)
    # 中心行程保持 100% 副轴摆幅，顶底极端点温和收窄至 78%（兼顾六连杆保护与饱满副轴行程）
    cone_scale = (1.0 - 0.22 * (u ** 2.2)).astype(np.float32)

    out = dict(tracks_pos_30hz)
    for ax in ("L1", "L2", "R0", "R1", "R2"):
        if ax in out:
            out[ax] = (50.0 + (out[ax] - 50.0) * cone_scale).astype(np.float32)
    return out
