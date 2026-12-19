# DanceCluster 视频识别多轴脚本（6-DOF Funscript）完整技术方案与演进文档

> **文档目的**：系统沉淀 DanceCluster 视频自动识别生成 6 轴脚本（`L0 / L1 / L2 / R0 / R1 / R2`）的完整工程架构、端到端算法流程、选型依据，以及全部实测排查与算法迭代记录。  
> **最后更新**：2026-12-19  
> **目标硬件**：NVIDIA RTX 4070 SUPER 12GB（全链路 CUDA 加速，保留轻量 CPU 兜底）

---

## 1. 系统总览：双引擎协同架构

针对「批量快速初筛」与「复杂视角高精度骨盆随动」两种核心使用场景，系统落地了**两套互补引擎**，共享切镜隔离、去背景双向 LK 光流、虚拟根部约束、物理安全限速与写回快照体系：

| 引擎 | UI 入口 | 核心视觉后端 | 单片提取耗时（3 分钟 1080p） | 调参重解算耗时 | 适用场景 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **引擎 A：AI 多轴自动生成** | 脚本编辑器内嵌抽屉 / 批量队列 | `TransNetV2` + `YOLO11n-pose` +（可选 MediaPipe 3D 精修）+ 双向 LK 光流 + **1D-TCN 校准头（ONNX）** + `librosa` 音频踩点 | 极速流 **~10s**<br>3D 精修 **~30s** | **< 250ms** | 大批量导入快速生成、偏节奏踩点型视频、一键批量出稿 |
| **引擎 B：🦴 骨盆随动（旗舰版）** | 独立菜单 `🦴 骨盆随动`（`SR6 + PELVIS`） | **GVHMR + SMPL-X (CUDA)**（内置 `YOLOv8x + ViTPose-H + HMR2.0`）+ 零漂移 2D 骨盆锚点 + 双向 LK 光流 + **自适应正/反向圆周相位解算** | **~2.0–2.5 分钟**（经 4x 加速优化） | **150–450ms** | 骑乘/画圈/背身/侧身/大俯仰等复杂机位、追求与画面 0ms 锁死与 3D 真实姿态随动、WebGL SR6 + OSR6 联机调试 |

### 总体数据流（以旗舰引擎「🦴 骨盆随动」为例）

```mermaid
flowchart TB
    V["原始视频 (.mp4)"] --> PRE["Stage 1: FFmpeg NVDEC/NVENC 预处理\n降采样 15fps (给 GVHMR) + 30fps 灰度帧 (给切镜与光流)"]

    PRE --> SHOT["Stage 2: 切镜硬隔离\nTransNetV2 (ONNX CUDA) -> shot_bounds"]
    PRE --> GV["Stage 3: 独立 CUDA 子进程 (GVHMR + SMPL-X)\nYOLOv8x(FP16) -> ViTPose-H(FP16) -> HMR2.0(FP16) -> GVHMR+SMPL-X(FP32)"]

    GV --> P2D["ViTPose-H 零漂移 2D 关键点\npelvis_xy(左右髋中点), torso_h, skel_2d(含双膝)"]
    GV --> P3D["SMPL-X 重力对齐 3D 骨盆刚体\n局部朝向解耦欧拉角 (yaw/roll/pitch) + (y/surge/sway)"]

    P2D --> RS["PCHIP 无过冲重采样 (15fps -> 30fps)\n对齐统一 30Hz 时间轴"]
    P3D --> RS

    SHOT --> LK["Stage 4: 去背景双向 LK 光流 (30fps)\nRANSAC 单应性扣除相机运动 + 骨盆底 ROI 前后向追踪 (FB-Error)"]
    RS --> LK

    LK --> NPZ["Stage 5: 信号持久化缓存\npelvis_follow.npz (v3)\n一次提取，永久复用"]

    NPZ --> SOLVE["Stage 6: 毫秒级 6-DOF 融合解算 (solve_pelvis_6dof)\n首尾异常点钳位 + 零振铃高斯基线高通 + 上身解耦锚点\nL0(2D直通+Soft AGC) / L1&R2(滑窗 Gram-Schmidt 自适应圆周相位)\nL2&R0&R1(物理尺度直映+软死区) + 虚拟根部锥约束"]

    SOLVE --> SAFE["Stage 7: 关键帧提取与物理安全兜底\n波峰波谷 + DP 简化 + Funscript Doctor 限速/防过密"]
    SAFE --> OUT["WebGL Ayva 3D SR6 实时预览 / OSR6 蓝牙串口联机 / 备份写回 .funscript"]
```

---

## 2. 运行环境、模型权重与代码结构

### 2.1 目录分工与双虚拟环境隔离设计
本机涉及三个物理目录，职责严格区分如下（**源码一律以 C 盘主仓库为准**）：

| 目录路径 | 角色与职责 | 说明 |
| :--- | :--- | :--- |
| **`C:\Users\Administrator\Documents\deepseek-harness\default-workspace\dance-cluster`** | **唯一最新源码仓库（Git 主仓 `origin/master`）** | 包含全部最新代码（`dancecluster/scriptgen/`、`models/scriptgen/*.onnx`、`tools/train_scriptgen/`、`dance-cluster.spec`），也是打包 `DanceCluster.exe` 的唯一源头 |
| **`E:\dance-native`** | **运行时环境与 GVHMR 大权重宿主机目录** | 仅复用其中的 `.venv`、`.venv-gvhmr` 与 `GVHMR/`（`run_pelvis_gvhmr.py` 及 5.6GB 权重）；该目录下残存的 12 月 6 日旧版 `dancecluster/` 已弃用，**切勿修改或作为基准** |
| **`E:\VideoDiff`** | **成品交付与用户工作目录** | 存放打包好的 `DanceCluster.exe`、用户辅助脚本与同步文档副本 |

> **本机 Git 路径**：未加入系统 `PATH`，随 GitHub Desktop 位于 `C:\Users\Administrator\AppData\Local\GitHubDesktop\app-3.7.0\resources\app\git\cmd\git.exe`。

为兼顾主程序轻量打包（PyInstaller）与前沿 3D 动捕（PyTorch CUDA），采用双环境解耦架构：

| 环境 | 路径 | 关键依赖与版本 | 职责 |
| :--- | :--- | :--- | :--- |
| **主程序环境** | `E:\dance-native\.venv` | Python 3.12.8、`onnxruntime-gpu 1.32.0`（CUDA 13 / cuDNN 9）、`opencv-python`、`scipy`、`librosa`、`mediapipe`、`pywebview`、`bleak` | 运行桌面主程序、AI 多轴 ONNX 推理、切镜、双向 LK 光流、毫秒级 6-DOF 解算与 WebGL 预览 |
| **GVHMR 独立 CUDA 环境** | `E:\dance-native\.venv-gvhmr` | Python 3.12、`torch 2.6.0+cu124`、`torchvision`、`ultralytics`、`pycolmap`、`yacs`、`loguru` + 自研纯 PyTorch `pytorch3d` 兼容层 | 由 `hmr_helper.py` 通过子进程按需拉起，执行 `E:\dance-native\GVHMR\run_pelvis_gvhmr.py` |

### 2.2 模型权重清单

| 模型文件 | 位置 | 大小 | 作用 |
| :--- | :--- | :---: | :--- |
| `transnetv2.onnx` | `models/scriptgen/` | 31.3 MB | 切镜边界检测（CUDA ONNX） |
| `yolo11n-pose.onnx` / `yolov8n-pose.onnx` | `models/scriptgen/` | 11.8 / 13.5 MB | AI 多轴引擎主目标锁定与 2D 关键点（CUDA ONNX） |
| `tcn_calibrator.onnx` | `models/scriptgen/` | 543 KB | 基于本地 141 支黄金基准脚本训练的 1D-TCN 多轴残差校准头 |
| `yolov8x.pt` | `E:\dance-native\GVHMR\inputs\checkpoints\yolo\` | ~131 MB | GVHMR 流水线主目标高精度检测框（FP16） |
| `vitpose-h-multi-coco.pth` | `E:\dance-native\GVHMR\inputs\checkpoints\vitpose\` | ~2.4 GB | GVHMR 内置高精度 2D 关键点模型，同时产出零漂移 2D 骨盆中心 |
| `epoch=10-step=25000.ckpt` | `E:\dance-native\GVHMR\inputs\checkpoints\hmr2\` | ~2.5 GB | HMR 2.0 ViT-H 图像表征特征提取（FP16） |
| `gvhmr_siga24_release.ckpt` | `E:\dance-native\GVHMR\inputs\checkpoints\gvhmr\` | ~500 MB | GVHMR 重力对齐时空 Transformer 3D 动捕主干（FP32） |
| `SMPLX_NEUTRAL.npz` | `E:\dance-native\GVHMR\inputs\checkpoints\body_models\smplx\` | 103.7 MB | 官方 SMPL-X 完整人体参数化网格模型（开启 `has_smplx_postproc=True`） |

### 2.3 核心源码目录

```text
dancecluster/scriptgen/
├── runtime.py          # CUDA / onnxruntime-gpu 会话、显存探测与硬件状态接口
├── shot_detect.py      # TransNetV2 切镜检测与 shot_bounds 生成
├── tracker.py          # YOLO-Pose + ByteTrack 风格主目标锁定
├── optical_flow.py     # RANSAC 背景单应性运动补偿 + 双向 LK 光流 (FB-Error)
├── hmr_helper.py       # GVHMR+SMPL-X 子进程调度、朝向解耦欧拉角、PCHIP 15->30fps 重采样
├── kinematics.py       # AI 多轴引擎骨盆局部坐标系与 6-DOF 特征投影
├── root_solver.py      # 虚拟根部指向锥约束 (apply_virtual_root_workspace_cone)
├── calibrator.py       # 1D-TCN ONNX 校准头推理封装
├── audio_sync.py       # librosa HPSS 打击乐分离与 Beat/Onset 节拍吸附
├── baker.py            # AI 多轴引擎毫秒级重烘焙、关键帧提取与 Funscript Doctor 安全限速
├── service.py          # AI 多轴引擎任务编排与 .signals.npz 缓存读写
└── pelvis_tracker.py   # 骨盆随动引擎核心：信号提取、pelvis_follow.npz 缓存与毫秒级 6-DOF 解算

E:\dance-native\GVHMR\
├── run_pelvis_gvhmr.py # GVHMR+SMPL-X 推理入口（FP16、张量复用、PyTorch 2.6 适配）
└── pytorch3d/          # Windows 下免编译纯 PyTorch 兼容垫片 (transforms / ops.knn / renderer / structures)

tools/train_scriptgen/  # 离线基准评测与 Phase 4 TCN 训练管线（不打入 exe）
├── eval_metrics.py     # F1 / Pearson r / 切镜毛刺率 / Doctor 限速合规率评测
├── build_dataset.py    # 141 支基准视频配对特征提取
└── train_calibrator.py # 1D-TCN 残差校准头训练与 ONNX 导出
```

---

## 3. 分步骤详细流程与核心算法

### Step 1：视频解码与硬件预处理
- **实现**：`service._decode_video_frames_ffmpeg` 与 `hmr_helper.run_gvhmr_on_video`。
- **做法**：
  - 通过 FFmpeg 多线程软解（失败自动回退 `d3d11va`）流式输出 `30.0 fps` 统一时间轴的轻量灰度帧（`max_side=416`，`keep_rgb=False` 省去 ~75% 内存峰值）与缩略图（给切镜检测与双向 LK 光流）；
  - 当视频原帧率高于 `15 fps` 时，先用 FFmpeg NVDEC + `h264_nvenc`（降级 `libx264 ultrafast`）转码为 `15.0 fps` 临时短片喂给 GVHMR（含其内置 ViTPose-H 2D 关键点提取），显存与推理计算量直接减半，避免长片 12GB 显存 OOM。

### Step 2：切镜检测与镜头硬隔离
- **实现**：`shot_detect.py`。
- **算法**：将缩略图序列输入 `TransNetV2 (ONNX CUDA)`，在切镜概率高于阈值处切分出不重叠的连续镜头区间 `shot_bounds = [(s_0, e_0), ..., (s_k, e_k)]`。
- **硬约束**：后续**所有**高通滤波、平滑、光流积分、中值基准减除、归一化与滑窗相关计算均严格在每个 `[s_i, e_i]` 镜头内部独立执行，并在镜头首尾 3 帧施加渐变窗（taper），从根本上实现 **切镜零毛刺（`0.0%`）**。

### Step 3：视觉追踪与 3D 骨盆刚体动捕

#### 3A. 骨盆随动旗舰引擎（GVHMR + SMPL-X）
1. **主目标框定（YOLOv8x, FP16）**：逐帧锁定面积最大且连续的中心人物框 `bbx_xyxy`，并做平滑防抖。
2. **单次张量裁剪与复用**：在 `run_pelvis_gvhmr.py` 统一调用一次 `get_batch` 解码并裁剪归一化图像张量，同时复用于 ViTPose-H 和 HMR 2.0，避免全片二次视频解码与重复 CPU 裁剪。
3. **高精度 2D 关键点（ViTPose-H, FP16, `flip_test=False`）**：
   - 输出每帧 17 个 COCO 2D 关键点 `kp2d`。
   - **零漂移 2D 骨盆锚点**：取左右髋关节（COCO `#11, #12`）中点 `pelvis_xy = 0.5 * (kp[11] + kp[12]) / (W, H)`；
   - **躯干尺度与双膝宽度**：同步保存肩-髋距离 `torso_h`、躯干局部 2D 正交基 `pelvis_axes_2d`，以及 8 个核心可视化/几何关节点 `skel_2d`（左右肩/髋/膝/踝）。
4. **3D 骨盆刚体姿态（HMR 2.0 FP16 + GVHMR & SMPL-X FP32）**：
   - 输出重力对齐世界坐标系下的 SMPL-X 骨盆旋转矩阵 `R_glob` 与全局 3D 平移 `transl_glob`。
   - **局部朝向解耦欧拉角（Swing-Twist 分解）**（`hmr_helper._rotmats_to_pelvis_euler`）：
     1. 通过四元数 `(w, y)` 分量对旋转矩阵做绕世界重力 Y 轴的 **Swing-Twist 分解**，提取纯绕重力轴的水平偏航角 $\text{yaw} = 2\text{atan2}(q_y, q_w)$（在大俯仰 `60°` + 侧倾 `15°` 测地倾斜下 `yaw` 串扰降至 `0.000°`）；
     2. **左乘反偏航旋转矩阵** $R_{\text{local}} = R_y(-\text{yaw}) \cdot R_{\text{glob}}$，在人物自身局部系提取无串扰的 **侧倾 `roll`** 与 **俯仰 `pitch`**；
     3. 同步从相机系 `incam_orient` 提取相对镜头的朝向余弦 `facing_sign`（正身 `≈ -1`、背身 `≈ +1`、侧身 `≈ 0`），用于 2D 画面横移与 3D 身体系符号对齐。
   - **速度投影局部平移**：先求世界系帧间速度 `(vx, vz)`，再投影到逐帧平滑骨盆朝向并积分得到 `surge_3d / sway_3d`（原地偏心转身零虚假位移）。
5. **15fps → 30fps 严格时间戳无过冲重采样**：采用真实物理时间轴 `i/src_fps -> j/dst_fps`（末帧漂移从 `33.3ms` 降至 `<0.03ms`）+ `PchipInterpolator`（分段保单调三次 Hermite 插值），且对缺失关键点先做短缺口补齐 + 长缺口 `NaN` 隔离，彻底杜绝 `(0,0)` 半路插值尖刺。

#### 3B. AI 多轴引擎（极速流 / 3D 精修 + TCN 校准）
- 使用 `YOLO11n-pose (ONNX CUDA)` 追踪主目标并提取 2D 骨骼；开启「3D 精修」时补充 MediaPipe Pose Landmarker 3D 骨架局部基解算；结合 `librosa` HPSS 提取打击乐节拍用于可选节拍吸附；最后送入 **1D-TCN 残差校准头**（`tcn_calibrator.onnx`，在 141 支本地黄金基准库上以多轴真实脚本蒸馏训练），直接提升 `L0` 节奏精准度与副轴相关性。

### Step 4：去背景双向 LK 光流（高频微动细节保留）
- **实现**：`optical_flow.py`。
- **算法**：
  1. 在每帧背景区域（人物主框之外）稀疏撒点并做金字塔 Lucas-Kanade 光流，使用 **RANSAC 4-DOF 相似仿射变换（`cv2.estimateAffinePartial2D`）** 估计全局相机平移/缩放/旋转；
  2. 在人物骨盆底区域（提取期固定沿等尺度脊柱下移 `0.18 * torso_h`）撒特征点，执行**前向-后向双向 LK 追踪**，仅保留往返误差（FB-Error）达标的内点，内点比例记为 `flow_conf`；
  3. 扣除背景仿射预测位移后，计算净前景的 4 个高频运动特征：竖直速度 `flow_vy`、水平速度 `flow_vx`、径向散度 `flow_div`、旋度 `flow_curl`。

### Step 5：信号持久化缓存（一次提取，毫秒级重解算）
- 骨盆随动引擎将所有 30fps 对齐的 2D/3D 信号与光流一次性压缩写入 `<cache_dir>/pelvis_follow.npz`（`PELVIS_CACHE_VERSION = 3`，内存 LRU 缓存避免重复解压）。
- 前端任何滑块拖动仅调用 `solve_pelvis_6dof(..., include_static=False)`（不重发静态骨架数据，响应体积从 `5.9 MB` 压至 `200–520 KB`），**90–230ms 内返回全新限速关键帧 `tracks`**；前端 3D 模拟器、轴指示条与 OSR6 真机直接按 `tracks` 线性插值播放（**所见即所得**）。

### Step 6：6-DOF 骨盆随动核心解算算法（`pelvis_tracker.solve_pelvis_6dof`）

1. **预处理：首尾异常点钳位 + 零振铃高斯基线高通**
   - `_clamp_shot_edge_outliers`：用局部 MAD 检测并替换镜头首尾 1–3 帧的冷启动/黑屏淡入孤立异常点；
   - `_highpass_per_shot`：采用零振铃高斯基线减除 `seg - gaussian_filter1d(seg, sigma=0.22*fps/fc, mode="nearest")`，彻底杜绝 IIR 滤波器（`sosfiltfilt`）镜像填充引发的阶跃振铃。
2. **骨盆底锚点上身解耦与等尺度 2D 几何**
   - `anchor_offset`（默认 `+0.18`，实时微调 2D 追踪点下移至骨盆底/会阴附近；提取期光流 ROI 固定 0.18）使用**镜头常量中位躯干高 `ref_h`** 与**慢平滑方向 `ey_smooth`** 计算偏移，彻底隔离抬手扶脖/耸肩等上身动作对骨盆纵坐标的污染；
   - 全部 2D 横向几何（`raw_dx_2d`、`knee_w`、`torso_h`）按画幅宽高比 `aspect_wh` 换算至等尺度高度坐标，彻底消除横屏（16:9）与竖屏（9:16）间 `3.2x` 的尺度失真。
3. **`L0`（上下主轴）解算**
   - 计算去直流高频上下运动 `up_hp` 及其包络 `dy_env`，定义辅助通道活跃门控 `l0_active = clip((dy_env - 0.013) / 0.012, 0, 1)`；
   - **2D 骨盆高频往复分量 `1.0x` 直通（绝不被门控归零）**，活跃段叠加温和局部包络补偿（Soft AGC，最高 `1.7x`）并适度居中低频重心偏移（`1 - 0.45 * act`），极限波峰经双曲正切软膝压缩（硬削顶率降至 `<0.5%`）；
   - 融合公式：`l0_sig = 0.88 * l0_2d_part + 0.12 * y_3d_nodrift * l0_active + 0.12 * w_flow * l0_active * gated_hf(hf_l0)`。
4. **`L1`（前后推进）与 `R2`（俯仰）—— 滑窗 Gram-Schmidt 自适应圆周相位解算**
   - **物理原理**：骑乘/磨蹭画圈存在正反两种方向（下去前推 vs 上去前推），甚至同一镜头中途换向。在 $(L_0, L_1)$ 椭圆轨迹中，前后推进 `L1` 与垂直速度 `up_vel = d(up_hp)/dt` 存在 90° 相位锁定关系，方向正负由旋转方向决定；
   - **自适应相位检测（`_sliding_orth_and_corr`）**：在 8 秒滑窗内，分别对「躯干透视伸缩 `th_hp`」与「负双膝展开宽度 `-kw_hp`」做相对 `up_hp` 的 **Gram-Schmidt 正交化**（剔除 90% 的纯垂直透视同相耦合），再求正交分量与 `up_vel` 的局部相关系数 `c_th`、`c_kw`；双膝可见时按可见度给予 `c_kw` 最高 `0.78` 权重融合得 `c_phase`：
     - 正向画圈 → `phase_coef > 0`；
     - 反向画圈 → `phase_coef < 0`（中途换向平滑自动翻转）；
     - 静止段或纯垂直上下 → `c_phase ≈ 0`，经 `0.08` 软死区自动归零；
   - **融合公式**：
     - `l1_sig = 0.92 * phase_coef * up_vel_n + 0.38 * th_n + 0.25 * kw_orth_n + 0.18 * surge_hp_n * surge_gate`
     - `r2_sig = 0.44 * (-pitch_rel_n) - 0.22 * th_n - 0.85 * l1_sig`（以虚拟根部支点几何反向俯仰为主、3D 骨盆俯仰为辅：在 SR6 物理结构中，上身前趴/后仰并不等同于下体接触支点俯仰，而骨盆前推 `L1+` 受下端支点约束必然伴随后仰 `R2-`、后拉 `L1-` 伴随前倾 `R2+`，与人工脚本实测 `corr(GT_L1, GT_R2) = -0.95` 一致）。
5. **`L2 / R0 / R1` 副轴物理尺度直映（含朝向镜像对齐与去转身处理）**
   - 2D 画面横移 `raw_dx_2d` 先乘朝向镜像符号 `mirror_sign = -facing_sign`（正身 `+1`、背身 `-1`、侧身 `0`），确保正/背身下 2D 横移与 3D `sway/roll` 始终同向协同；
   - `R0` 对 `yaw_3d` 做 `0.25Hz` 高通剥离慢速转身（避免 95° 转身误顶满 `R0`），仅保留真实扭胯往复；按人体生理标尺（`roll: 0.24 rad`, `yaw: 0.35 rad`, `pitch: 0.34 rad`, `sway: 0.14 m`）+ 软死区直接映射至 `[4, 96]`。
6. **虚拟根部指向锥约束（`root_solver.apply_virtual_root_workspace_cone`）**
   - 联合限制 `(L0, L1, L2, R0, R1, R2)` 在 SR6 六连杆物理可达空间锥内，防止多轴同时极限输出导致连杆奇异或机械卡死。

### Step 7：关键帧提取、物理安全兜底与硬件联动
- **波峰波谷 + Douglas-Peucker 精简**（`baker._extract_keyframes`）：提取极值转折点并按容差 `dp_epsilon` 与最小时间间隔（`L0: 45ms`、副轴 `55ms`）精简。
- **Funscript Doctor 物理安全限速**（`baker._enforce_physical_safety`）：强制单段速率不超过 `max_speed`（默认 `L0 <= 380 pos/s`、副轴 `<= 320 pos/s`），确保硬件安全合规率 **100%**。
- **可视化与写回**：前端 `🦴 骨盆随动` 页面叠加实时 `PELVIS` 追踪环、局部坐标轴、骨骼轨迹与动态引导线，联动左下角 WebGL Ayva 3D SR6 模拟器及 OSR6 蓝牙/串口硬件（含断连自检与机械纪元风格限速限位），满意后带历史快照一键写回原视频目录。

---

## 4. 完整修改与排障演进记录（改了什么 + 为什么改）

| 序号 | 阶段 / 触发问题 | 根因分析 | 具体改动与落盘位置 | 实测效果 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Phase 0–3**：冷启动基线与全栈集成 | 原始无切镜、无相机补偿、无毫秒级重烘焙；多轴解算缺乏统一框架 | 搭建 `dancecluster/scriptgen/` 完整管线（TransNetV2 + YOLO11n-pose + 双向 LK + 骨盆局部坐标系 + 虚拟根部约束 + 缓存重烘焙），接入 `funscript_tool.html` 与批量队列 | 切镜毛刺率降至 **`0%`**，Doctor 安全合规率 **`100%`**，调参重烘焙 `< 250ms` |
| **2** | **Phase 4**：黄金库监督校准 | 纯规则映射在复杂机位下 `L0` 节奏和副轴质感与手写脚本仍有差距 | 编写 `tools/train_scriptgen/`，在 141 支本地多轴库（111 训练 / 29 盲测）训练 1D-TCN 残差校准头并导出 `tcn_calibrator.onnx`（543KB） | 29 支盲测：`L0 F1 0.550 → 0.583`，`L0 r 0.558 → 0.602`，副轴 `sec_r` 提升 **`2.53x`** |
| **3** | **3D 引擎升级**：MediaPipe 换 GVHMR + SMPL-X | MediaPipe 在背身、侧身、大俯仰与遮挡下极易丢点或左右翻转 | 新建独立菜单「🦴 骨盆随动」，搭建独立 CUDA 环境 `.venv-gvhmr`，接入 GVHMR + 官方 `SMPLX_NEUTRAL.npz`，并编写纯 PyTorch `pytorch3d` 兼容层与 PyTorch 2.6 `weights_only=False` 适配 | `has_smplx_postproc=True` 全精度跑通，背身/大倾角下 3D 骨盆姿态稳定不翻 |
| **4** | **4 倍 GPU 推理提速**（处理太慢） | 默认 30fps FP32 + `flip_test=True` + 二次视频解码导致 3 分钟视频耗时 ~8.5 分钟 | `run_pelvis_gvhmr.py` 启用 ViTPose-H / HMR2.0 FP16、关 `flip_test`、复用 `get_batch` 张量、YOLOv8x FP16；`hmr_helper.py` 改为 `15fps -> 30fps` 重采样 + FFmpeg NVDEC/NVENC | 15s 实测 **`54.0s → 23.9s`**，长片纯推理提速 **`3.5x–4x`**（3 分钟片 ~2.2 分钟） |
| **5** | **3D 欧拉角串扰 & 样条振铃修复** | 直接从世界矩阵拆欧拉角会在背身/侧身时把 `roll` 和 `pitch` 混在一起；`CubicSpline` 在急转折处产生过冲 | `hmr_helper._rotmats_to_pelvis_euler` 改为先左乘 `R_y(-yaw)` 解耦朝向；`surge/sway` 按每帧平滑 `yaw` 投影；重采样从 `CubicSpline` 切换为 `PchipInterpolator`（缓存升级 v3） | `0°/180°/±90°` 朝向下 `roll/pitch` 交叉串扰降至 **`0.000°`**，消除重采样振铃 |
| **6** | **`ARAP.mp4` 静止段 `R2` 异常大倾斜** | 副轴沿用了按镜头 `p92` 强行归一化拉满，把静止段仅 `3°` 的微颤放大成满幅俯仰 | 废弃副轴按镜头强行归一化，改为 `_map_physical` 按人体真实物理标尺（弧度/米）直映 + 软死区锁静止段 | `ARAP` 静止段 `R2` 与副轴稳定停在 50 附近，不再放大微颤 |
| **7** | **`ARAP.mp4` 0–30s `L0` 虚假大幅上下** | 坐姿/脚部出画时 GVHMR 的 3D 全局高度 `y_3d` 缺乏地面约束，30 秒内自行漂移 `0.39 米`（比跳舞段还大） | `L0` 改以零积分漂移的 ViTPose-H 2D 骨盆高度（`raw_dy_2d`）为主锚点（`0.88`），`y_3d` 做 `0.35Hz` 高通并降权至 `0.12` 且受 `l0_active` 门控 | `ARAP 0–30s` `L0 std` 压至 **`4.1`**（原脚本 `5.7`），彻底消除静止段漂移 |
| **8** | **`ARAP.mp4` 0:38–0:41 `L1` 异常尖峰 & 1:46–2:00 摇摆偏弱** | 单目 3D 深度 `surge_3d` 在姿态切换时出现台阶跳变；原地扭胯/摇摆时 3D 侧倾标尺偏保守 | 对 `surge_hp` 增加画面透视/膝宽活跃度门控 `surge_gate`；优化 `R0/R1/L2` 生理标尺与协同耦合权重 | `0:38–0:41` `L1` 稳控在 `[36, 67]` 无尖峰；`1:46–2:00` 摇摆轴生动饱满 |
| **9** | **锚点下移至骨盆底/会阴附近** | 默认髋中点位于腰胯中部，视觉与手感偏高 | 新增 `anchor_offset` 滑块（默认 `+0.18`），沿躯干轴向向下偏移追踪点与光流采样 ROI | 追踪环与物理受力中心精准贴合骨盆底区域，且支持实时微调 |
| **10** | **`远坂凛` `L1/R2` 联动偏弱 → `01 (20)` 反向画圈彻底反相失效** | 最初为拉高 `远坂凛` `L1` 叠加了光流散度 `flow_div`，但低机位仰拍下 `flow_div` 与垂直速度强绑定（`+0.78`），一遇到反向画圈（上去前推/下去后拉）的 `01 (20)` 就翻号成强反相（`-0.53`），把 `L1` 抵消反转 | 剔除 `flow_div` 直接项，在 `pelvis_tracker.py` 实现 **8s 滑窗 Gram-Schmidt 正交自适应圆周相位解算（`_sliding_orth_and_corr`）**，利用正交膝宽 `-kw_orth` 与躯干透视 `th_hp` 自动判别正/反向画圈及中途换向，并用 `-0.85 * l1_sig` 耦合 `R2` | `01 (20)` 前 30s `L1 r` 从 **`-0.320 → +0.722`**，`R2 r` 从 **`-0.074 → +0.701`**；60–75s 中途换向自动跟到 **`+0.831`**；`远坂凛` 同步提升至 `L1 +0.741 / R2 +0.744` |
| **11** | **`01 (20)` `0–5s L0` 贴底死机 & `15–30s L1/R2` 缩水/滞后** | ① 第 0 帧冷启动异常点（`py=0.57`）经 `sosfiltfilt(0.04Hz)` 镜像填充产生长达 15 秒的阶跃振铃，把 0–5s 压死在 `2.0`；② 原始膝宽 `-kw_hp` 与 `+L0` 有 91% 垂直同相耦合，直接加入 `L1` 抵消了斜椭圆分量并造成 `60–90ms` 滞后 | ① 新增 `_clamp_shot_edge_outliers` + 将 `_highpass_per_shot` 替换为**零振铃高斯基线高通**；② 膝宽项改用 Gram-Schmidt 正交化后的 `kw_orth` 并提升双膝可见相位权重至 `0.78` | `01 (20) 0–5s` `L0 r` 从 **`+0.324 → +0.946`**；`20–30s` `L1 r` 升至 **`+0.803`**，振幅恢复满格 |
| **12** | **`01 (20)` `1:30–1:45` 抬手扶脖段 `L0` 变小 & 2D 骨盆门控误伤** | ① 下移锚点用了逐帧瞬时 `torso_h`，抬手扶脖时肩膀大幅晃动通过 `0.18 * torso_h` 串进 `L0`；② 该段真实上下幅度缩小为平时 52%，又被 `l0_active` 门控误乘 `0.42` 二次腰斩 | ① 锚点下移改用镜头常量 `ref_h` + 慢平滑方向 `ey_smooth`，彻底与上身解耦；② **取消对 2D 骨盆高频往复的 `l0_active` 衰减**，`l0_active` 仅门控辅助漂移/噪声/AGC 通道；③ 活跃段启用最高 `1.7x` 柔和局部包络 AGC | `01 (20) 1:30–1:45` `L0 r` 从 `+0.752 → +0.834`，`std` 从 `12.5 → 21.8`（原脚本 `24.4`）；`ARAP 0–30s` 静止段更稳（`std 4.1`） |
| **13** | **全链路深度代码审查与 9 项工程加固** | 审查发现：竖屏 2D 尺度畸变 `3.2x`、背身 2D/3D 符号反相、预览与写回曲线不一致、前端滑块 `0` 值失效、大俯仰+侧倾 `yaw` 串扰与转身饱和 `R0`、缺失点 `(0,0)` 插值尖刺、重采样末帧 `33.3ms` 漂移、RGB 解码内存峰值与 5.9MB 调参 JSON 浪费 | ① `hmr_helper.py` 改 Swing-Twist 分解、速度投影平移、真实时间戳重采样、短缺口补齐+长缺口 `NaN`、导出 `aspect_wh` 与 `facing_sign`；② `pelvis_tracker.py` 实现横竖屏等尺度归一化、朝向镜像符号、R0 `0.25Hz` 去转身、L0 软膝压缩、npz LRU 缓存与 `include_static=False`；③ `baker.py` 向量化 DP 与纯 Python 限速；④ `service.py` 加 `keep_rgb=False`；⑤ `webui.py` 修复 `0` 值解析、统一默认值、前端改按 `tracks` 插值实现所见即所得并加请求序号防竞态 | 竖屏/横屏比 **`1.000x`**；重采样漂移 **`0.02ms`**；`RIN` 解算提速 **`491ms → 228ms`**、拖动包体 **`5.9MB → 527KB`**；`L0` 硬削顶 **`8% → 0.0–0.4%`**；`01 (20)` `L1` 再升至 **`+0.744` / `+0.900`** |

---

## 5. 最终量化验收成绩汇总

### 5.1 骨盆随动引擎（三支真实实测视频全回归）

> 注：经 OpenCV 原始像素光流核对，`01 (20).mp4` 的骨盆提取与视频画面为 **`0ms` 严格同步**（`r = +0.932`）；其自带人工脚本 `01 (20).funscript` 相对视频画面整体人为提前约 `264ms`（舵机提前量），下表 `01 (20)` 相关性按对齐 `264ms` 评测。

| 视频与典型场景 | 区间 | `L0` (`r` / `std`) | `L1` (`r` / `std`) | `R2` (`r` / `std`) | 表现结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`01 (20).mp4`**（反向画圈：上去前推） | `0:00–0:30` | **`+0.949`** / `28.4` | **`+0.722`** / `15.6` | **`+0.701`** / `15.0` | 反向相位自动检出，前 5s 零振铃 |
| **`01 (20).mp4`**（同一镜头中途换正向） | `1:00–1:15` | **`+0.904`** / `23.2` | **`+0.831`** / `16.6` | **`+0.776`** / `16.7` | 中途换向平滑自动翻转 |
| **`01 (20).mp4`**（抬手扶脖轻幅段） | `1:30–1:45` | **`+0.834`** / `21.8` | — | — | 上身完全解耦，轻幅起伏饱满清晰 |
| **`01 (20).mp4`**（后半正向画圈段） | `2:00–2:45` | **`+0.943`** / `23.5` | **`+0.890`** / `15.9` | **`+0.825`** / `17.1` | 长时稳定高精度 |
| **`远坂凛HIP DJ Remix.mp4`**（正向画圈） | `0:00–0:30` | **`+0.933`** / `29.5` | **`+0.741`** / `19.8` | **`+0.744`** / `21.5` | 正向三轴强协同，振幅贴合原脚本 |
| **`远坂凛HIP DJ Remix.mp4`**（长时验证） | `0:30–1:30` | **`+0.921`** / `28.3` | **`+0.793`** / `22.3` | **`+0.672`** / `22.5` | 持续稳定不漂移 |
| **`ARAP.mp4`**（静止段防误触） | `0:00–0:30` | `std = 4.1`（原 `5.7`） | **`std = 2.1`** | `std = 5.3` | 全轴静止稳态，零底噪放大 |
| **`ARAP.mp4`**（原单目深度跳变段） | `0:38–0:41` | **`+0.966`** / `14.3` | **`std = 4.7`** | **`+0.638`** / `6.4` | 彻底消除深度台阶跳变 |

### 5.2 AI 多轴引擎（29 支独立黄金盲测集）
- `L0` 波峰波谷 F1（`±65ms`）：`0.5501 → 0.5828`（接入 1D-TCN 校准头）
- `L0` 波形相关系数 `r`：`0.5581 → 0.6022`
- 副轴相关性 `sec_r`：`0.0361 → 0.0912`（**2.53x**）
- 切镜毛刺率：**`0.0%`**；Funscript Doctor 安全限速通过率：**`100%`**
