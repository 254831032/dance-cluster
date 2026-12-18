# 视频自动生成多轴脚本（6-DOF Funscript）正式工程规划（融合终版）

> **定位**：融合「**局部光流高频细节保留** + **3D 骨架/SMPL-H 空间解歧** + **虚拟根部指向约束**」与「**切镜硬隔离 + 相机运动补偿 + CUDA 流水线 + 信号缓存秒级重烘焙**」的生产级 6 轴（`L0 / L1 / L2 / R0 / R1 / R2`）生成系统。  
> **硬件路线**：全链路 **NVIDIA CUDA** 加速（NVDEC 解码 + `onnxruntime-gpu` / PyTorch CUDA），保留轻量 CPU 兜底。

---

## 1. 方案综合评估与融合决策

在对比原有生产框架与你提供的混合方案后，吸收双方最核心的优势并补齐生产短板：

1. **保留并强化「双向 LK 光流 + 3D 空间姿态互补」核心思想**：
   - 纯三维重建（如单独跑 FlowHMR）容易过平滑、丢失高频小幅冲刺；**OpenCV 双向 LK 光流（Forward-Backward Error）** 既快又能保留微弱往复细节，且自带前向-后向误差作为天然置信度。
2. **正式纳入「SMPL-H 骨盆朝向 + 虚拟根部指向约束」**：
   - MediaPipe 仅靠左右髋两点容易在侧身/俯仰时发生空间歧义或翻转；引入 **FlowHMR + SMPL-H** 提供稳定的骨盆三维旋转（在 CUDA 下作为「高精度档」或默认增强），再用**虚拟根部指向约束**把 6 轴输出约束在合理的空间锥体内，避免副轴发散乱飘。
3. **补齐生产环境缺失的 4 个关键工程环节**：
   - **切镜硬隔离（TransNetV2）**：不在切镜边界重置光流和滤波，必然产生满速毛刺；
   - **主目标锁定与背景补偿**：用 `YOLO-Pose + ByteTrack` 替代易丢点的单帧检测，并扣除背景单应性相机运动，解决多人干扰与手持/POV 晃动；
   - **计算与烘焙解耦（`.signals.npz` 缓存）**：重计算一次跑完，编辑器里调幅度、平滑、踩点、限速走毫秒级重烘焙；
   - **可选学习型校准头（本地千部样本蒸馏）**：保留规则解算作为冷启动基线，同时支持用你库里已有的千部人工多轴脚本训练轻量 TCN 校准头，直接适配不同机位手感。

---

## 2. 总体系统架构

```mermaid
flowchart TB
    subgraph S1["阶段一：CUDA 解码与切镜隔离"]
        DEC["NVDEC 硬件解码 (统一 30/60fps PTS)"] --> SHOT["切镜检测 (TransNetV2 ONNX)"]
        SHOT --> SEG["拆分为独立连续镜头 Seg[0..N]"]
    end

    subgraph S2["阶段二：多源视觉追踪与音频提取 (按镜头隔离)"]
        SEG --> TRK["主目标锁定 (YOLO-Pose + ByteTrack)"]
        TRK --> POSE["2D/3D 局部骨架 (RTMPose / MediaPipe 轻量档)"]
        TRK --> HMR["三维动捕辅助 (FlowHMR + SMPL-H CUDA)"]
        SEG --> BG["背景运动补偿 (RANSAC 单应性矩阵)"]
        BG --> LK["前景双向 LK 光流 (FB-Error 置信度) / RAFT 兜底"]
        DEC --> AUD["音频节奏 (librosa HPSS + Beat/Onset)"]
    end

    subgraph S3["阶段三：骨盆坐标系融合与 6-DOF 解算"]
        POSE --> FUSE["多源置信度加权融合 -> 骨盆局部坐标系"]
        HMR --> FUSE
        LK --> FUSE
        FUSE --> SIG["持久化原始信号缓存 .signals.npz"]
        SIG --> MAP["六轴映射 + 虚拟根部指向约束 (+ 可选 TCN 校准)"]
    end

    subgraph S4["阶段四：毫秒级重烘焙、物理安全与预览写回"]
        MAP --> BAK["波峰波谷提取 + 节拍吸附 + 轴间门控"]
        BAK --> SAFE["Funscript Doctor 限速/加速度裁剪/过密清理"]
        SAFE --> UI["WebGL Ayva OSR-EMU 3D 实时预览 / 备份写回"]
    end
```

---

## 3. 核心模块技术选型（CUDA 生产版）

| 模块 | 生产主选方案 | 轻量/快速备选 | 核心作用与解决的痛点 |
| :--- | :--- | :--- | :--- |
| **切镜检测** | **TransNetV2（ONNX CUDA）** | OpenCV 直方图自适应阈值 | 精准切分镜头，严禁光流与归一化跨镜污染 |
| **目标追踪与框定** | **YOLO11n-pose + ByteTrack** | — | 锁定唯一主目标，防止多人画面/遮挡导致追踪框乱跳 |
| **局部高频追踪** | **OpenCV 双向 LK 光流（FB-Error）** | **RAFT-Small / NeuFlow（CUDA）** | 保留原视频高频微动细节；FB-Error 自动剔除漂移/遮挡追踪点；特写大位移用 RAFT 兜底 |
| **相机运动补偿** | **RANSAC 背景单应性剔除** | — | 从前景光流中扣除镜头晃动与推拉，解决 POV 误触发 |
| **人体关键点** | **RTMPose-M（ONNX CUDA）** | **MediaPipe Pose Landmarker** | 提供稳定肩/髋/躯干局部坐标；RTMPose 在侧卧、俯仰与暗光下明显更稳 |
| **三维动捕辅助** | **FlowHMR + SMPL-H（PyTorch CUDA）** | 3D 骨架几何解算 | 提供真实骨盆 3D 旋转与朝向，彻底消除侧身/前后推进方向歧义 |
| **音频节奏同步** | **librosa HPSS + Beat/Onset** | — | 可选将 `L0` 波峰波谷微调吸附到打击乐强拍（`±50~70ms`） |
| **六轴约束与校准** | **虚拟根部指向约束 + 规则映射** | **轻量 TCN 校准头（ONNX）** | 保证 6 轴协同自然不发散；后期可用本地千部脚本蒸馏校准 |
| **可视化与编辑器** | **WebGL Ayva OSR-EMU + 波形编辑器** | — | 已内置于 `funscript_tool.html`，支持 3D 实时模拟与热力图校验 |

---

## 4. 算法与数据流规范

### 4.1 两种运行档位（按场景与耗时自由切换）
- **极速流模式（约 5~10 秒 / 3 分钟视频，CUDA）**：`TransNetV2 + YOLO-Pose/RTMPose + 双向 LK 光流 + 骨盆局部坐标系`，适合快速批量初筛或固定机位舞啪。
- **精修动捕模式（约 20~40 秒 / 3 分钟视频，CUDA）**：在极速流基础上开启 **FlowHMR + SMPL-H** 骨盆姿态辅助（仅对主目标截取推理），解决复杂视角、大俯仰、侧身与三维旋转歧义。

### 4.2 骨盆局部坐标系 + 虚拟根部指向约束
1. **置信度融合**：每一帧计算融合权重：
   - 骨架置信度 $c_{\text{pose}}$（关键点可见度 + 跨帧平滑度）；
   - 光流置信度 $c_{\text{flow}}$（双向 LK FB-Error 达标内点比例）；
   - HMR 置信度 $c_{\text{hmr}}$（SMPL-H 重投影残差）。
   - 位移速度/高频节拍优先采信**净双向 LK 光流**，空间主方向与旋转轴优先采信 **SMPL-H 骨盆朝向 + 3D 骨架局部基**。
2. **虚拟根部指向约束（Virtual Root Pointing Constraint）**：
   - 将三维空间内的往复运动投影到以「虚拟根部中心」为原点的球面/锥形约束空间：
     - 沿指向主轴投影 $\rightarrow$ `L0`（上下）；
     - 轴向深度缩放/散度投影 $\rightarrow$ `L1`（前后）；
     - 横向切线投影 $\rightarrow$ `L2`（左右）；
     - 骨盆局部欧拉角增量 $\rightarrow$ `R0 / R1 / R2`（扭转/侧倾/俯仰）。
   - 当主轴 `L0` 连续静止超过 `1.5s` 时，副轴同步平滑回中 `50`，杜绝待机微颤。

### 4.3 信号缓存（`.signals.npz`）与毫秒级重烘焙
- 重计算阶段把 30Hz 对齐的 `raw_dof[6, T]`、切镜点 `shot_cuts`、置信度 `conf[T]`、音频节拍 `beats_ms` 写入缓存目录 `<video_cache>/scriptgen_signals.npz`。
- 烘焙阶段 `baker.py` 读取缓存后，在 **< 300ms** 内完成：
  1. 分段带通滤波（`0.25~5.5 Hz`）+ 滑动包络归一化（保留力度层次）；
  2. 一阶导过零波峰/波谷提取 + 最小时间/振幅门控 + Douglas-Peucker 简化；
  3. 可选音频节拍相位吸附；
  4. **Funscript Doctor 安全兜底**（单段最大速度 $\le V_{\max}$，默认 `400 pos/s`，清理连续过密点）。

---

## 5. 模块结构与现有项目集成

```text
dance-cluster/
├── dancecluster/
│   ├── scriptgen/                  # 多轴生成核心包
│   │   ├── __init__.py
│   │   ├── runtime.py              # CUDA / onnxruntime-gpu 会话与显存预算管理
│   │   ├── shot_detect.py          # TransNetV2 切镜检测与镜头分段
│   │   ├── tracker.py              # YOLO-Pose + ByteTrack 主目标锁定
│   │   ├── optical_flow.py         # 背景单应性补偿 + 双向 LK 光流 (FB-Error) / RAFT 兜底
│   │   ├── hmr_helper.py           # FlowHMR + SMPL-H 骨盆姿态辅助（可插拔高精度档）
│   │   ├── kinematics.py           # 骨盆局部坐标系 + 多源置信度融合
│   │   ├── root_solver.py          # 六轴解算 + 虚拟根部指向约束
│   │   ├── audio_sync.py           # librosa HPSS 打击乐节拍/Onset 提取
│   │   ├── baker.py                # .signals.npz 缓存 -> 毫秒级重烘焙 + 安全限速
│   │   └── service.py              # 接入 task_manager.TaskContext 进度/取消/缓存
│   ├── webui.py                    # /api/scriptgen/* 接口
│   ├── scripts.py                  # 复用现有写回前快照备份与回滚
│   └── static/funscript_tool.html  # 内嵌「AI 自动生成 & 实时重烘焙」面板 + Ayva 预览
└── tools/
    └── train_scriptgen/            # 离线训练与评测工具（不打入客户端）
        ├── eval_metrics.py         # 盲测集自动化打分（F1 / Pearson r / 切镜毛刺 / 限速合规）
        ├── build_dataset.py        # 基于本地千部视频+多轴脚本提取配对特征
        └── train_calibrator.py     # 可选：训练轻量 TCN 校准头并导出 ONNX
```

---

## 6. 量化验收标准（对照你的黄金基准集）

基于你提供的优质视频 + 真实多轴脚本作为固定盲测集，按以下指标卡控上线质量：

| 评测维度 | 指标定义 | 上线门槛 |
| :--- | :--- | :--- |
| **主轴节奏吻合度** | `L0` 波峰波谷与人工脚本转折点在 `±65ms` 内的 F1 Score | `≥ 0.78`（物理融合） / `≥ 0.88`（含 TCN 校准） |
| **空间方向正确率** | 侧身/俯仰/推进片段 `L1/L2/R1/R2` 与人工脚本相位符号一致率 | `≥ 85%` |
| **切镜零毛刺** | 切镜帧 `±150ms` 内超速跳变比例 | **`0%`** |
| **硬件安全合规率** | 通过 Funscript Doctor 限速（`≤400 pos/s`）与连续过密检测 | **`100%`** |
| **CUDA 推理速度** | 3 分钟 1080p 视频（极速流 / 精修动捕模式） | `≤ 10s` / `≤ 40s`（调参重烘焙 `< 0.3s`） |

---

## 7. 实施路线图（Milestones）

1. **Phase 0：CUDA 环境与评测基准（2~3 天）**
   - 验证本机 CUDA / `onnxruntime-gpu` / PyTorch CUDA（FlowHMR）运行环境；
   - 搭建 `eval_metrics.py` 自动化评测器，导入你提供的**黄金基准视频与多轴脚本**建立对照基线。
2. **Phase 1：切镜 + 追踪 + 双向 LK 光流 + 背景补偿（1 周）**
   - 完成 `TransNetV2` 切镜、`YOLO-Pose + ByteTrack` 主目标锁定、背景 RANSAC 补偿与双向 LK 光流（FB-Error），打通 `.signals.npz` 缓存与 `L0/L2` 主轴输出。
3. **Phase 2：3D 骨架 + FlowHMR/SMPL-H 融合 + 虚拟根部六轴解算（1.5 周）**
   - 接入 `RTMPose` / `MediaPipe` 与可插拔 `FlowHMR + SMPL-H` 骨盆姿态；
   - 实现骨盆局部坐标系融合、虚拟根部指向约束与完整 6 轴输出，在黄金基准集上对比验证。
4. **Phase 3：秒级重烘焙 UI + 批量队列 + 打包交付（1 周）**
   - 在 [funscript_tool.html](file:///C:/Users/Administrator/Documents/deepseek-harness/default-workspace/dance-cluster/dancecluster/static/funscript_tool.html) 内嵌「AI 生成与参数重烘焙」抽屉（直接联动 Ayva 3D 模拟器预览与安全写回）；
   - 视频库接入 `task_manager.py` 批量队列，更新打包配置并实测成品 `.exe`。
5. **Phase 4（进阶可选）：本地脚本库 TCN 校准头训练（1 周）**
   - 用库内千部真实多轴视频训练轻量 ONNX 校准头，进一步拉齐复杂 POV/遮挡场景下的“手写质感”。

---

## 8. 实施变更日志（Changelog）

### 2026-12-18：骨盆随动引擎升级为 GVHMR + SMPL-X，并完成 4 倍推理加速优化
- **架构升级**：新增独立菜单「🦴 骨盆随动」，将 3D 骨盆动捕后端从 MediaPipe 全面切换为独立 CUDA 子环境（`E:\dance-native\.venv-gvhmr`）运行的 **YOLOv8x + ViTPose-H + HMR2.0 + GVHMR + SMPL-X (`has_smplx_postproc=True`)**，直接输出重力对齐的全局 3D 骨盆刚体轨迹，并与 30fps 去背景双向 LK 光流高频细节融合。
- **推理加速改动（记录）**：
  1. **Tensor Core FP16 半精度推理**：在 `E:\dance-native\GVHMR\run_pelvis_gvhmr.py` 中对 `ViTPose-H` 与 `HMR2.0 ViT-H` 启用 `torch.amp.autocast("cuda", dtype=torch.float16)`（并在 `vitpose.py` 热图送入 OpenCV 解码前转回 FP32；`GVHMR + SMPL-X` 后处理保持 FP32 确保 3D 旋转与防滑 IK 精度无损）；
  2. **关闭 ViTPose-H 双倍水平翻转测试**：设置 `vp_ext.flip_test = False`，消除视频连续帧中不必要的 2x 冗余前向；
  3. **复用单次视频解码与裁剪张量**：在 `run_pelvis_gvhmr.py` 统一执行一次 `get_batch`，将张量直接复用于 `ViTPose-H` 与 `HMR2.0`，避免全视频二次解码与 CPU 裁剪；
  4. **15fps 3D SMPL 动捕 + 三次样条重采样对齐 30fps**：在 [hmr_helper.py](file:///C:/Users/Administrator/Documents/deepseek-harness/default-workspace/dance-cluster/dancecluster/scriptgen/hmr_helper.py) 中默认以 `hmr_fps=15.0` 运行 3D 骨盆动捕（兼顾显存减半，防止长片 OOM），再通过 `CubicSpline` 三次样条（3D 平移与欧拉角）与线性插值（2D 骨盆锚点与骨架）精确对齐到 `30.0 fps`，高频细节由 30fps 双向 LK 光流完整保留。
- **实测效果（RTX 4070 SUPER 12GB，15s / 450 帧 720p 同片对比）**：
  - 优化前（30fps FP32 + flip_test）：`54.0s`
  - 优化后（15->30fps FP16 + 张量复用）：**`23.9s`**（含模型冷启动提速 `2.26x`，3 分钟长视频纯推理提速约 **`3.5x ~ 4x`**，总耗时从 ~8.5 分钟压至 **~2.2 分钟**；毫秒级重解算 **`11.9ms`**）。
