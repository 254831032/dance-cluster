# OSR6 脚本生成方案（视频 → 六轴脚本）

> 目标：从舞蹈视频自动生成 OSR6 六轴 `.funscript` 脚本。
> 数据：约 150 组「视频 + 正确脚本」配对样本。
> 本文档用于跨电脑交接，直接从这里继续。

---

## 一、目标与数据

### 目标
输入一段舞蹈视频（VAM / 街舞 / 编舞），输出 6 个标准 `.funscript`：

| 轴 | 后缀 | 含义 |
|---|---|---|
| L0 | `.funscript` | 上下（stroke 主轴） |
| L1 | `.sway.funscript` | 左右 |
| L2 | `.surge.funscript` | 前后 |
| R0 | `.twist.funscript` | 骨盆扭转（yaw） |
| R1 | `.pitch.funscript` | 骨盆俯仰（pitch） |
| R2 | `.roll.funscript` | 骨盆侧倾（roll） |

### 数据
- ~150 组「视频 + 正确脚本」配对，脚本是**标准答案（ground truth）**。
- 用这些样本做三件事：① 标定特征映射 ② 训练 1D 时序模型 ③ 评测误差闭环。

---

## 二、核心洞察

**OSR6 脚本本质是「髋部六自由度运动的量化编码」**：

```
L0/L1/L2 ← 髋中心在世界坐标下的 X/Y/Z 位移（去趋势）
R0/R1/R2 ← 骨盆朝向（髋-肩轴 + 髋宽轴建立的人体坐标系旋转）
```

所以问题归结为：**从视频骨架序列回归出六轴轨迹**，而不是从零训视觉大模型。

---

## 三、现有代码能力（复用，不重造）

| 能力 | 位置 |
|---|---|
| MediaPipe 33 点 3D 骨架提取 | `dancecluster/pose.py` |
| 切镜检测（直方图突变） | `pose.py._is_shot_cut` |
| 多人挑选 + ID 维持 | `pose.py._pick_person` |
| 归一化（髋中心原点 + 躯干缩放 + 人体坐标系 + 镜像） | `dancecluster/features.py` |
| 髋部区域光流 | `dancecluster/flow.py` |
| 音频（chroma/指纹/BPM） | `dancecluster/audio.py` |
| 六轴映射 + 校验 + 合并导出 | `dancecluster/funscript.py` |
| DTW | `dancecluster/dtw.py` / `fastdtw.py` |
| 样本库标记 | `videos.is_sample` 列 + `/api/videos/set_sample` |

---

## 四、整体架构（数据流）

```
视频 mp4
  │ [1] 抽帧 + 切镜        ← 复用 ffmpeg.py + pose.py._is_shot_cut
  ▼
帧序列 + 切镜标记
  │ [2] 骨架提取 + 主体锁定 ← 复用 pose.py.extract_pose + _pick_person
  ▼
33点 3D world (F,33,3)
  │ [3] 髋部 6DOF 特征      ← 【新增】scriptgen/hip6dof.py
  ▼
特征 (F, 6+n) + 节拍辅助
  │ [4] 脚本↔帧对齐        ← 【新增】scriptgen/align.py
  ▼
特征序列 + 6轴 ground truth
  │ [5] 1D 时序模型        ← scriptgen/seq_model.py（TCN/CNN+GRU）
  ▼
6轴连续曲线 (0~100)
  │ [6] 极值/安全后处理    ← scriptgen/postprocess.py（速率限幅/轴裁剪）
  ▼
稀疏 [at,pos] 动作
  │ [7] 导出 + 评测        ← 复用 funscript.py + scriptgen/evaluate.py
  ▼
6 个 .funscript + 误差报告
```

---

## 五、模块结构（新增 `dancecluster/scriptgen/`）

```
dancecluster/scriptgen/
  hip6dof.py      # [3] 髋位移 + 骨盆朝向 → 6 轴特征（核心，不碰光流）
  align.py        # [4] 脚本 at → 帧对齐，构建数据集
  seq_model.py    # [5] TCN / CNN+GRU + trajectory loss
  postprocess.py  # [6] find_peaks + 速率限幅 + 各轴裁剪
  evaluate.py     # [7] mae_ms / count_ratio / pos_mae
  train.py        # 训练入口（按视频 8:2 切分）
  infer.py        # 推理入口（规则兜底 + 模型）
```

---

## 六、关键设计决策

### 1. 特征 = 髋 6DOF（不是光流）

`hip6dof.py` 从 `pose.py` 的 `world` 坐标算：

```python
hip_c = (L_HIP + R_HIP) / 2          # 髋中心 3D
# L0=上下(Y) L1=左右(X) L2=前后(Z) ← hip_c 位移（去趋势 + 平滑）
# right/up/fwd 基（features.py.normalize 已算）→ 骨盆朝向
# R0=扭转 R1=俯仰 R2=侧倾 ← 基矩阵相对参考朝向的旋转
```

⚠️ 已知坑：MediaPipe 的 **Z（深度）噪声大**，L2（前后）可能最不可靠——可预测性分析要先验证。

### 2. 对齐

脚本 `at`(ms) → 帧索引，`np.interp` 把稀疏动作插值成连续曲线对齐到帧网格。

### 3. 模型

`SixAxisTCN`（1D 卷积 + 残差 + dilation），输入 `(F, T)`，输出 `(6, T)` 0~1。
`trajectory_loss = SmoothL1(pos) + 0.5·L1(velocity)`，防止曲线被压平。

### 4. 后处理（OSR6 舵机安全，必须保留）

- `find_peaks` 极值提取
- `min_gap_ms` 最小点位间隔（防高频微振）
- `max_pos_per_sec` 最大速率限幅（防打齿）
- 各轴 `pos_min/pos_max` 裁剪（辅助轴限幅）

### 5. 评测闭环

按**视频** 8:2 切分（不能按帧切，否则同视频泄漏）。每轴报 `mae_ms / count_ratio / pos_mae`。

### 6. kNN 迁移（R 轴兜底）

对回归不准的旋转轴，用 `features.py` 特征 + DTW 找最相似已知视频，**转移其脚本并时间对齐**。

---

## 七、构建阶段

| Phase | 做什么 | 产出 |
|---|---|---|
| **0 数据准备** | 150 对统一命名/目录 + 样本库标记 | 样本清单 |
| **1 特征+对齐** | hip6dof + align + 抽 20 对 | 可预测性报告（每轴相关系数）|
| **2 规则基线** | 髋6DOF 直接映射 + 标定 scale/offset | 能出 6 个 .funscript 的基线 |
| **3 训练** | TCN 训练 150 对 | osr6_6axis.pt |
| **4 后处理+评测** | 集成后处理 + 评测闭环 | 每轴误差表 |
| **5 kNN 迁移** | DTW 检索 + 脚本转移 | R 轴兜底 |
| **6 集成 webui** | 上传 → 生成 → 预览/下载 | 界面功能 |

---

## 八、当前进度

- ✅ **样本库**：`videos.is_sample` 列 + 菜单页 + 「全部/非样本/样本」筛选 + 加入/移除样本
- ✅ **动作分组菜单移除**：保留 pose/flow/features/dtw 及 `submit_dance_group` 后端
- ⏳ **下一步 = Phase 0 + 1**：`hip6dof.py` + `align.py` + 可预测性分析报告

---

## 九、下一步（Phase 1 详细）

1. 从样本库取 20 对样本
2. 写 `hip6dof.py`：从 pose world 坐标算髋 6DOF
3. 写 `align.py`：脚本 at → 帧对齐
4. 算每个轴的「特征 → 脚本」相关系数/误差，出报告
5. 据此决定：L0 用回归、R 轴用 kNN 迁移或规则兜底
