# Gemini 参考代码（非可运行）

> 这是让 Gemini 生成的「视频 → OSR6 六轴脚本」参考实现，**仅供 scriptgen 实现参考，不能直接运行**。
> 详见 [OSR6脚本生成方案.md](./OSR6脚本生成方案.md)。

采纳原则：结构/模型/后处理/评测采纳；特征层（光流+手动bbox）换成项目的 MediaPipe 3D 骨架 + 髋部 6DOF。

## 方案.txt（七阶段方案）

```text
下面结合 OSR6（6 轴多轴交互硬件） 与你手头 ~150 组“视频 + 正确 6 轴脚本” 的实际情况，重新梳理一套贴合真实工程处理的完整流程。
一、 实际工程完整流程（7 个阶段）
Plaintext
[1. 视频解码与镜头切分]
   │  统一时间网格（如 25/30 FPS 或 20~40ms 步长）+ 检测切镜边界
   ▼
[2. 目标人物 / 主体锁定]
   │  在关键帧或镜头内识别目标人物并维持 ID/轨迹，过滤无关背景与切镜跳变
   ▼
[3. 重点部位定位与追踪]
   │  定位关注部位/关节点局部区域（ROI），在镜头内持续追踪并剥离相机/整体漂移
   ▼
[4. 部位多维运动特征提取]
   │  计算相对位移、速度、进深变化、局部旋转/倾斜趋势、节奏能量与切镜标记
   ▼
[5. 动作状态与时序曲线预测]
   │  结合 150 样本训练的轻量 1D 时序模型（或动作状态/峰谷识别）预测 6 轴连续曲线
   ▼
[6. 极值提取与物理安全后处理]
   │  提取波峰/波谷关键点，施加各轴安全上下限、最小间隔与最大变化速率（防抖/防撞限）
   ▼
[7. 多轴脚本导出与基准校准]
      导出 6 个标准 .funscript 文件，并用正确脚本持续做误差评估与参数/模型迭代
二、 各阶段可选技术与最佳方案（面向 OSR6 + ~150 样本）
流程阶段	核心任务	可选技术路线	最佳方案推荐
1. 视频解码与镜头切分	建立统一时间轴，标出切镜与无效空镜，防止跨镜头错误连线	
• OpenCV VideoCapture / PyAV 抽帧


• 帧差 / 直方图突变切镜检测


• 轻量场景/镜头切分模型


• 可选低帧率 VLM 过滤无效片段

抽帧对齐时间戳 + 帧差/直方图切镜检测。简单快稳；切镜处打断时序滑动窗口，避免把画面跳变误判为剧烈动作。
2. 目标人物 / 主体锁定	画面多人或多目标时，锁定真正要跟的主角，避免跟错人	
• 人体/目标检测器（如 YOLO 系列检测框）


• 多目标追踪器（如 ByteTrack 维持轨迹 ID）


• 首帧/关键帧目标选择或 VLM 选主体

目标检测 + 轨迹跟踪。先锁定主体区域与 ID，切镜后重新定位，比整屏无差别追踪抗干扰强得多。
3. 重点部位定位与追踪	聚焦“某部位”并跟踪其局部运动，减少整体晃动与遮挡干扰	
• 人体姿态/关键点估计（Pose 关节点）


• 局部 ROI 框 + 追踪器（CSRT / KCF）


• 局部特征点/光流跟踪

姿态关键点（或目标框锚定）+ 局部相对跟踪。优先取局部相对位移与角度变化，而非绝对屏幕坐标；遮挡或低置信度时重置/归中。
4. 部位多维运动特征提取	把视觉定位结果转化为喂给模型/算法的高信噪比时序特征	
• 稠密光流（Farneback）或稀疏光流


• 关节点位移、速度、加速度与夹角变化


• 区域面积缩放率、局部旋度/倾斜估计


• 切镜标记、运动能量、音频节拍辅助

精简高信噪比特征向量（约 10~20 维/步）：相对 dx, dy, vx, vy、缩放/进深趋势、局部旋转/倾斜趋势、is_cut 标记。150 样本下特征宜精不宜杂。
5. 动作状态与时序曲线预测	识别动作节奏/状态并输出 6 轴连续位置曲线（或转折/峰谷信号）	
• 轻量 1D 时序网络（TCN、1D CNN + GRU/BiGRU）


• 1D ResNet / 轻量时序 Transformer


• 传统信号滤波 + find_peaks 规则映射

TCN 或 1D CNN + GRU（隐藏维 64~128）。在 ~150 样本上最稳，能学出 6 轴联动与节奏起伏；先跑通规则基线，再用配对脚本训练 1D 模型提上限。
6. 极值提取与物理安全后处理	将连续曲线转为稀疏 [at, pos] 点位，保证 OSR6 舵机顺滑与安全	
• 波峰/波谷极值检测（如 find_peaks）


• 最小点位间隔（min_gap_ms）过滤高频微振


• 最大变化速率限幅（max_pos_per_sec）


• 各轴独立幅值区间裁剪（如辅助轴限幅）

极值提取 + 速率限幅 + 各轴安全区间裁剪。模型输出必须经过硬件安全层，防止辅助轴姿态过大、打齿或高频抖动。
7. 多轴脚本导出与基准校准	输出标准 6 轴 .funscript，并用现有正确脚本衡量误差、持续优化	
• 按轴导出 .funscript 及 .sway / .surge / .twist / .pitch / .roll


• 卡点时间误差（MAE）、点位密度比、幅度对比


• 按视频切分训练/验证集 + 镜像/节奏增强

按视频严格划分训练/验证集 + 自动化误差评测闭环。每次改特征、模型或后处理都用正确脚本打分，避免局部有效、全局退化。
三、 落地时的关键取舍原则
先做“时间与切镜对齐”，再做“复杂模型”：特征时间戳没对齐、切镜没断开，模型再强也会学出错位节奏。
用 150 个样本做“特征 → 6 轴时序映射”，不从头训视觉大模型：冻结/复用现成检测、关键点或光流特征，把有限样本集中在 1D 时序模型 + 轴间联动 + 物理后处理 上，性价比最高。
规则与学习互补：神经网络负责捕捉多轴协同与节奏起伏，确定性后处理负责守住舵机速度、幅值与防抖底线。```

## 目录结构

```text
osr6_pipeline/
├── config.py                  # 6 轴配置、训练超参、安全上下限与速率限制
├── pipeline/
│   ├── scene_cutter.py        # [阶段1] 视频抽帧时间对齐与切镜检测
│   ├── part_tracker.py        # [阶段2-4] 目标/部位局部追踪与多维运动特征提取
│   └── post_processor.py      # [阶段6-7] 极值提取、速率/幅值限幅、6 轴 .funscript 导出
├── model/
│   ├── dataset.py             # 配对样本读取、连续曲线插值标签、滑动窗口与镜像增强
│   └── seq_model.py           # 轻量 1D 时序模型（TCN / 1D-CNN+GRU）与组合损失函数
├── eval/
│   └── evaluator.py           # 对比生成脚本与正确脚本的时间误差、点位比与幅度误差
├── train.py                   # 按视频切分数据集并训练 1D 时序模型
└── infer.py                   # 推理生成 6 轴 .funscript（支持 trained 模型或 fallback 规则）

三、 跑通建议
先用 infer.py（不传 ckpt_path）跑通规则基线，检查 6 个 .funscript 文件能否正常生成、载入播放器后各轴是否有明显乱飞。
用 train.py 在你的 ~150 个配对视频上训练 osr6_6axis.pt，重点观察 val_loss 是否稳定下降，并用 eval/evaluator.py 对比模型输出与正确脚本的 mae_ms、count_ratio 和 pos_mae。
根据实际体感微调 config.py 中的 pos_min / pos_max 与 max_pos_per_sec，把辅助轴动作收敛到最顺手、最安全的范围。```

## config.py（6轴配置/超参/安全上下限）

```python
from dataclasses import dataclass, field


@dataclass
class AxisConfig:
  name: str
  suffix: str
  pos_min: int = 0
  pos_max: int = 100
  neutral_pos: int = 50
  smooth_win: int = 5
  peak_distance: int = 3
  min_gap_ms: int = 80
  max_pos_per_sec: float = 450.0


@dataclass
class PipelineConfig:
  # 时间网格步长（毫秒），40ms 约等于 25Hz
  step_ms: int = 40
  scene_cut_threshold: float = 35.0
  # 特征维度: [dy, dx, vy, vx, scale_rate, curl_rate, is_cut]
  feature_dim: int = 7

  # 训练与滑动窗口配置（适用于 ~150 个配对视频样本）
  window_steps: int = 150  # 150 * 40ms = 6 秒窗口
  stride_steps: int = 50  # 2 秒步长滑动
  batch_size: int = 32
  epochs: int = 40
  lr: float = 1e-3
  weight_decay: float = 1e-2
  hidden_dim: int = 96
  model_type: str = "tcn"  # "tcn" 或 "cnn_gru"

  # 6 轴定义（按实际播放器轴命名后缀调整）
  axes: list[AxisConfig] = field(
      default_factory=lambda: [
          AxisConfig(
              "stroke", ".funscript", 0, 100, 50, 5, 3, 80, 550.0
          ),
          AxisConfig(
              "sway", ".sway.funscript", 20, 80, 50, 7, 4, 100, 350.0
          ),
          AxisConfig(
              "surge", ".surge.funscript", 20, 80, 50, 7, 4, 100, 350.0
          ),
          AxisConfig(
              "twist", ".twist.funscript", 25, 75, 50, 7, 4, 100, 320.0
          ),
          AxisConfig(
              "pitch", ".pitch.funscript", 30, 70, 50, 7, 4, 100, 300.0
          ),
          AxisConfig(
              "roll", ".roll.funscript", 30, 70, 50, 7, 4, 100, 300.0
          ),
      ]
  )```

## scene_cutter.py（切镜检测）

```python
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class Segment:
  start_ms: int
  end_ms: int


def detect_segments(
    video_path: str, cut_threshold: float = 35.0
) -> list[Segment]:
  cap = cv2.VideoCapture(video_path)
  fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
  duration_ms = int((total_frames / fps) * 1000) if total_frames > 0 else 0

  prev_gray = None
  cut_times = [0]
  frame_idx = 0

  while True:
    ret, frame = cap.read()
    if not ret:
      break
    if frame_idx % 3 == 0:
      small = cv2.resize(frame, (160, 90))
      gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
      if prev_gray is not None:
        diff = float(np.mean(np.abs(gray - prev_gray)))
        ts_ms = int((frame_idx / fps) * 1000)
        if diff > cut_threshold and (ts_ms - cut_times[-1]) > 300:
          cut_times.append(ts_ms)
      prev_gray = gray
    frame_idx += 1

  cap.release()
  end_ms = (
      duration_ms if duration_ms > 0 else int(((frame_idx - 1) / fps) * 1000)
  )
  if end_ms > cut_times[-1]:
    cut_times.append(end_ms)

  segs: list[Segment] = []
  for i in range(len(cut_times) - 1):
    if cut_times[i + 1] - cut_times[i] >= 120:
      segs.append(Segment(start_ms=cut_times[i], end_ms=cut_times[i + 1]))
  return segs```

## part_tracker.py（光流特征，❌将替换）

```python
import cv2
import numpy as np
from pipeline.scene_cutter import Segment


def _make_tracker():
  if hasattr(cv2, "TrackerCSRT_create"):
    return cv2.TrackerCSRT_create()
  if hasattr(cv2, "TrackerKCF_create"):
    return cv2.TrackerKCF_create()
  return None


def extract_video_features(
    video_path: str,
    init_bbox: tuple[int, int, int, int],
    segments: list[Segment],
    step_ms: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
  """
    按统一时间网格 step_ms 提取整段视频的局部部位运动特征。
    返回:
    - ts_ms: (T,)
    - feats: (T, 7) -> [dy, dx, vy, vx, scale_rate, curl_rate, is_cut]
    """
  cap = cv2.VideoCapture(video_path)
  fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
  duration_ms = (
      int((total_frames / fps) * 1000) if total_frames > 0 else 10_000
  )

  cut_set = {seg.start_ms for seg in segments[1:]}
  grid_times = list(range(0, max(step_ms, duration_ms), step_ms))

  tracker = _make_tracker()
  initialized = False
  prev_roi = None
  prev_area = None
  prev_dx, prev_dy = 0.0, 0.0
  curr_bbox = init_bbox

  ts_out = []
  feat_out = []

  for ts in grid_times:
    is_cut = 1.0 if any(abs(ts - c) <= step_ms for c in cut_set) else 0.0
    if is_cut > 0.5:
      # 切镜边界重置局部追踪状态，防止跨镜头跳变
      tracker = _make_tracker()
      initialized = False
      prev_roi = None
      prev_area = None
      prev_dx, prev_dy = 0.0, 0.0

    frame_idx = int((ts / 1000.0) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret:
      break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape

    if not initialized:
      x, y, w, h = init_bbox
      x = max(0, min(x, w_img - 2))
      y = max(0, min(y, h_img - 2))
      w = max(2, min(w, w_img - x))
      h = max(2, min(h, h_img - y))
      curr_bbox = (x, y, w, h)
      if tracker is not None:
        tracker.init(frame, curr_bbox)
      initialized = True
      prev_area = float(w * h)
      ts_out.append(ts)
      feat_out.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, is_cut])
      continue

    ok = False
    box = curr_bbox
    if tracker is not None:
      ok, b = tracker.update(frame)
      if ok:
        box = tuple(int(v) for v in b)
        curr_bbox = box

    x, y, w, h = box
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w_img, x + w), min(h_img, y + h)
    area = float(max(1, (x2 - x1) * (y2 - y1)))

    if ok and (x2 - x1) >= 8 and (y2 - y1) >= 8:
      roi = cv2.resize(gray[y1:y2, x1:x2], (128, 128))
      scale_rate = (
          ((area - prev_area) / max(prev_area, 1.0))
          if prev_area is not None
          else 0.0
      ) * 20.0
      if prev_roi is not None:
        flow = cv2.calcOpticalFlowFarneback(
            prev_roi, roi, None, 0.5, 3, 11, 3, 5, 1.1, 0
        )
        dx = float(np.median(flow[..., 0]))
        dy = float(np.median(flow[..., 1]))
        top_vx = float(np.median(flow[:64, :, 0]))
        bot_vx = float(np.median(flow[64:, :, 0]))
        left_vy = float(np.median(flow[:, :64, 1]))
        right_vy = float(np.median(flow[:, 64:, 1]))
        curl = (bot_vx - top_vx) - (right_vy - left_vy)
      else:
        dx, dy, curl = 0.0, 0.0, 0.0
      prev_roi = roi
    else:
      dx, dy, scale_rate, curl = 0.0, 0.0, 0.0, 0.0
      prev_roi = None

    dt_sec = max(step_ms / 1000.0, 1e-3)
    vx = (dx - prev_dx) / dt_sec
    vy = (dy - prev_dy) / dt_sec
    prev_dx, prev_dy = dx, dy
    prev_area = area

    ts_out.append(ts)
    feat_out.append([dy, dx, vy, vx, scale_rate, curl, is_cut])

  cap.release()
  return np.array(ts_out, dtype=np.int64), np.array(
      feat_out, dtype=np.float32
  )```

## post_processor.py（极值/速率/裁剪）

```python
import json
import numpy as np
from scipy.signal import find_peaks
from config import AxisConfig


def curve_to_actions(
    ts_ms: np.ndarray,
    curve_0_100: np.ndarray,
    spec: AxisConfig,
) -> list[dict]:
  """
    将连续预测曲线 (0~100) 转为稀疏极值点位，并施加安全上下限、最小间隔与速率限幅。
    """
  if len(ts_ms) == 0 or len(curve_0_100) == 0:
    return []

  win = max(1, spec.smooth_win)
  kernel = np.ones(win, dtype=np.float32) / win
  smooth = np.convolve(curve_0_100.astype(np.float32), kernel, mode="same")

  peaks, _ = find_peaks(smooth, distance=max(1, spec.peak_distance))
  valleys, _ = find_peaks(-smooth, distance=max(1, spec.peak_distance))
  idx = np.sort(np.unique(np.concatenate([peaks, valleys])))

  if len(idx) == 0:
    idx = np.array([0, len(smooth) - 1], dtype=int)

  actions: list[dict] = []
  prev_at: int | None = None
  prev_pos: float = float(spec.neutral_pos)

  for i in idx:
    at = int(ts_ms[i])
    target_pos = float(np.clip(smooth[i], spec.pos_min, spec.pos_max))

    if prev_at is not None:
      dt_ms = at - prev_at
      if dt_ms < spec.min_gap_ms:
        continue
      max_step = (dt_ms / 1000.0) * spec.max_pos_per_sec
      delta = np.clip(target_pos - prev_pos, -max_step, max_step)
      curr_pos = float(np.clip(prev_pos + delta, spec.pos_min, spec.pos_max))
    else:
      curr_pos = target_pos

    actions.append({"at": at, "pos": int(round(curr_pos))})
    prev_at = at
    prev_pos = curr_pos

  return actions


def save_funscript(actions: list[dict], out_path: str) -> None:
  with open(out_path, "w", encoding="utf-8") as f:
    json.dump(
        {
            "version": "1.0",
            "inverted": False,
            "range": 100,
            "actions": actions,
        },
        f,
        ensure_ascii=False,
        indent=2,
    )```

## dataset.py（脚本对齐+窗口+镜像）

```python
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def load_funscript_curve(
    path: Path, grid_ts_ms: np.ndarray, default_pos: float = 50.0
) -> np.ndarray:
  """
    将稀疏 .funscript 插值为与 grid_ts_ms 对齐的连续曲线 (归一化到 0~1)。
    """
  if not path.exists():
    return np.full(len(grid_ts_ms), default_pos / 100.0, dtype=np.float32)

  with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)
  actions = sorted(data.get("actions", []), key=lambda a: int(a["at"]))
  if not actions:
    return np.full(len(grid_ts_ms), default_pos / 100.0, dtype=np.float32)

  a_ts = np.array([int(a["at"]) for a in actions], dtype=np.float64)
  a_pos = np.array(
      [np.clip(float(a["pos"]), 0.0, 100.0) / 100.0 for a in actions],
      dtype=np.float64,
  )
  interp = np.interp(grid_ts_ms.astype(np.float64), a_ts, a_pos)
  return interp.astype(np.float32)


class SixAxisWindowDataset(Dataset):

  def __init__(
      self,
      samples: list[dict],
      axis_suffixes: list[str],
      window_steps: int = 150,
      stride_steps: int = 50,
      augment_flip: bool = False,
  ):
    """
        samples: 每项包含 {"stem": str, "ts_ms": np.ndarray, "feats": np.ndarray, "gt_dir": Path}
        """
    self.windows: list[tuple[np.ndarray, np.ndarray]] = []
    self.augment_flip = augment_flip

    for s in samples:
      ts = s["ts_ms"]
      feats = s["feats"]  # (T, F)
      T = len(ts)
      if T < 8:
        continue

      targets = []
      for suf in axis_suffixes:
        gt_path = s["gt_dir"] / f"{s['stem']}{suf}"
        targets.append(load_funscript_curve(gt_path, ts))
      y_full = np.stack(targets, axis=-1)  # (T, 6)

      if T <= window_steps:
        pad = window_steps - T
        x_w = np.pad(feats, ((0, pad), (0, 0)), mode="edge")
        y_w = np.pad(y_full, ((0, pad), (0, 0)), mode="edge")
        self.windows.append((x_w, y_w))
      else:
        for start in range(0, T - window_steps + 1, stride_steps):
          end = start + window_steps
          self.windows.append((feats[start:end], y_full[start:end]))

  def __len__(self) -> int:
    return len(self.windows)

  def __getitem__(self, idx: int):
    x, y = self.windows[idx]
    x = x.copy()
    y = y.copy()

    # 水平镜像增强：dx(1)、vx(3)、curl(5) 取反；sway(1) 与 roll(5) 围绕 0.5 对称翻转
    if self.augment_flip and torch.rand(1).item() < 0.5:
      x[:, 1] = -x[:, 1]
      x[:, 3] = -x[:, 3]
      x[:, 5] = -x[:, 5]
      y[:, 1] = 1.0 - y[:, 1]
      y[:, 5] = 1.0 - y[:, 5]

    # 输出 shape: x -> (F, T), y -> (6, T) 方便 1D 卷积处理
    return torch.from_numpy(x.T).float(), torch.from_numpy(y.T).float()```

## seq_model.py（TCN/CNN+GRU+loss）

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class TCNBlock(nn.Module):

  def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1):
    super().__init__()
    padding = ((kernel_size - 1) * dilation) // 2
    self.conv1 = nn.Conv1d(
        channels, channels, kernel_size, padding=padding, dilation=dilation
    )
    self.norm1 = nn.BatchNorm1d(channels)
    self.conv2 = nn.Conv1d(
        channels, channels, kernel_size, padding=padding, dilation=dilation
    )
    self.norm2 = nn.BatchNorm1d(channels)
    self.drop = nn.Dropout(0.25)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = self.drop(F.gelu(self.norm1(self.conv1(x))))
    h = self.drop(F.gelu(self.norm2(self.conv2(h))))
    return x + h


class SixAxisTCN(nn.Module):

  def __init__(
      self, in_channels: int = 7, hidden_dim: int = 96, num_axes: int = 6
  ):
    super().__init__()
    self.in_proj = nn.Sequential(
        nn.Conv1d(in_channels, hidden_dim, kernel_size=3, padding=1),
        nn.GELU(),
    )
    self.blocks = nn.Sequential(
        TCNBlock(hidden_dim, kernel_size=5, dilation=1),
        TCNBlock(hidden_dim, kernel_size=5, dilation=2),
        TCNBlock(hidden_dim, kernel_size=5, dilation=4),
    )
    self.head = nn.Conv1d(hidden_dim, num_axes, kernel_size=1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x: (B, F, T) -> out: (B, 6, T) in [0, 1]
    h = self.in_proj(x)
    h = self.blocks(h)
    return torch.sigmoid(self.head(h))


class SixAxisCNNGRU(nn.Module):

  def __init__(
      self, in_channels: int = 7, hidden_dim: int = 96, num_axes: int = 6
  ):
    super().__init__()
    self.conv = nn.Sequential(
        nn.Conv1d(in_channels, hidden_dim, kernel_size=5, padding=2),
        nn.BatchNorm1d(hidden_dim),
        nn.GELU(),
        nn.Dropout(0.25),
    )
    self.gru = nn.GRU(
        input_size=hidden_dim,
        hidden_size=hidden_dim // 2,
        num_layers=2,
        batch_first=True,
        bidirectional=True,
        dropout=0.2,
    )
    self.head = nn.Linear(hidden_dim, num_axes)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x: (B, F, T)
    h = self.conv(x).transpose(1, 2)  # (B, T, H)
    out, _ = self.gru(h)
    pred = torch.sigmoid(self.head(out))  # (B, T, 6)
    return pred.transpose(1, 2)


def build_model(
    model_type: str, in_channels: int, hidden_dim: int, num_axes: int = 6
) -> nn.Module:
  if model_type == "cnn_gru":
    return SixAxisCNNGRU(in_channels, hidden_dim, num_axes)
  return SixAxisTCN(in_channels, hidden_dim, num_axes)


def trajectory_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  """
    组合损失：位置 Smooth L1 + 一阶速度/节奏误差，缓解曲线被压平。
    pred, target: (B, 6, T)
    """
  pos_loss = F.smooth_l1_loss(pred, target, beta=0.05)
  pred_vel = pred[:, :, 1:] - pred[:, :, :-1]
  tgt_vel = target[:, :, 1:] - target[:, :, :-1]
  vel_loss = F.l1_loss(pred_vel, tgt_vel)
  return pos_loss + 0.5 * vel_loss```

## evaluator.py（评测）

```python
import json
import numpy as np


def evaluate_script_pair(pred_path: str, gt_path: str) -> dict:
  with open(pred_path, "r", encoding="utf-8") as f:
    pred_actions = json.load(f).get("actions", [])
  with open(gt_path, "r", encoding="utf-8") as f:
    gt_actions = json.load(f).get("actions", [])

  if not pred_actions or not gt_actions:
    return {"mae_ms": 9999.0, "count_ratio": 0.0, "pos_mae": 100.0}

  pred_t = np.array([float(a["at"]) for a in pred_actions])
  gt_t = np.array([float(a["at"]) for a in gt_actions])
  pred_p = np.array([float(a["pos"]) for a in pred_actions])
  gt_p = np.array([float(a["pos"]) for a in gt_actions])

  time_dists = np.min(np.abs(pred_t[:, None] - gt_t[None, :]), axis=1)
  gt_interp_p = np.interp(pred_t, gt_t, gt_p)

  return {
      "mae_ms": float(np.mean(time_dists)),
      "count_ratio": float(len(pred_actions) / max(len(gt_actions), 1)),
      "pos_mae": float(np.mean(np.abs(pred_p - gt_interp_p))),
  }```

## train.py（8:2切分训练）

```python
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from config import PipelineConfig
from model.dataset import SixAxisWindowDataset
from model.seq_model import build_model, trajectory_loss
from pipeline.part_tracker import extract_video_features
from pipeline.scene_cutter import detect_segments


def train_model(
    video_bbox_list: list[tuple[str, tuple[int, int, int, int]]],
    gt_dir: str,
    save_ckpt: str = "checkpoints/osr6_6axis.pt",
    cfg: PipelineConfig = PipelineConfig(),
):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  gt_path = Path(gt_dir)

  all_samples = []
  for vid_path, bbox in video_bbox_list:
    segs = detect_segments(vid_path, cfg.scene_cut_threshold)
    ts_ms, feats = extract_video_features(vid_path, bbox, segs, cfg.step_ms)
    if len(ts_ms) >= 8:
      all_samples.append({
          "stem": Path(vid_path).stem,
          "ts_ms": ts_ms,
          "feats": feats,
          "gt_dir": gt_path,
      })

  # 严格按视频划分训练 / 验证集（8:2）
  random.seed(42)
  random.shuffle(all_samples)
  split_idx = max(1, int(len(all_samples) * 0.8))
  train_samples = all_samples[:split_idx]
  val_samples = all_samples[split_idx:] if split_idx < len(all_samples) else []

  suffixes = [ax.suffix for ax in cfg.axes]
  train_ds = SixAxisWindowDataset(
      train_samples, suffixes, cfg.window_steps, cfg.stride_steps, True
  )
  train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)

  val_loader = None
  if val_samples:
    val_ds = SixAxisWindowDataset(
        val_samples, suffixes, cfg.window_steps, cfg.stride_steps, False
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

  model = build_model(
      cfg.model_type, cfg.feature_dim, cfg.hidden_dim, len(cfg.axes)
  ).to(device)
  optimizer = torch.optim.AdamW(
      model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
  )

  best_val_loss = float("inf")
  Path(save_ckpt).parent.mkdir(parents=True, exist_ok=True)

  for epoch in range(1, cfg.epochs + 1):
    model.train()
    tr_loss = 0.0
    for x, y in train_loader:
      x, y = x.to(device), y.to(device)
      optimizer.zero_grad()
      pred = model(x)
      loss = trajectory_loss(pred, y)
      loss.backward()
      optimizer.step()
      tr_loss += loss.item() * x.size(0)
    tr_loss /= max(len(train_ds), 1)

    if val_loader is not None:
      model.eval()
      va_loss = 0.0
      with torch.no_grad():
        for x, y in val_loader:
          x, y = x.to(device), y.to(device)
          va_loss += trajectory_loss(model(x), y).item() * x.size(0)
      va_loss /= max(len(val_ds), 1)
      print(
          f"Epoch {epoch:02d}/{cfg.epochs} | train_loss={tr_loss:.4f} |"
          f" val_loss={va_loss:.4f}"
      )
      if va_loss < best_val_loss:
        best_val_loss = va_loss
        torch.save(model.state_dict(), save_ckpt)
    else:
      print(f"Epoch {epoch:02d}/{cfg.epochs} | train_loss={tr_loss:.4f}")
      torch.save(model.state_dict(), save_ckpt)


if __name__ == "__main__":
  # 示例：替换为你的 ~150 个视频路径、目标部位初始框与正确脚本目录
  demo_list = [
      ("data/videos/v1.mp4", (200, 100, 180, 180)),
  ]
  train_model(demo_list, gt_dir="data/gt_scripts")```

## infer.py（推理+规则兜底）

```python
from pathlib import Path
import numpy as np
import torch
from config import PipelineConfig
from model.seq_model import build_model
from pipeline.part_tracker import extract_video_features
from pipeline.post_processor import curve_to_actions, save_funscript
from pipeline.scene_cutter import detect_segments


def _rule_fallback_curves(feats: np.ndarray) -> np.ndarray:
  """
    无权重时的兜底曲线生成 (T, 6)，输出 0~100。
    feats 列顺序: [dy, dx, vy, vx, scale_rate, curl_rate, is_cut]
    """
  dy, dx, vy, vx, scale_r, curl_r, is_cut = [feats[:, i] for i in range(7)]
  raw_axes = np.stack(
      [
          np.cumsum(dy + 0.2 * vy),
          np.cumsum(dx + 0.2 * vx),
          np.cumsum(scale_r),
          np.cumsum(curl_r),
          np.cumsum(dy * 0.6 + scale_r * 0.4),
          np.cumsum(dx * 0.6 + curl_r * 0.4),
      ],
      axis=-1,
  )  # (T, 6)

  out = np.full_like(raw_axes, 50.0, dtype=np.float32)
  for k in range(6):
    c = raw_axes[:, k]
    c[is_cut > 0.5] = 0.0
    mn, mx = float(np.min(c)), float(np.max(c))
    if mx - mn > 1e-6:
      out[:, k] = ((c - mn) / (mx - mn)) * 100.0
  return out


def predict_video_6axis(
    video_path: str,
    init_bbox: tuple[int, int, int, int],
    output_dir: str,
    ckpt_path: str | None = None,
    cfg: PipelineConfig = PipelineConfig(),
):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  segs = detect_segments(video_path, cfg.scene_cut_threshold)
  ts_ms, feats = extract_video_features(video_path, init_bbox, segs, cfg.step_ms)
  if len(ts_ms) == 0:
    raise RuntimeError("未能提取有效视频帧")

  if ckpt_path and Path(ckpt_path).exists():
    model = build_model(
        cfg.model_type, cfg.feature_dim, cfg.hidden_dim, len(cfg.axes)
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    T = len(feats)
    win = cfg.window_steps
    stride = cfg.stride_steps
    pred_sum = np.zeros((T, len(cfg.axes)), dtype=np.float32)
    pred_cnt = np.zeros((T, 1), dtype=np.float32)

    with torch.no_grad():
      for start in range(0, max(1, T - win + 1), stride):
        end = min(T, start + win)
        chunk = feats[start:end]
        if len(chunk) < win:
          chunk = np.pad(chunk, ((0, win - len(chunk)), (0, 0)), mode="edge")
        x = torch.from_numpy(chunk.T).unsqueeze(0).to(device)  # (1, F, win)
        y_hat = model(x).squeeze(0).cpu().numpy().T  # (win, 6)
        valid_len = end - start
        pred_sum[start:end] += y_hat[:valid_len] * 100.0
        pred_cnt[start:end] += 1.0

    curves_0_100 = pred_sum / np.maximum(pred_cnt, 1.0)
  else:
    curves_0_100 = _rule_fallback_curves(feats)

  out_dir = Path(output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  stem = Path(video_path).stem

  for idx, ax in enumerate(cfg.axes):
    actions = curve_to_actions(ts_ms, curves_0_100[:, idx], ax)
    save_funscript(actions, str(out_dir / f"{stem}{ax.suffix}"))


if __name__ == "__main__":
  predict_video_6axis(
      video_path="data/videos/test1.mp4",
      init_bbox=(200, 100, 180, 180),
      output_dir="output_scripts",
      ckpt_path="checkpoints/osr6_6axis.pt",
  )```

