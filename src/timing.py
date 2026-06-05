"""
时机判断模块：计算"合适时机"，决定何时触发 YOLO-seg 推理。

核心思想：
- 每帧用轻量 CPU 算法计算"帧质量分"
- 只在质量分出现局部峰值时，才触发昂贵的 seg 推理
- 避免每帧都跑 YOLO，降低 M1 Pro 算力消耗
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
from collections import deque


@dataclass
class FrameScore:
    """单帧质量评分"""
    frame_idx: int
    timestamp_ms: float
    motion_area: float          # 运动区域面积（归一化 0-1）
    edge_sharpness: float       # 边缘清晰度（Laplacian 方差，归一化）
    color_richness: float       # 颜色丰富度（HSV 标准差）
    position_score: float       # 门缝中心位置分（越靠近中心越高）
    total_score: float          # 综合质量分
    is_peak: bool = False       # 是否为局部峰值


class TimingJudge:
    """
    关键帧时机判断器。

    逻辑：
    1. 维护一个滑动窗口（默认 15 帧 ≈ 600ms @ 25fps）
    2. 每帧计算轻量质量分（帧差 + 边缘 + 颜色 + 位置）
    3. 检测局部峰值：当前帧分数 > 前7帧 且 > 后7帧
    4. 峰值帧即为"合适时机"，触发 seg 推理
    """

    def __init__(
        self,
        roi: Tuple[int, int, int, int] = (0, 24, 1280, 672),  # 裁掉上下 24px 后的区域
        window_size: int = 15,
        motion_threshold: float = 0.01,
        score_threshold: float = 0.35,
        peak_margin: int = 7,
    ):
        """
        Args:
            roi: (x, y, w, h) 门缝检测区域。默认 (0, 24, 1280, 672) 对应 1280x720 裁上下 24px
            window_size: 滑动窗口大小（帧数）
            motion_threshold: 运动检测阈值（帧差面积占比）
            score_threshold: 触发 seg 的最低质量分
            peak_margin: 峰值检测的左右比较范围
        """
        self.roi = roi
        self.window_size = window_size
        self.motion_threshold = motion_threshold
        self.score_threshold = score_threshold
        self.peak_margin = peak_margin

        # 滑动窗口缓存
        self._score_buffer: deque = deque(maxlen=window_size)
        self._frame_buffer: deque = deque(maxlen=window_size)
        self._prev_gray: Optional[np.ndarray] = None
        self._frame_counter = 0

        # 门缝中心线（用于 position_score）
        self._center_x = roi[0] + roi[2] // 2
        self._center_y = roi[1] + roi[3] // 2

    def reset(self):
        """重置状态，用于新订单/新用户"""
        self._score_buffer.clear()
        self._frame_buffer.clear()
        self._prev_gray = None
        self._frame_counter = 0

    def feed(self, frame: np.ndarray, timestamp_ms: float = 0.0) -> Optional[FrameScore]:
        """
        输入一帧图像，返回是否为关键帧（峰值）。

        Args:
            frame: BGR 图像，原始分辨率（如 1280x720）
            timestamp_ms: 时间戳（毫秒）

        Returns:
            如果是峰值帧，返回 FrameScore（is_peak=True）
            否则返回 None（非峰值，不触发 seg）
        """
        self._frame_counter += 1
        h, w = frame.shape[:2]

        # 1. 裁剪 ROI（裁掉上下 24px，保留 1280x672）
        x, y, rw, rh = self.roi
        # 防止 ROI 越界
        x = max(0, x)
        y = max(0, y)
        rw = min(rw, w - x)
        rh = min(rh, h - y)
        roi_frame = frame[y:y+rh, x:x+rw]

        # 2. 转灰度用于帧差
        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)

        # 3. 计算运动面积（帧差法）
        motion_area = 0.0
        if self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)
            _, diff_thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            motion_area = np.count_nonzero(diff_thresh) / (rw * rh)
        self._prev_gray = gray.copy()

        # 4. 如果运动太小，直接跳过（节省算力）
        if motion_area < self.motion_threshold:
            self._score_buffer.append(None)  # 占位，保持窗口滑动
            self._frame_buffer.append(frame)
            return None

        # 5. 计算边缘清晰度（Laplacian 方差）
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        # 归一化：假设清晰图像 lap_var 在 100-2000 之间
        edge_sharpness = np.clip((lap_var - 50) / 500, 0.0, 1.0)

        # 6. 计算颜色丰富度（HSV 空间标准差）
        hsv = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2HSV)
        color_richness = float(np.mean(np.std(hsv.reshape(-1, 3), axis=0))) / 60.0
        color_richness = np.clip(color_richness, 0.0, 1.0)

        # 7. 计算位置分：检测运动区域的质心是否靠近门缝中心
        # 用帧差图计算运动质心
        if motion_area > 0:
            M = cv2.moments(diff_thresh)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                # 距离中心越近分越高
                dist = np.sqrt((cx - rw//2)**2 + (cy - rh//2)**2)
                max_dist = np.sqrt((rw//2)**2 + (rh//2)**2)
                position_score = 1.0 - np.clip(dist / max_dist, 0.0, 1.0)
            else:
                position_score = 0.5
        else:
            position_score = 0.0

        # 8. 综合质量分（可调权重）
        # 权重逻辑：
        # - 运动必须有（否则没商品）
        # - 边缘清晰（对焦好，mask 质量高）
        # - 颜色丰富（遮挡少，能看到包装）
        # - 位置居中（最佳视角，变形最小）
        total_score = (
            0.25 * motion_area * 10 +          # 运动幅度（放大10倍，因为归一化后通常很小）
            0.30 * edge_sharpness +
            0.25 * color_richness +
            0.20 * position_score
        )
        total_score = np.clip(total_score, 0.0, 1.0)

        score = FrameScore(
            frame_idx=self._frame_counter,
            timestamp_ms=timestamp_ms,
            motion_area=motion_area,
            edge_sharpness=edge_sharpness,
            color_richness=color_richness,
            position_score=position_score,
            total_score=total_score,
        )

        self._score_buffer.append(score)
        self._frame_buffer.append(frame)

        # 9. 峰值检测：当前帧是否为局部最大值
        # 需要窗口填满后才检测
        if len(self._score_buffer) < self.window_size:
            return None

        # 找到当前窗口中最新帧的索引
        latest_idx = len(self._score_buffer) - 1
        latest_score = self._score_buffer[latest_idx]

        if latest_score is None or latest_score.total_score < self.score_threshold:
            return None

        # 检查是否为局部峰值：比左右 peak_margin 帧都高
        is_peak = True
        for i in range(max(0, latest_idx - self.peak_margin), latest_idx):
            s = self._score_buffer[i]
            if s is not None and s.total_score >= latest_score.total_score:
                is_peak = False
                break

        if is_peak:
            latest_score.is_peak = True
            return latest_score

        return None

    def get_best_frame_in_window(self) -> Optional[Tuple[np.ndarray, FrameScore]]:
        """
        如果峰值检测漏了，可以从窗口中取出质量分最高的一帧作为保底。
        用于事件结束时（商品已离开门缝）的最后一次补救提取。
        """
        best_score = None
        best_frame = None
        for i, score in enumerate(self._score_buffer):
            if score is not None:
                if best_score is None or score.total_score > best_score.total_score:
                    best_score = score
                    # 从 frame_buffer 取对应帧
                    frame_idx = len(self._frame_buffer) - len(self._score_buffer) + i
                    if 0 <= frame_idx < len(self._frame_buffer):
                        best_frame = self._frame_buffer[frame_idx]
        if best_score is not None and best_frame is not None:
            return best_frame, best_score
        return None
