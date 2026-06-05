"""
Mask 处理模块：从 YOLO-seg 输出的 mask 中提取"有效碎片区域"，
用于后续特征编码和索引匹配。

核心逻辑：
- 去掉被手遮挡的部分（利用肤色/衣服色检测）
- 提取 mask 内的商品有效像素
- 将碎片归一化到固定尺寸
- 计算碎片的几何/颜色描述子（辅助匹配）
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class Fragment:
    """一个商品碎片"""
    fragment_id: int
    track_id: int
    bbox: Tuple[int, int, int, int]       # 在原始帧中的 bbox
    image: np.ndarray                     # 裁剪后的商品图像（BGR，已去背景）
    mask: np.ndarray                      # 对应的二值 mask
    visible_ratio: float                  # 可见比例（mask面积 / 期望完整面积）
    dominant_colors: List[Tuple[int, int, int]]  # 主色调（Top-3 BGR）
    texture_descriptor: np.ndarray        # LBP 或 HOG 轻量纹理描述子
    center: Tuple[int, int]               # mask 质心（原始帧坐标）
    area: int                             # mask 像素数


class MaskProcessor:
    """
    Mask 处理器：将 SegmentedObject 转换为可用于匹配的 Fragment。
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        hand_hsv_range: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        min_visible_ratio: float = 0.05,
    ):
        """
        Args:
            target_size: 输出碎片图像尺寸（用于特征编码）
            hand_hsv_range: 手部的 HSV 颜色范围，用于剔除被手遮挡区域。
                           默认覆盖常见肤色范围。
            min_visible_ratio: 最小可见比例，低于此值认为碎片无效
        """
        self.target_size = target_size
        self.min_visible_ratio = min_visible_ratio

        # 默认肤色范围（HSV）
        if hand_hsv_range is None:
            # 亚洲肤色大致范围，可根据实际场景调
            lower = np.array([0, 20, 70], dtype=np.uint8)
            upper = np.array([30, 170, 255], dtype=np.uint8)
            self.hand_hsv_range = (lower, upper)
        else:
            self.hand_hsv_range = hand_hsv_range

    def process(
        self,
        frame: np.ndarray,
        seg_obj,
        track_id: int = -1,
    ) -> Optional[Fragment]:
        """
        将单个 SegmentedObject 处理为 Fragment。

        Args:
            frame: 原始 BGR 帧
            seg_obj: Segmentor 输出的 SegmentedObject
            track_id: 跟踪 ID

        Returns:
            Fragment 或 None（如果碎片无效）
        """
        x1, y1, x2, y2 = seg_obj.bbox
        h, w = frame.shape[:2]

        # 安全裁剪
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None

        # 1. 提取 ROI 的 frame 和 mask
        roi_frame = frame[y1:y2, x1:x2]
        roi_mask = seg_obj.mask[y1:y2, x1:x2]

        if roi_mask is None or np.count_nonzero(roi_mask) == 0:
            return None

        # 2. 检测手部区域（在 ROI 内）
        roi_hsv = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2HSV)
        lower, upper = self.hand_hsv_range
        hand_mask = cv2.inRange(roi_hsv, lower, upper)

        # 形态学操作，让手部 mask 更完整
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        hand_mask = cv2.morphologyEx(hand_mask, cv2.MORPH_CLOSE, kernel)
        hand_mask = cv2.morphologyEx(hand_mask, cv2.MORPH_OPEN, kernel)

        # 3. 从商品 mask 中剔除手部区域
        # 注意：hand_mask 可能误伤商品上的肤色图案，但门缝场景下
        # "宁可多剔不可少剔"，因为手遮挡是主要噪声源
        clean_mask = cv2.bitwise_and(roi_mask, cv2.bitwise_not(hand_mask))

        # 如果剔除后 mask 太小，回退到原始 mask（可能是误伤）
        original_area = np.count_nonzero(roi_mask)
        clean_area = np.count_nonzero(clean_mask)
        if clean_area < original_area * 0.3:
            clean_mask = roi_mask  # 回退
            clean_area = original_area

        # 4. 计算可见比例
        # 用 bbox 面积作为"期望完整面积"的近似
        bbox_area = (x2 - x1) * (y2 - y1)
        visible_ratio = clean_area / max(1, bbox_area)
        if visible_ratio < self.min_visible_ratio:
            return None

        # 5. 提取有效像素图像（背景置黑）
        fragment_image = np.zeros_like(roi_frame)
        fragment_image[clean_mask > 0] = roi_frame[clean_mask > 0]

        # 6. 归一化到 target_size（保持长宽比，黑边填充）
        fragment_image = self._letterbox(fragment_image, self.target_size)
        clean_mask_resized = cv2.resize(
            (clean_mask > 0).astype(np.uint8),
            self.target_size,
            interpolation=cv2.INTER_NEAREST,
        ) * 255

        # 7. 提取主色调（K-Means 聚类，取 Top-3）
        pixels = roi_frame[clean_mask > 0]
        if len(pixels) > 10:
            pixels = np.float32(pixels)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
            K = min(3, len(pixels))
            _, labels, centers = cv2.kmeans(pixels, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            # 按簇大小排序
            counts = np.bincount(labels.flatten())
            sorted_idx = np.argsort(-counts)
            dominant_colors = [tuple(map(int, centers[i])) for i in sorted_idx[:3]]
        else:
            dominant_colors = [(0, 0, 0)]

        # 8. 轻量纹理描述子（LBP 直方图）
        gray = cv2.cvtColor(fragment_image, cv2.COLOR_BGR2GRAY)
        lbp = self._lbp(gray)
        texture_descriptor = cv2.calcHist([lbp], [0], clean_mask_resized, [16], [0, 16]).flatten()
        texture_descriptor = texture_descriptor / (np.sum(texture_descriptor) + 1e-8)

        # 9. 计算质心
        M = cv2.moments(clean_mask)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"]) + x1
            cy = int(M["m01"] / M["m00"]) + y1
        else:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        return Fragment(
            fragment_id=0,  # 由外部赋值
            track_id=track_id,
            bbox=(x1, y1, x2, y2),
            image=fragment_image,
            mask=clean_mask_resized,
            visible_ratio=visible_ratio,
            dominant_colors=dominant_colors,
            texture_descriptor=texture_descriptor,
            center=(cx, cy),
            area=clean_area,
        )

    def _letterbox(self, img: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """保持长宽比 resize，黑边填充"""
        th, tw = target_size
        h, w = img.shape[:2]
        scale = min(tw / w, th / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 黑边填充
        result = np.zeros((th, tw, 3), dtype=np.uint8)
        y_offset = (th - new_h) // 2
        x_offset = (tw - new_w) // 2
        result[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        return result

    def _lbp(self, gray: np.ndarray) -> np.ndarray:
        """简化版 LBP（3x3 邻域）"""
        h, w = gray.shape
        lbp = np.zeros((h, w), dtype=np.uint8)
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dy == 0 and dx == 0:
                    continue
                shifted = np.roll(np.roll(gray, dy, axis=0), dx, axis=1)
                lbp += (shifted >= gray).astype(np.uint8) << (dy * 3 + dx + 4)
        return lbp

    def split_by_hand(
        self,
        frame: np.ndarray,
        seg_obj,
        track_id: int = -1,
    ) -> List[Fragment]:
        """
        当 mask 被手明显分割为两段时，尝试拆分为两个碎片。
        用于解决"单手抓一件被手分成两段" vs "两件被手隔开"的歧义。

        策略：
        - 如果手部 mask 将商品 mask 分割为 2 个连通域
        - 且两个连通域的面积都 > 最小阈值
        - 则生成两个 Fragment，由上层时序逻辑判断是否合并
        """
        x1, y1, x2, y2 = seg_obj.bbox
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        roi_frame = frame[y1:y2, x1:x2]
        roi_mask = seg_obj.mask[y1:y2, x1:x2]

        # 检测手部
        roi_hsv = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2HSV)
        lower, upper = self.hand_hsv_range
        hand_mask = cv2.inRange(roi_hsv, lower, upper)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        hand_mask = cv2.morphologyEx(hand_mask, cv2.MORPH_CLOSE, kernel)

        # 手部将商品 mask 分割后的连通域
        blocked = cv2.bitwise_and(roi_mask, cv2.bitwise_not(hand_mask))
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            (blocked > 0).astype(np.uint8), connectivity=8
        )

        fragments = []
        for i in range(1, num_labels):  # 0 是背景
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 100:  # 噪声
                continue

            # 为每个连通域创建子 mask
            sub_mask = np.zeros_like(roi_mask)
            sub_mask[labels == i] = 255

            # 构造临时 SegmentedObject
            @dataclass
            class _TempObj:
                bbox: Tuple[int, int, int, int]
                mask: np.ndarray

            temp_obj = _TempObj(bbox=(x1, y1, x2, y2), mask=seg_obj.mask.copy())
            # 替换 mask 为子 mask（在原始帧坐标系）
            temp_obj.mask[y1:y2, x1:x2] = sub_mask

            frag = self.process(frame, temp_obj, track_id)
            if frag is not None:
                fragments.append(frag)

        # 如果拆分失败（只有一个连通域），回退到整体处理
        if len(fragments) == 0:
            frag = self.process(frame, seg_obj, track_id)
            if frag is not None:
                fragments.append(frag)

        return fragments
