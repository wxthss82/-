"""
分割推理模块：YOLO11s-seg 在 M1 Pro 上的推理封装。

支持：
- MPS 加速（Apple Silicon）
- CPU fallback
- 只保留 ROI 区域推理（裁掉上下 24px）
- 输出 mask + 边界框 + 置信度

2026-06-05 更新：兼容 MultiModelSegmentor，支持 Ensemble 推理。
"""

import torch
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class SegmentedObject:
    """单个分割对象的结果"""
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2（在原始帧坐标系）
    mask: np.ndarray                 # 二值 mask（在原始帧坐标系），uint8
    mask_iou: float                  # mask 与 bbox 的面积比（用于判断 mask 质量）
    model_source: str = ""           # 来自哪个模型（ensemble 用）


class Segmentor:
    """
    YOLO11s-seg 推理器。

    使用 ultralytics 库，自动适配 M1 Pro 的 MPS 后端。
    """

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        roi: Tuple[int, int, int, int] = (0, 24, 1280, 672),
        classes_of_interest: Optional[List[int]] = None,
    ):
        """
        Args:
            model_path: YOLO11s-seg 模型路径（.pt 或 .mlpackage）
            device: 'mps', 'cpu', 或 None（自动选择）
            conf_threshold: 检测置信度阈值
            iou_threshold: NMS IoU 阈值
            roi: (x, y, w, h) 只在该区域内做推理，减少输入尺寸
            classes_of_interest: 只保留指定类别（如 [0,1,2]），None 保留全部
        """
        from ultralytics import YOLO

        self.roi = roi
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.classes_of_interest = classes_of_interest

        # 自动选择设备
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
                print("[Segmentor] Using MPS (Apple Silicon)")
            else:
                device = "cpu"
                print("[Segmentor] Using CPU")
        self.device = device

        # 加载模型
        self.model = YOLO(model_path)
        # 预热
        dummy = torch.zeros(1, 3, 640, 640).to(device)
        if device == "mps":
            # MPS 预热需要一次前向
            try:
                self.model.predict(dummy, verbose=False, device=device)
            except Exception as e:
                print(f"[Segmentor] MPS warmup failed: {e}, fallback to CPU")
                self.device = "cpu"
                self.model = YOLO(model_path)

        print(f"[Segmentor] Model loaded: {model_path}")
        print(f"[Segmentor] Device: {self.device}")

    def infer(self, frame: np.ndarray) -> List[SegmentedObject]:
        """
        对单帧进行分割推理。

        Args:
            frame: BGR 图像，原始分辨率（如 1280x720）

        Returns:
            List[SegmentedObject]，按置信度降序排列
        """
        h, w = frame.shape[:2]
        x, y, rw, rh = self.roi

        # 安全裁剪
        x = max(0, x)
        y = max(0, y)
        rw = min(rw, w - x)
        rh = min(rh, h - y)
        roi_frame = frame[y:y+rh, x:x+rw]

        # ultralytics 推理
        results = self.model.predict(
            roi_frame,
            verbose=False,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            retina_masks=True,  # 高质量 mask
        )

        if len(results) == 0:
            return []

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        seg_objects = []
        boxes = result.boxes
        masks = result.masks

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())

            # 类别过滤
            if self.classes_of_interest is not None and cls_id not in self.classes_of_interest:
                continue

            # bbox（在 roi_frame 坐标系）
            x1_roi, y1_roi, x2_roi, y2_roi = boxes.xyxy[i].cpu().numpy().astype(int)

            # 转回原始帧坐标系
            x1 = x1_roi + x
            y1 = y1_roi + y
            x2 = x2_roi + x
            y2 = y2_roi + y

            # mask
            if masks is not None and i < len(masks):
                mask_roi = masks.data[i].cpu().numpy()  # (H, W) float32 0-1
                mask_roi = (mask_roi > 0.5).astype(np.uint8) * 255

                # 将 roi mask 嵌入到原始帧大小的 mask 中
                mask_full = np.zeros((h, w), dtype=np.uint8)
                mask_full[y:y+rh, x:x+rw] = mask_roi[:rh, :rw]

                # 计算 mask 质量：mask 面积 / bbox 面积
                mask_area = np.count_nonzero(mask_full)
                bbox_area = max(1, (x2 - x1) * (y2 - y1))
                mask_iou = mask_area / bbox_area
            else:
                mask_full = np.zeros((h, w), dtype=np.uint8)
                mask_iou = 0.0

            # 类别名称
            class_name = result.names.get(cls_id, f"class_{cls_id}")

            obj = SegmentedObject(
                track_id=-1,  # 由外部跟踪器赋值
                class_id=cls_id,
                class_name=class_name,
                confidence=conf,
                bbox=(x1, y1, x2, y2),
                mask=mask_full,
                mask_iou=mask_iou,
            )
            seg_objects.append(obj)

        # 按置信度降序
        seg_objects.sort(key=lambda o: o.confidence, reverse=True)
        return seg_objects

    def visualize(self, frame: np.ndarray, objects: List[SegmentedObject]) -> np.ndarray:
        """可视化分割结果（调试用）"""
        vis = frame.copy()
        for obj in objects:
            x1, y1, x2, y2 = obj.bbox
            # 画 bbox
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{obj.class_name} {obj.confidence:.2f} mask_iou:{obj.mask_iou:.2f}"
            cv2.putText(vis, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # 画 mask 轮廓
            if obj.mask is not None and np.count_nonzero(obj.mask) > 0:
                contours, _ = cv2.findContours(obj.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, contours, -1, (0, 0, 255), 2)
        return vis


# ------------------------------------------------------------------------------
# 兼容层：从 model_manager 导入多模型能力，保持旧 import 不变
# ------------------------------------------------------------------------------
try:
    from .model_manager import MultiModelSegmentor, ModelRegistry
except ImportError:
    try:
        from model_manager import MultiModelSegmentor, ModelRegistry
    except ImportError:
        MultiModelSegmentor = None  # type: ignore
        ModelRegistry = None  # type: ignore
