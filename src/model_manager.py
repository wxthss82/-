"""
多模型管理器：统一管理 det_again/ 下的多个检测/分割模型。

支持：
- 单模型推理（按名称切换）
- Ensemble 推理（多模型 NMS 融合，提升召回与精度）
- 自动选型（根据输入分辨率、速度需求自动选模型）
- Benchmark（测速、测显存）

用法示例：
    from model_manager import MultiModelSegmentor, ModelRegistry

    # 1. 加载全部模型
    seg = MultiModelSegmentor(device="mps")
    seg.load_all()

    # 2. 单模型推理
    objs = seg.infer(frame, model="modelA")

    # 3. Ensemble 推理（推荐：modelA + modelB + modelCC）
    objs = seg.infer_ensemble(frame, models=["modelA", "modelB", "modelCC"])

    # 4. 自动选型
    objs = seg.infer_auto(frame, priority="quality")  # quality | speed | balanced

    # 5. Benchmark
    stats = seg.benchmark(frames=[frame1, frame2, frame3], warmup=5)
"""

import time
import torch
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass, field
from collections import defaultdict

from ultralytics import YOLO

# 复用 segmentor.py 中的 SegmentedObject，避免重复定义
try:
    from .segmentor import SegmentedObject
except ImportError:
    from segmentor import SegmentedObject


@dataclass
class ModelInfo:
    """模型元数据"""
    name: str
    path: str
    model_type: str           # 'yolo11', 'yolov5'
    size_mb: float
    tier: str                 # 'best', 'fast', 'balanced', 'legacy'
    best_resolution: Optional[Tuple[int, int]] = None
    description: str = ""


class ModelRegistry:
    """
    模型注册表：维护 det_again/ 下所有模型的元数据。
    路径自动解析为绝对路径。
    """

    _PROJECT_ROOT = Path(__file__).parent.parent

    MODELS: Dict[str, ModelInfo] = {
        "modelA": ModelInfo(
            name="modelA",
            path=str(_PROJECT_ROOT / "det_again" / "modelA" / "best.pt"),
            model_type="yolo11",
            size_mb=20.5,
            tier="best",
            description="exp_smartcabinet_full_yolo11s_score70 - 最高质量",
        ),
        "modelB": ModelInfo(
            name="modelB",
            path=str(_PROJECT_ROOT / "det_again" / "modelB" / "best.pt"),
            model_type="yolo11",
            size_mb=20.5,
            tier="balanced",
            description="exp_smartcabinet_full - 均衡质量",
        ),
        "modelCC": ModelInfo(
            name="modelCC",
            path=str(_PROJECT_ROOT / "det_again" / "modelCC" / "modelC.pt"),
            model_type="yolo11",
            size_mb=20.5,
            tier="balanced",
            description="yolo11s_sam3 - SAM 增强训练",
        ),
        "modelDD": ModelInfo(
            name="modelDD",
            path=str(_PROJECT_ROOT / "det_again" / "modelDD" / "modelD.pt"),
            model_type="yolo11",
            size_mb=20.5,
            tier="balanced",
            best_resolution=(1280, 720),
            description="yolo11s_sam3_720only - 专为 720p 优化",
        ),
        "modelEE": ModelInfo(
            name="modelEE",
            path=str(_PROJECT_ROOT / "det_again" / "modelEE" / "best.pt"),
            model_type="yolo11",
            size_mb=6.0,
            tier="fast",
            description="exp_yolo11n_smartcabinet_full - 超轻量高速",
        ),
        "modelFF": ModelInfo(
            name="modelFF",
            path=str(_PROJECT_ROOT / "det_again" / "modelFF" / "best.pt"),
            model_type="yolov5",
            size_mb=59.8,
            tier="legacy",
            description="exp_yolov5s_smartcabinet_full - YOLOv5 原生(需兼容模式)",
        ),
    }

    @classmethod
    def list_models(cls, tier: Optional[str] = None) -> List[str]:
        """返回模型名称列表，可按 tier 过滤"""
        names = list(cls.MODELS.keys())
        if tier:
            names = [n for n in names if cls.MODELS[n].tier == tier]
        return names

    @classmethod
    def get(cls, name: str) -> ModelInfo:
        if name not in cls.MODELS:
            raise ValueError(f"Unknown model '{name}'. Available: {list(cls.MODELS.keys())}")
        return cls.MODELS[name]

    @classmethod
    def recommend_for_resolution(cls, w: int, h: int, priority: str = "quality") -> str:
        """
        根据分辨率和优先级推荐模型。

        Args:
            w, h: 输入帧宽高
            priority: 'quality' | 'speed' | 'balanced'
        """
        if priority == "speed":
            return "modelEE"

        # 如果正好是 720p 且优先 quality/balanced，优先 modelDD
        if (w, h) == (1280, 720) or (w, h) == (720, 1280):
            if priority in ("quality", "balanced"):
                return "modelDD"

        if priority == "quality":
            return "modelA"

        # balanced: 默认 modelB，召回与速度兼顾
        return "modelB"


class MultiModelSegmentor:
    """
    多模型分割推理器。

    支持 YOLO11 全系模型 和 YOLOv5 兼容模式。
    内部缓存已加载的模型实例，避免重复加载开销。
    """

    def __init__(
        self,
        device: Optional[str] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        roi: Tuple[int, int, int, int] = (0, 24, 1280, 672),
    ):
        """
        Args:
            device: 'mps', 'cpu', None=auto
            conf_threshold: 检测置信度阈值
            iou_threshold: NMS IoU 阈值（单模型内部和 ensemble 都用）
            roi: (x, y, w, h) 推理区域
        """
        self.device = device or self._auto_device()
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.roi = roi

        # 已加载的模型缓存: name -> YOLO model
        self._models: Dict[str, Union[YOLO, torch.nn.Module]] = {}
        self._model_types: Dict[str, str] = {}

        # YOLOv5 专用句柄（torch.hub 加载）
        self._yolov5_model: Optional[torch.nn.Module] = None

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _auto_device(self) -> str:
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _warmup(self, model, name: str):
        """模型预热，减少首次推理延迟"""
        dummy = torch.zeros(1, 3, 640, 640).to(self.device)
        try:
            if self._model_types.get(name) == "yolov5":
                model(dummy)
            else:
                model.predict(dummy, verbose=False, device=self.device)
        except Exception as e:
            print(f"[MultiModelSegmentor] Warmup warning for {name}: {e}")

    # ------------------------------------------------------------------
    # 模型加载
    # ------------------------------------------------------------------
    def load(self, name: str, force_reload: bool = False) -> "MultiModelSegmentor":
        """加载指定模型（支持链式调用）"""
        if not force_reload and name in self._models:
            return self

        info = ModelRegistry.get(name)

        if info.model_type == "yolov5":
            self._load_yolov5(name, info)
        else:
            self._load_yolo11(name, info)

        print(f"[MultiModelSegmentor] Loaded {name} ({info.description}) on {self.device}")
        return self

    def _load_yolo11(self, name: str, info: ModelInfo):
        model = YOLO(info.path)
        self._models[name] = model
        self._model_types[name] = "yolo11"
        self._warmup(model, name)

    def _load_yolov5(self, name: str, info: ModelInfo):
        """YOLOv5 通过 torch.hub 加载（segmentation AutoShape 不兼容，只做 box）"""
        try:
            model = torch.hub.load(
                "ultralytics/yolov5",
                "custom",
                path=info.path,
                force_reload=False,
                verbose=False,
            )
            model = model.to(self.device)
            model.eval()
            self._models[name] = model
            self._model_types[name] = "yolov5"
            self._warmup(model, name)
        except Exception as e:
            print(f"[MultiModelSegmentor] YOLOv5 load failed: {e}")
            print(f"[MultiModelSegmentor] {name} will be skipped in ensemble.")

    def load_all(self) -> "MultiModelSegmentor":
        """加载注册表中所有模型"""
        for name in ModelRegistry.list_models():
            try:
                self.load(name)
            except Exception as e:
                print(f"[MultiModelSegmentor] Failed to load {name}: {e}")
        return self

    def unload(self, name: str) -> "MultiModelSegmentor":
        """卸载指定模型释放显存"""
        if name in self._models:
            del self._models[name]
            self._model_types.pop(name, None)
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            print(f"[MultiModelSegmentor] Unloaded {name}")
        return self

    # ------------------------------------------------------------------
    # 单模型推理（兼容原 Segmentor 接口）
    # ------------------------------------------------------------------
    def infer(
        self,
        frame: np.ndarray,
        model: str = "modelA",
    ) -> List[SegmentedObject]:
        """
        使用指定模型对单帧进行分割推理。

        Returns:
            List[SegmentedObject]，按置信度降序
        """
        if model not in self._models:
            self.load(model)

        h, w = frame.shape[:2]
        x, y, rw, rh = self.roi
        x = max(0, x)
        y = max(0, y)
        rw = min(rw, w - x)
        rh = min(rh, h - y)
        roi_frame = frame[y:y + rh, x:x + rw]

        model_type = self._model_types.get(model, "yolo11")

        if model_type == "yolov5":
            return self._infer_yolov5(frame, roi_frame, model, x, y, rw, rh, h, w)
        else:
            return self._infer_yolo11(frame, roi_frame, model, x, y, rw, rh, h, w)

    def _infer_yolo11(
        self,
        frame: np.ndarray,
        roi_frame: np.ndarray,
        model_name: str,
        rx: int, ry: int, rw: int, rh: int,
        fh: int, fw: int,
    ) -> List[SegmentedObject]:
        yolo = self._models[model_name]
        results = yolo.predict(
            roi_frame,
            verbose=False,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            retina_masks=True,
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

            x1_roi, y1_roi, x2_roi, y2_roi = boxes.xyxy[i].cpu().numpy().astype(int)
            x1 = x1_roi + rx
            y1 = y1_roi + ry
            x2 = x2_roi + rx
            y2 = y2_roi + ry

            if masks is not None and i < len(masks):
                mask_roi = masks.data[i].cpu().numpy()
                mask_roi = (mask_roi > 0.5).astype(np.uint8) * 255
                mask_full = np.zeros((fh, fw), dtype=np.uint8)
                mask_full[ry:ry + rh, rx:rx + rw] = mask_roi[:rh, :rw]

                mask_area = np.count_nonzero(mask_full)
                bbox_area = max(1, (x2 - x1) * (y2 - y1))
                mask_iou = mask_area / bbox_area
            else:
                mask_full = np.zeros((fh, fw), dtype=np.uint8)
                mask_iou = 0.0

            class_name = result.names.get(cls_id, f"class_{cls_id}")

            seg_objects.append(SegmentedObject(
                track_id=-1,
                class_id=cls_id,
                class_name=class_name,
                confidence=conf,
                bbox=(x1, y1, x2, y2),
                mask=mask_full,
                mask_iou=mask_iou,
                model_source=model_name,
            ))

        seg_objects.sort(key=lambda o: o.confidence, reverse=True)
        return seg_objects

    def _infer_yolov5(
        self,
        frame: np.ndarray,
        roi_frame: np.ndarray,
        model_name: str,
        rx: int, ry: int, rw: int, rh: int,
        fh: int, fw: int,
    ) -> List[SegmentedObject]:
        """
        YOLOv5 兼容推理。
        注意：YOLOv5 SegmentationModel 不支持 AutoShape，
        当前实现仅输出 bbox（mask 为空），用于 box-level ensemble。
        """
        model = self._models[model_name]
        # YOLOv5 torch.hub 模型接受 numpy BGR
        results = model(roi_frame)
        preds = results.xyxy[0].cpu().numpy()  # (N, 6) [x1, y1, x2, y2, conf, cls]

        seg_objects = []
        for pred in preds:
            x1_roi, y1_roi, x2_roi, y2_roi, conf, cls_id = pred
            if conf < self.conf_threshold:
                continue
            x1 = int(x1_roi) + rx
            y1 = int(y1_roi) + ry
            x2 = int(x2_roi) + rx
            y2 = int(y2_roi) + ry

            seg_objects.append(SegmentedObject(
                track_id=-1,
                class_id=int(cls_id),
                class_name="product",
                confidence=float(conf),
                bbox=(x1, y1, x2, y2),
                mask=np.zeros((fh, fw), dtype=np.uint8),
                mask_iou=0.0,
                model_source=model_name,
            ))

        seg_objects.sort(key=lambda o: o.confidence, reverse=True)
        return seg_objects

    # ------------------------------------------------------------------
    # Ensemble 推理
    # ------------------------------------------------------------------
    def infer_ensemble(
        self,
        frame: np.ndarray,
        models: Optional[List[str]] = None,
        merge_mode: str = "nms",       # 'nms' | 'union'
        nms_iou: float = 0.5,
        min_votes: int = 1,
    ) -> List[SegmentedObject]:
        """
        多模型 Ensemble 推理。

        Args:
            frame: 输入帧
            models: 要融合的模型列表，None=自动选 best+balanced（排除 legacy）
            merge_mode:
                'nms' —— 对所有模型的预测做 NMS，保留高置信度框。
                        mask 取该 cluster 内最高 conf 模型的 mask。
                'union' —— 简单并集，去重后保留所有（不推荐，召回高但噪声大）。
            nms_iou: NMS IoU 阈值
            min_votes: 一个框至少被几个模型检测到才保留（nms 模式下 ≥1 即可）

        Returns:
            List[SegmentedObject]
        """
        if models is None:
            models = [n for n in ModelRegistry.list_models()
                      if ModelRegistry.get(n).tier in ("best", "balanced", "fast")]

        # 1. 收集所有模型的预测
        all_preds: List[SegmentedObject] = []
        for name in models:
            try:
                preds = self.infer(frame, model=name)
                all_preds.extend(preds)
            except Exception as e:
                print(f"[Ensemble] {name} inference failed: {e}")

        if len(all_preds) == 0:
            return []

        if merge_mode == "union":
            return self._merge_union(all_preds, nms_iou)
        else:
            return self._merge_nms(all_preds, nms_iou, min_votes)

    def _box_iou(self, box_a: Tuple[int, ...], box_b: Tuple[int, ...]) -> float:
        """计算两个 bbox 的 IoU"""
        x1a, y1a, x2a, y2a = box_a
        x1b, y1b, x2b, y2b = box_b

        inter_x1 = max(x1a, x1b)
        inter_y1 = max(y1a, y1b)
        inter_x2 = min(x2a, x2b)
        inter_y2 = min(y2a, y2b)

        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        area_a = (x2a - x1a) * (y2a - y1a)
        area_b = (x2b - x1b) * (y2b - y1b)
        union_area = area_a + area_b - inter_area

        return inter_area / max(union_area, 1e-6)

    def _merge_nms(
        self,
        preds: List[SegmentedObject],
        nms_iou: float,
        min_votes: int,
    ) -> List[SegmentedObject]:
        """
        对多模型预测做贪心 NMS cluster，每 cluster 选 conf 最高的代表。
        同时统计该 cluster 被多少模型命中（vote）。
        """
        # 按置信度降序
        sorted_preds = sorted(preds, key=lambda p: p.confidence, reverse=True)
        suppressed = [False] * len(sorted_preds)
        clusters = []  # List[List[int]]，每个 cluster 存 sorted_preds 的索引

        for i in range(len(sorted_preds)):
            if suppressed[i]:
                continue
            cluster = [i]
            for j in range(i + 1, len(sorted_preds)):
                if suppressed[j]:
                    continue
                if self._box_iou(sorted_preds[i].bbox, sorted_preds[j].bbox) >= nms_iou:
                    cluster.append(j)
                    suppressed[j] = True
            clusters.append(cluster)

        results = []
        for cluster in clusters:
            # 取 cluster 内 conf 最高的作为代表
            best_idx = max(cluster, key=lambda idx: sorted_preds[idx].confidence)
            best = sorted_preds[best_idx]

            # 统计 vote（不同 model_source 的数量）
            sources = {sorted_preds[idx].model_source for idx in cluster}
            if len(sources) < min_votes:
                continue

            # 如果 best 来自 YOLOv5（无 mask），尝试从同 cluster 找有 mask 的替换
            final_mask = best.mask
            final_mask_iou = best.mask_iou
            if final_mask_iou < 0.1:
                for idx in cluster:
                    p = sorted_preds[idx]
                    if p.mask_iou > final_mask_iou:
                        final_mask = p.mask
                        final_mask_iou = p.mask_iou

            results.append(SegmentedObject(
                track_id=-1,
                class_id=best.class_id,
                class_name=best.class_name,
                confidence=best.confidence,
                bbox=best.bbox,
                mask=final_mask,
                mask_iou=final_mask_iou,
                model_source=f"ensemble({','.join(sources)})",
            ))

        results.sort(key=lambda o: o.confidence, reverse=True)
        return results

    def _merge_union(
        self,
        preds: List[SegmentedObject],
        nms_iou: float,
    ) -> List[SegmentedObject]:
        """简单并集：只做一次 NMS 去重，保留所有幸存框"""
        return self._merge_nms(preds, nms_iou, min_votes=1)

    # ------------------------------------------------------------------
    # 自动选型推理
    # ------------------------------------------------------------------
    def infer_auto(
        self,
        frame: np.ndarray,
        priority: str = "quality",
    ) -> List[SegmentedObject]:
        """
        根据帧分辨率和优先级自动选择模型。

        Args:
            priority: 'quality' | 'speed' | 'balanced'
        """
        h, w = frame.shape[:2]
        model_name = ModelRegistry.recommend_for_resolution(w, h, priority)
        return self.infer(frame, model=model_name)

    # ------------------------------------------------------------------
    # Benchmark
    # ------------------------------------------------------------------
    def benchmark(
        self,
        frames: List[np.ndarray],
        models: Optional[List[str]] = None,
        warmup: int = 3,
        repeats: int = 10,
    ) -> Dict[str, Dict]:
        """
        对指定模型在样例帧上测速。

        Returns:
            {model_name: {'mean_ms': float, 'std_ms': float, 'fps': float, 'dets_per_frame': float}}
        """
        if models is None:
            models = list(self._models.keys())

        stats = {}
        for name in models:
            if name not in self._models:
                try:
                    self.load(name)
                except Exception as e:
                    print(f"[Benchmark] Skip {name}: {e}")
                    continue

            times = []
            det_counts = []

            for _ in range(warmup):
                for f in frames:
                    _ = self.infer(f, model=name)

            for _ in range(repeats):
                for f in frames:
                    t0 = time.perf_counter()
                    dets = self.infer(f, model=name)
                    t1 = time.perf_counter()
                    times.append((t1 - t0) * 1000)
                    det_counts.append(len(dets))

            mean_ms = float(np.mean(times))
            std_ms = float(np.std(times))
            stats[name] = {
                "mean_ms": round(mean_ms, 2),
                "std_ms": round(std_ms, 2),
                "fps": round(1000.0 / max(mean_ms, 0.001), 1),
                "dets_per_frame": round(float(np.mean(det_counts)), 2),
            }

        return stats

    # ------------------------------------------------------------------
    # 可视化
    # ------------------------------------------------------------------
    def visualize(
        self,
        frame: np.ndarray,
        objects: List[SegmentedObject],
        color_map: Optional[Dict[str, Tuple[int, int, int]]] = None,
    ) -> np.ndarray:
        """可视化分割结果（支持多模型来源用不同颜色）"""
        vis = frame.copy()
        default_colors = {
            "modelA": (0, 255, 0),
            "modelB": (255, 0, 0),
            "modelCC": (0, 0, 255),
            "modelDD": (0, 255, 255),
            "modelEE": (255, 0, 255),
            "modelFF": (128, 128, 128),
            "": (0, 255, 0),
        }
        colors = color_map or default_colors

        for obj in objects:
            x1, y1, x2, y2 = obj.bbox
            src = obj.model_source.split("(")[0] if "(" in obj.model_source else obj.model_source
            color = colors.get(src, (0, 255, 0))

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"{obj.model_source} {obj.confidence:.2f} mi:{obj.mask_iou:.2f}"
            cv2.putText(vis, label, (x1, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            if obj.mask is not None and np.count_nonzero(obj.mask) > 0:
                contours, _ = cv2.findContours(obj.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, contours, -1, color, 2)

        return vis
