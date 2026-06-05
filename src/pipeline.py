"""
完整 Pipeline：时机判断 -> YOLO-seg -> Mask处理 -> 特征编码 -> 索引匹配

支持视频流/视频文件输入，输出带时间戳的匹配事件。
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Callable
from dataclasses import dataclass
from collections import defaultdict

try:
    from .timing import TimingJudge, FrameScore
    from .segmentor import Segmentor, SegmentedObject
    from .mask_processor import MaskProcessor, Fragment
    from .feature_encoder import FragmentEncoder, FragmentEmbedding
    from .matcher import FragmentIndex, MatchResult
except ImportError:
    from timing import TimingJudge, FrameScore
    from segmentor import Segmentor, SegmentedObject
    from mask_processor import MaskProcessor, Fragment
    from feature_encoder import FragmentEncoder, FragmentEmbedding
    from matcher import FragmentIndex, MatchResult


@dataclass
class PipelineEvent:
    """Pipeline 输出的事件"""
    timestamp_ms: float
    frame_idx: int
    track_id: int
    sku_id: str
    sku_name: str
    confidence: str          # 'high' | 'medium' | 'low'
    match_score: float
    score_gap: float
    visible_ratio: float
    bbox: tuple
    action: str = "unknown"  # 'take_out' | 'put_back' | 'unknown'


class VisionPipeline:
    """
    智能货柜视觉 Pipeline。

    使用方式：
        pipeline = VisionPipeline(model_path="yolo11s-seg.pt", index_path="index.json")
        for event in pipeline.process_video("test.mp4"):
            print(event)
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        index_path: Optional[str] = None,
        device: Optional[str] = None,
        roi: tuple = (0, 24, 1280, 672),
        timing_window: int = 15,
        seg_conf: float = 0.25,
        ensemble_models: Optional[List[str]] = None,
    ):
        """
        Args:
            model_path: YOLO11s-seg 模型路径（单模型模式）
            index_path: 碎片索引库路径（JSON），None 则空库
            device: 'mps' / 'cpu' / None
            roi: 门缝检测区域
            timing_window: 时机判断滑动窗口
            seg_conf: seg 置信度阈值
            ensemble_models: 多模型 ensemble 列表，如 ["modelA","modelB"]。
                            若指定，则忽略 model_path，使用 MultiModelSegmentor。
        """
        self.roi = roi

        # 1. 时机判断器
        self.timing = TimingJudge(
            roi=roi,
            window_size=timing_window,
        )

        # 2. 分割器（支持单模型 / ensemble）
        if ensemble_models:
            try:
                from .model_manager import MultiModelSegmentor
            except ImportError:
                from model_manager import MultiModelSegmentor
            self.segmentor = MultiModelSegmentor(
                device=device,
                conf_threshold=seg_conf,
                roi=roi,
            )
            for m in ensemble_models:
                self.segmentor.load(m)
            self._ensemble_models = ensemble_models
            print(f"[Pipeline] Ensemble mode: {ensemble_models}")
        else:
            if model_path is None:
                raise ValueError("Either model_path or ensemble_models must be provided")
            self.segmentor = Segmentor(
                model_path=model_path,
                device=device,
                conf_threshold=seg_conf,
                roi=roi,
            )
            self._ensemble_models = None

        # 3. Mask 处理器
        self.mask_processor = MaskProcessor(
            target_size=(224, 224),
        )

        # 4. 特征编码器
        self.encoder = FragmentEncoder(device=device)

        # 5. 索引库
        self.index = FragmentIndex(dim=128)
        if index_path and Path(index_path).exists():
            self.index = FragmentIndex.load(index_path)
        else:
            print(f"[Pipeline] Warning: No index loaded from {index_path}")

        # 跟踪状态
        self._track_fragments = defaultdict(list)  # track_id -> List[FragmentEmbedding]
        self._event_callback: Optional[Callable] = None

    def set_event_callback(self, callback: Callable[[PipelineEvent], None]):
        """设置事件回调（用于实时通知）"""
        self._event_callback = callback

    def process_frame(self, frame: np.ndarray, timestamp_ms: float = 0.0) -> Optional[PipelineEvent]:
        """
        处理单帧，如果是关键帧则触发完整推理。

        Returns:
            如果是关键帧且匹配成功，返回 PipelineEvent；否则 None
        """
        # Step 1: 时机判断
        peak_score = self.timing.feed(frame, timestamp_ms)

        if peak_score is None or not peak_score.is_peak:
            return None

        # Step 2: 关键帧 seg 推理
        if self._ensemble_models:
            seg_objects = self.segmentor.infer_ensemble(
                frame,
                models=self._ensemble_models,
                merge_mode="nms",
                nms_iou=0.5,
            )
        else:
            seg_objects = self.segmentor.infer(frame)
        if len(seg_objects) == 0:
            return None

        # Step 3: 对每个检测到的对象，提取碎片
        all_fragments = []
        for obj in seg_objects:
            # 尝试拆分（处理"手分割为两段"的情况）
            frags = self.mask_processor.split_by_hand(frame, obj, track_id=-1)
            # 为每个碎片分配临时 track_id（这里简化，实际应用 DeepSORT）
            for i, frag in enumerate(frags):
                frag.track_id = i  # 简化：用索引代替 track_id
                frag.fragment_id = len(all_fragments)
            all_fragments.extend(frags)

        if len(all_fragments) == 0:
            return None

        # Step 4: 特征编码
        embeddings = self.encoder.encode_batch(all_fragments)

        # Step 5: 索引匹配（取第一个碎片作为示例）
        # 实际应用中，应对每个 track 的多个碎片做时序融合
        events = []
        for emb in embeddings:
            result = self.index.search(emb.embedding, top_k=5)
            if result.top1_score > 0.5:  # 最低阈值
                event = PipelineEvent(
                    timestamp_ms=timestamp_ms,
                    frame_idx=peak_score.frame_idx,
                    track_id=emb.track_id,
                    sku_id=result.top1_sku_id,
                    sku_name=result.top1_sku_name,
                    confidence=result.confidence_level,
                    match_score=result.top1_score,
                    score_gap=result.score_gap,
                    visible_ratio=emb.visible_ratio,
                    bbox=(0, 0, 0, 0),  # 简化
                    action="unknown",
                )
                events.append(event)
                if self._event_callback:
                    self._event_callback(event)

        # 返回置信度最高的事件
        if events:
            events.sort(key=lambda e: e.match_score, reverse=True)
            return events[0]
        return None

    def process_video(self, video_path: str, skip_frames: int = 0):
        """
        处理视频文件，生成事件流。

        Args:
            video_path: 视频路径
            skip_frames: 跳帧数（0 表示不跳，1 表示每2帧处理1帧）

        Yields:
            PipelineEvent
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if skip_frames > 0 and frame_idx % (skip_frames + 1) != 0:
                frame_idx += 1
                continue

            timestamp_ms = frame_idx * 1000.0 / fps
            event = self.process_frame(frame, timestamp_ms)
            if event is not None:
                yield event

            frame_idx += 1

        cap.release()

    def process_video_with_vis(self, video_path: str, output_path: str, skip_frames: int = 0):
        """
        处理视频并输出可视化结果（调试用）。
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if skip_frames > 0 and frame_idx % (skip_frames + 1) != 0:
                frame_idx += 1
                continue

            timestamp_ms = frame_idx * 1000.0 / fps

            # 时机判断
            peak_score = self.timing.feed(frame, timestamp_ms)
            vis = frame.copy()

            # 画 ROI
            x, y, rw, rh = self.roi
            cv2.rectangle(vis, (x, y), (x+rw, y+rh), (255, 0, 0), 2)

            if peak_score is not None and peak_score.is_peak:
                # 关键帧：跑 seg
                if self._ensemble_models:
                    seg_objects = self.segmentor.infer_ensemble(
                        frame,
                        models=self._ensemble_models,
                        merge_mode="nms",
                        nms_iou=0.5,
                    )
                else:
                    seg_objects = self.segmentor.infer(frame)
                vis = self.segmentor.visualize(vis, seg_objects)

                # 画质量分
                text = f"PEAK score={peak_score.total_score:.2f}"
                cv2.putText(vis, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            else:
                # 非关键帧：只画当前质量分（如果有）
                if peak_score is not None:
                    text = f"score={peak_score.total_score:.2f}"
                    cv2.putText(vis, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            writer.write(vis)
            frame_idx += 1

        cap.release()
        writer.release()
        print(f"[Pipeline] Visualization saved to {output_path}")
