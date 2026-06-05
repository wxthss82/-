"""
端到端测试脚本：用真实视频跑通完整 Pipeline。

用法：
    .venv/bin/python test_pipeline.py

输出：
    - output_fragments/ 目录：保存所有提取的碎片图像
    - timing_peaks.json：时机判断的峰值帧记录
    - fragment_features.npz：碎片特征（embedding + metadata）
"""

import sys
import json
import numpy as np
import cv2
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent / "src"))

from timing import TimingJudge
from segmentor import Segmentor
from mask_processor import MaskProcessor
from feature_encoder import FragmentEncoder


def main():
    # 路径配置
    model_path = "weights/best_2.pt"
    video_top = "DCIM/J2_DET_20260602200047_20260602200048/DCIM/SW0031426050614530413686/SW0031426050614530413686_0.mp4"
    video_bot = "DCIM/J2_DET_20260602200047_20260602200048/DCIM/SW0031426050614530413686/SW0031426050614530413686_1.mp4"
    output_dir = Path("output_fragments")
    output_dir.mkdir(exist_ok=True)

    # 初始化模块
    print("[Test] Initializing modules...")
    timing = TimingJudge(
        roi=(0, 24, 1280, 672),
        window_size=15,
        motion_threshold=0.005,   # 降低阈值，提高召回
        score_threshold=0.25,     # 降低阈值，适应低置信度检测
        peak_margin=7,
    )
    segmentor = Segmentor(
        model_path=model_path,
        device="mps",
        conf_threshold=0.20,      # 降低，提高召回
        iou_threshold=0.45,
        roi=(0, 24, 1280, 672),
        classes_of_interest=None,  # 单类模型，保留全部
    )
    processor = MaskProcessor(target_size=(224, 224))
    encoder = FragmentEncoder(device="mps")

    # 处理顶部视频
    print(f"[Test] Processing top video: {video_top}")
    process_video(
        video_path=video_top,
        camera_name="top",
        timing=timing,
        segmentor=segmentor,
        processor=processor,
        encoder=encoder,
        output_dir=output_dir,
        max_frames=800,
    )

    # 重置 timing 处理底部视频
    timing.reset()
    print(f"[Test] Processing bottom video: {video_bot}")
    process_video(
        video_path=video_bot,
        camera_name="bot",
        timing=timing,
        segmentor=segmentor,
        processor=processor,
        encoder=encoder,
        output_dir=output_dir,
        max_frames=800,
    )

    print(f"[Test] Done. Fragments saved to: {output_dir}")
    print(f"[Test] Total fragments: {len(list(output_dir.glob('*.jpg')))}")


def process_video(video_path, camera_name, timing, segmentor, processor, encoder, output_dir, max_frames=800):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = min(total_frames, max_frames)

    peak_records = []
    all_embeddings = []
    all_metadata = []
    fragment_counter = 0

    for frame_idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        timestamp_ms = frame_idx * 1000.0 / fps

        # Step 1: 时机判断
        peak_score = timing.feed(frame, timestamp_ms)

        if peak_score is None or not peak_score.is_peak:
            continue

        print(f"  [{camera_name}] Peak @ frame {frame_idx}, score={peak_score.total_score:.3f}")
        peak_records.append({
            "camera": camera_name,
            "frame": frame_idx,
            "timestamp_ms": timestamp_ms,
            "score": peak_score.total_score,
            "motion": peak_score.motion_area,
            "edge": peak_score.edge_sharpness,
            "color": peak_score.color_richness,
            "position": peak_score.position_score,
        })

        # Step 2: Seg 推理
        seg_objects = segmentor.infer(frame)
        if len(seg_objects) == 0:
            continue

        print(f"    -> {len(seg_objects)} detections")

        # Step 3: 提取碎片
        all_fragments = []
        for obj in seg_objects:
            # 尝试拆分
            frags = processor.split_by_hand(frame, obj, track_id=-1)
            for frag in frags:
                frag.fragment_id = fragment_counter
                fragment_counter += 1
                all_fragments.append(frag)

        if len(all_fragments) == 0:
            continue

        # Step 4: 特征编码
        embeddings = encoder.encode_batch(all_fragments)

        # Step 5: 保存碎片图像和特征
        for frag, emb in zip(all_fragments, embeddings):
            # 保存碎片图
            frag_path = output_dir / f"frag_{camera_name}_f{frame_idx}_id{frag.fragment_id}.jpg"
            cv2.imwrite(str(frag_path), frag.image)

            # 保存元数据
            all_embeddings.append(emb.embedding)
            all_metadata.append({
                "camera": camera_name,
                "frame": int(frame_idx),
                "timestamp_ms": float(timestamp_ms),
                "fragment_id": int(frag.fragment_id),
                "track_id": int(frag.track_id),
                "visible_ratio": float(frag.visible_ratio),
                "area": int(frag.area),
                "dominant_colors": [[int(c) for c in color] for color in frag.dominant_colors],
                "bbox": [int(x) for x in frag.bbox],
            })

    cap.release()

    # 保存峰值记录
    with open(output_dir / f"timing_peaks_{camera_name}.json", "w") as f:
        json.dump(peak_records, f, indent=2)

    # 保存特征
    if len(all_embeddings) > 0:
        np.savez(
            output_dir / f"features_{camera_name}.npz",
            embeddings=np.stack(all_embeddings),
            metadata=json.dumps(all_metadata),
        )

    print(f"  [{camera_name}] Peaks: {len(peak_records)}, Fragments: {len(all_embeddings)}")


if __name__ == "__main__":
    main()
