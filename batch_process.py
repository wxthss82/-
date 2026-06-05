"""
批量处理 Test_Videos 目录下所有订单视频。

用法：
    .venv/bin/python batch_process.py

输出：
    output_all/ 目录下按订单组织的结果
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


def process_order(order_dir: Path, output_base: Path, segmentor, processor, encoder):
    """处理单个订单的顶部+底部视频"""
    order_id = order_dir.name
    output_dir = output_base / order_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # 找视频文件
    video_0 = order_dir / f"{order_id}_0.mp4"  # 顶部
    video_1 = order_dir / f"{order_id}_1.mp4"  # 底部

    if not video_0.exists() or not video_1.exists():
        print(f"  [Skip] {order_id}: missing video files")
        return None

    results = {
        "order_id": order_id,
        "top": {"peaks": 0, "fragments": 0, "duration_sec": 0},
        "bot": {"peaks": 0, "fragments": 0, "duration_sec": 0},
    }

    # 处理顶部视频
    timing = TimingJudge(roi=(0, 24, 1280, 672), window_size=15, motion_threshold=0.005, score_threshold=0.25, peak_margin=7)
    stats = process_single_video(video_0, "top", timing, segmentor, processor, encoder, output_dir)
    results["top"].update(stats)

    # 处理底部视频
    timing = TimingJudge(roi=(0, 24, 1280, 672), window_size=15, motion_threshold=0.005, score_threshold=0.25, peak_margin=7)
    stats = process_single_video(video_1, "bot", timing, segmentor, processor, encoder, output_dir)
    results["bot"].update(stats)

    # 保存汇总
    with open(output_dir / "summary.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


def process_single_video(video_path, camera_name, timing, segmentor, processor, encoder, output_dir):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    peak_count = 0
    frag_count = 0
    fragment_counter = 0

    for frame_idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        timestamp_ms = frame_idx * 1000.0 / fps

        # 时机判断
        peak_score = timing.feed(frame, timestamp_ms)
        if peak_score is None or not peak_score.is_peak:
            continue

        peak_count += 1

        # Seg 推理
        seg_objects = segmentor.infer(frame)
        if len(seg_objects) == 0:
            continue

        # 提取碎片
        all_fragments = []
        for obj in seg_objects:
            frags = processor.split_by_hand(frame, obj, track_id=-1)
            for frag in frags:
                frag.fragment_id = fragment_counter
                fragment_counter += 1
                all_fragments.append(frag)

        if len(all_fragments) == 0:
            continue

        # 编码并保存
        embeddings = encoder.encode_batch(all_fragments)
        for frag, emb in zip(all_fragments, embeddings):
            frag_path = output_dir / f"frag_{camera_name}_f{frame_idx}_id{frag.fragment_id}.jpg"
            cv2.imwrite(str(frag_path), frag.image)
            frag_count += 1

    cap.release()

    return {
        "peaks": peak_count,
        "fragments": frag_count,
        "duration_sec": round(duration, 1),
    }


def main():
    test_videos_dir = Path("Test_Videos")
    output_base = Path("output_all")
    output_base.mkdir(exist_ok=True)

    # 初始化模块（只初始化一次，复用）
    print("[Batch] Initializing models...")
    segmentor = Segmentor(
        model_path="weights/best_2.pt",
        device="mps",
        conf_threshold=0.20,
        iou_threshold=0.45,
        roi=(0, 24, 1280, 672),
    )
    processor = MaskProcessor(target_size=(224, 224))
    encoder = FragmentEncoder(device="mps")

    # 获取所有订单目录
    order_dirs = sorted([d for d in test_videos_dir.iterdir() if d.is_dir()])
    print(f"[Batch] Found {len(order_dirs)} orders")

    # 处理所有订单
    all_summaries = []
    for i, order_dir in enumerate(order_dirs):
        print(f"\n[{i+1}/{len(order_dirs)}] Processing {order_dir.name}...")
        try:
            result = process_order(order_dir, output_base, segmentor, processor, encoder)
            if result:
                all_summaries.append(result)
                print(f"  -> top: {result['top']['peaks']} peaks, {result['top']['fragments']} frags")
                print(f"  -> bot: {result['bot']['peaks']} peaks, {result['bot']['fragments']} frags")
        except Exception as e:
            print(f"  [Error] {order_dir.name}: {e}")
            import traceback
            traceback.print_exc()

    # 保存总汇总
    with open(output_base / "_batch_summary.json", "w") as f:
        json.dump({
            "total_orders": len(order_dirs),
            "processed": len(all_summaries),
            "orders": all_summaries,
        }, f, indent=2)

    print(f"\n[Batch] Done! Processed {len(all_summaries)}/{len(order_dirs)} orders")
    print(f"[Batch] Output: {output_base}")


if __name__ == "__main__":
    main()
