"""
Demo 脚本：在 M1 Pro MacBook 上运行完整 Pipeline。

用法：
    cd /Users/wangxin/Documents/Kimi/Workspaces/智能货柜全生命周期流程设计
    uv run python demo.py --model models/yolo11s-seg.pt --video data/test.mp4
"""

import argparse
import sys
from pathlib import Path

# 确保 src 在路径中
sys.path.insert(0, str(Path(__file__).parent / "src"))

from pipeline import VisionPipeline, PipelineEvent


def on_event(event: PipelineEvent):
    """事件回调：实时打印识别结果"""
    print(
        f"[{event.timestamp_ms:.0f}ms] "
        f"Track-{event.track_id}: {event.sku_name} "
        f"(score={event.match_score:.3f}, gap={event.score_gap:.3f}, "
        f"conf={event.confidence}, visible={event.visible_ratio:.2f})"
    )


def main():
    parser = argparse.ArgumentParser(description="Smart Cabinet Vision Demo")
    parser.add_argument("--model", required=True, help="YOLO11s-seg model path (.pt)")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--index", default=None, help="Fragment index JSON path")
    parser.add_argument("--output", default="output_vis.mp4", help="Visualization output path")
    parser.add_argument("--device", default=None, help="Device: mps / cpu / None(auto)")
    parser.add_argument("--skip", type=int, default=0, help="Skip frames (0=no skip)")
    parser.add_argument("--vis", action="store_true", help="Generate visualization video")
    args = parser.parse_args()

    print("=" * 60)
    print("Smart Cabinet Vision Pipeline Demo")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Video: {args.video}")
    print(f"Device: {args.device or 'auto'}")
    print("-" * 60)

    # 初始化 Pipeline
    pipeline = VisionPipeline(
        model_path=args.model,
        index_path=args.index,
        device=args.device,
    )
    pipeline.set_event_callback(on_event)

    # 处理视频
    if args.vis:
        print("[Demo] Running with visualization...")
        pipeline.process_video_with_vis(args.video, args.output, skip_frames=args.skip)
        print(f"[Demo] Visualization saved: {args.output}")
    else:
        print("[Demo] Running event extraction...")
        event_count = 0
        for event in pipeline.process_video(args.video, skip_frames=args.skip):
            event_count += 1
        print(f"[Demo] Total events: {event_count}")

    print("[Demo] Done.")


if __name__ == "__main__":
    main()
