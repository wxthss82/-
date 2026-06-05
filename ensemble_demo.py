"""
Ensemble Demo：使用多模型 ensemble 跑完整 Pipeline。

对比单模型 vs ensemble 的检测效果：
    uv run python ensemble_demo.py --video Test_Videos/.../xxx_0.mp4 --model modelA
    uv run python ensemble_demo.py --video Test_Videos/.../xxx_0.mp4 --ensemble modelA,modelB,modelCC

输出：
    - output_ensemble_vis/ 目录：单模型和 ensemble 的可视化对比帧
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from pipeline import VisionPipeline, PipelineEvent
from model_manager import MultiModelSegmentor


def on_event(event: PipelineEvent):
    print(
        f"[{event.timestamp_ms:.0f}ms] "
        f"Track-{event.track_id}: {event.sku_name} "
        f"(score={event.match_score:.3f}, conf={event.confidence})"
    )


def main():
    parser = argparse.ArgumentParser(description="Ensemble Pipeline Demo")
    parser.add_argument("--video", required=True, help="输入视频")
    parser.add_argument("--model", default="modelA", help="单模型名称（默认 modelA）")
    parser.add_argument("--ensemble", default=None, help="Ensemble 模型列表，如 modelA,modelB,modelCC")
    parser.add_argument("--device", default=None, help="mps / cpu")
    parser.add_argument("--frames", type=int, default=200, help="处理前 N 帧")
    parser.add_argument("--output", default="output_ensemble_vis", help="输出目录")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # 单模型 Pipeline
    # ------------------------------------------------------------------
    print("=" * 60)
    print("Single Model Mode")
    print("=" * 60)

    seg_single = MultiModelSegmentor(device=args.device, conf_threshold=0.25)
    seg_single.load(args.model)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    single_frames = []
    for i in range(args.frames):
        ret, frame = cap.read()
        if not ret:
            break
        # 只在峰值帧检测（每 8 帧简化模拟）
        if i % 8 == 0:
            objs = seg_single.infer(frame, model=args.model)
            vis = seg_single.visualize(frame, objs)
            cv2.putText(vis, f"SINGLE: {args.model}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            single_frames.append(vis)
    cap.release()

    print(f"[Single] Collected {len(single_frames)} visualization frames")

    # ------------------------------------------------------------------
    # Ensemble Pipeline
    # ------------------------------------------------------------------
    if args.ensemble:
        ensemble_models = [m.strip() for m in args.ensemble.split(",")]
        print("\n" + "=" * 60)
        print(f"Ensemble Mode: {ensemble_models}")
        print("=" * 60)

        seg_ensemble = MultiModelSegmentor(device=args.device, conf_threshold=0.25)
        for m in ensemble_models:
            seg_ensemble.load(m)

        cap = cv2.VideoCapture(args.video)
        ensemble_frames = []
        for i in range(args.frames):
            ret, frame = cap.read()
            if not ret:
                break
            if i % 8 == 0:
                objs = seg_ensemble.infer_ensemble(frame, models=ensemble_models)
                vis = seg_ensemble.visualize(frame, objs)
                cv2.putText(vis, f"ENSEMBLE: {','.join(ensemble_models)}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                ensemble_frames.append(vis)
        cap.release()

        print(f"[Ensemble] Collected {len(ensemble_frames)} visualization frames")

        # ------------------------------------------------------------------
        # 拼接对比并保存
        # ------------------------------------------------------------------
        print("\n[Compare] Saving side-by-side comparison...")
        n = min(len(single_frames), len(ensemble_frames), 20)
        for idx in range(n):
            s_vis = cv2.resize(single_frames[idx], (w // 2, h // 2))
            e_vis = cv2.resize(ensemble_frames[idx], (w // 2, h // 2))
            combined = np.hstack([s_vis, e_vis])
            out_path = output_dir / f"compare_{idx:03d}.jpg"
            cv2.imwrite(str(out_path), combined)

        print(f"[Compare] Saved {n} comparison frames to {output_dir}")
    else:
        # 只保存单模型结果
        for idx, vis in enumerate(single_frames[:20]):
            out_path = output_dir / f"single_{idx:03d}.jpg"
            cv2.imwrite(str(out_path), vis)
        print(f"[Single] Saved {min(len(single_frames), 20)} frames to {output_dir}")

    print("\nDone.")


if __name__ == "__main__":
    main()
