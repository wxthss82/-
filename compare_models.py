"""
多模型对比脚本：在相同视频/帧上对比 det_again/ 下所有模型的检测表现。

用法：
    uv run python compare_models.py --video Test_Videos/.../xxx_0.mp4 --models modelA,modelB,modelCC
    uv run python compare_models.py --video ... --ensemble modelA,modelB,modelCC
    uv run python compare_models.py --frames 100 --benchmark

输出：
    - 控制台对比表格
    - output_model_compare/ 目录：每模型/ensemble 的可视化帧
"""

import argparse
import sys
import json
import time
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from model_manager import MultiModelSegmentor, ModelRegistry


def parse_args():
    parser = argparse.ArgumentParser(description="Compare det_again models")
    parser.add_argument("--video", required=True, help="输入视频路径")
    parser.add_argument("--models", default="modelA,modelB,modelCC,modelDD,modelEE",
                        help="要对比的模型，逗号分隔")
    parser.add_argument("--ensemble", default=None,
                        help="做 ensemble 的模型子集，如 modelA,modelB,modelCC")
    parser.add_argument("--frames", type=int, default=200,
                        help="只处理前 N 帧（-1=全部）")
    parser.add_argument("--device", default=None, help="mps / cpu / None")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--nms", type=float, default=0.5, help="ensemble NMS IoU")
    parser.add_argument("--output", default="output_model_compare", help="可视化输出目录")
    parser.add_argument("--benchmark", action="store_true", help="仅 benchmark 速度")
    parser.add_argument("--peak-only", action="store_true",
                        help="只在时机峰值帧做检测（节省算力）")
    parser.add_argument("--save-vis", action="store_true", default=True,
                        help="保存可视化帧")
    return parser.parse_args()


def draw_model_results(frame, seg_objects, model_name, color):
    """在帧上绘制单模型结果（右上角标注模型名）"""
    vis = frame.copy()
    for obj in seg_objects:
        x1, y1, x2, y2 = obj.bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{obj.confidence:.2f}"
        cv2.putText(vis, label, (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if obj.mask is not None and np.count_nonzero(obj.mask) > 0:
            contours, _ = cv2.findContours(obj.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, color, 2)
    # 右上角写模型名
    cv2.putText(vis, model_name, (vis.shape[1] - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return vis


def run_comparison(args):
    model_names = [m.strip() for m in args.models.split(",")]
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    # 初始化多模型推理器
    print("[Compare] Loading models...")
    segmentor = MultiModelSegmentor(
        device=args.device,
        conf_threshold=args.conf,
    )
    for name in model_names:
        segmentor.load(name)

    if args.ensemble:
        ensemble_names = [m.strip() for m in args.ensemble.split(",")]
        for name in ensemble_names:
            if name not in segmentor._models:
                segmentor.load(name)
    else:
        ensemble_names = None

    # 打开视频
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = args.frames if args.frames > 0 else total_frames

    # 统计结构
    stats = defaultdict(lambda: {
        "frames_processed": 0,
        "total_dets": 0,
        "confidences": [],
        "mask_ious": [],
        "inference_ms": [],
    })

    if ensemble_names:
        stats["ensemble"] = {
            "frames_processed": 0,
            "total_dets": 0,
            "confidences": [],
            "mask_ious": [],
            "inference_ms": [],
        }

    print(f"[Compare] Video: {args.video}")
    print(f"[Compare] FPS: {fps:.1f}, Total frames: {total_frames}, Will process: {max_frames}")
    print(f"[Compare] Models: {model_names}")
    if ensemble_names:
        print(f"[Compare] Ensemble: {ensemble_names}")
    print("-" * 60)

    frame_idx = 0
    saved_vis_frames = 0
    max_vis_frames = 20  # 最多保存 20 帧可视化

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # 简单时机判断（帧差）减少计算量
        do_infer = True
        if args.peak_only and frame_idx > 0:
            # 这里简化：每 8 帧做一次（真实场景用 TimingJudge）
            do_infer = (frame_idx % 8 == 0)

        if not do_infer:
            frame_idx += 1
            continue

        # 对每个模型推理
        all_vis = []
        for name in model_names:
            t0 = time.perf_counter()
            objs = segmentor.infer(frame, model=name)
            t1 = time.perf_counter()
            ms = (t1 - t0) * 1000

            s = stats[name]
            s["frames_processed"] += 1
            s["total_dets"] += len(objs)
            s["inference_ms"].append(ms)
            for obj in objs:
                s["confidences"].append(obj.confidence)
                s["mask_ious"].append(obj.mask_iou)

            # 收集可视化
            if args.save_vis and saved_vis_frames < max_vis_frames:
                colors = {
                    "modelA": (0, 255, 0), "modelB": (255, 0, 0),
                    "modelCC": (0, 0, 255), "modelDD": (0, 255, 255),
                    "modelEE": (255, 0, 255), "modelFF": (128, 128, 128),
                }
                vis = draw_model_results(frame, objs, name, colors.get(name, (0, 255, 0)))
                all_vis.append(vis)

        # Ensemble 推理
        if ensemble_names:
            t0 = time.perf_counter()
            e_objs = segmentor.infer_ensemble(
                frame,
                models=ensemble_names,
                nms_iou=args.nms,
            )
            t1 = time.perf_counter()
            ms = (t1 - t0) * 1000

            s = stats["ensemble"]
            s["frames_processed"] += 1
            s["total_dets"] += len(e_objs)
            s["inference_ms"].append(ms)
            for obj in e_objs:
                s["confidences"].append(obj.confidence)
                s["mask_ious"].append(obj.mask_iou)

            if args.save_vis and saved_vis_frames < max_vis_frames:
                vis = segmentor.visualize(frame, e_objs)
                cv2.putText(vis, "ENSEMBLE", (vis.shape[1] - 150, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                all_vis.append(vis)

        # 保存拼接可视化
        if args.save_vis and len(all_vis) > 0 and saved_vis_frames < max_vis_frames:
            # 等宽 resize 后纵向拼接
            target_w = 640
            resized = []
            for vis in all_vis:
                h, w = vis.shape[:2]
                scale = target_w / w
                new_h = int(h * scale)
                resized.append(cv2.resize(vis, (target_w, new_h)))
            grid = np.vstack(resized)
            out_path = output_dir / f"compare_f{frame_idx:04d}.jpg"
            cv2.imwrite(str(out_path), grid)
            saved_vis_frames += 1

        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"  Processed {frame_idx}/{max_frames} frames...")

    cap.release()

    # ------------------------------------------------------------------
    # 输出对比报表
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("                      Model Comparison Report")
    print("=" * 70)
    print(f"{'Model':<12} {'Frames':>8} {'Dets':>8} {'D/F':>6} {'AvgConf':>8} {'AvgMask':>8} {'AvgMS':>8} {'FPS':>8}")
    print("-" * 70)

    for name in list(model_names) + (["ensemble"] if ensemble_names else []):
        s = stats[name]
        fp = s["frames_processed"]
        if fp == 0:
            continue
        dpf = s["total_dets"] / max(fp, 1)
        avg_conf = np.mean(s["confidences"]) if s["confidences"] else 0.0
        avg_mask = np.mean(s["mask_ious"]) if s["mask_ious"] else 0.0
        avg_ms = np.mean(s["inference_ms"]) if s["inference_ms"] else 0.0
        fps_est = 1000.0 / max(avg_ms, 0.001)

        print(f"{name:<12} {fp:>8} {s['total_dets']:>8} {dpf:>6.2f} {avg_conf:>8.3f} {avg_mask:>8.3f} {avg_ms:>8.1f} {fps_est:>8.1f}")

    print("=" * 70)

    # 保存 JSON
    report = {}
    for name, s in stats.items():
        report[name] = {
            "frames_processed": s["frames_processed"],
            "total_detections": s["total_dets"],
            "detections_per_frame": round(s["total_dets"] / max(s["frames_processed"], 1), 3),
            "avg_confidence": round(float(np.mean(s["confidences"])), 4) if s["confidences"] else 0.0,
            "avg_mask_iou": round(float(np.mean(s["mask_ious"])), 4) if s["mask_ious"] else 0.0,
            "avg_inference_ms": round(float(np.mean(s["inference_ms"])), 2) if s["inference_ms"] else 0.0,
            "estimated_fps": round(1000.0 / max(np.mean(s["inference_ms"]), 0.001), 1) if s["inference_ms"] else 0.0,
        }

    report_path = output_dir / "comparison_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[Compare] Report saved to: {report_path}")

    # Benchmark 模式额外输出速度排名
    if args.benchmark:
        print("\n[Benchmark] Speed ranking (fastest -> slowest):")
        speeds = [(name, report[name]["avg_inference_ms"]) for name in model_names if name in report]
        speeds.sort(key=lambda x: x[1])
        for i, (name, ms) in enumerate(speeds, 1):
            fps = 1000.0 / max(ms, 0.001)
            print(f"  {i}. {name}: {ms:.1f} ms/frame ({fps:.1f} FPS)")


def run_benchmark_only(args):
    """纯 benchmark 模式：不跑视频，用空白帧测速"""
    model_names = [m.strip() for m in args.models.split(",")]
    segmentor = MultiModelSegmentor(device=args.device, conf_threshold=args.conf)

    # 模拟 1280x720 帧
    frames = [np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8) for _ in range(3)]

    print("[Benchmark] Running speed benchmark...")
    stats = segmentor.benchmark(frames=frames, models=model_names, warmup=5, repeats=10)

    print("\n" + "=" * 60)
    print(f"{'Model':<12} {'Mean(ms)':>10} {'Std(ms)':>10} {'FPS':>10} {'Dets/Frame':>12}")
    print("-" * 60)
    for name in model_names:
        if name not in stats:
            continue
        s = stats[name]
        print(f"{name:<12} {s['mean_ms']:>10.1f} {s['std_ms']:>10.1f} {s['fps']:>10.1f} {s['dets_per_frame']:>12.2f}")
    print("=" * 60)


if __name__ == "__main__":
    args = parse_args()
    if args.benchmark:
        run_benchmark_only(args)
    else:
        run_comparison(args)
