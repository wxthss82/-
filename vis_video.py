"""
视频可视化：在完整视频上绘制检测框 + Mask，输出可视化视频。

支持单模型和 Ensemble 模式，可对比不同模型效果。

用法：
    uv run python vis_video.py --video Test_Videos/.../xxx_0.mp4 --model modelA --output vis_modelA.mp4
    uv run python vis_video.py --video ... --ensemble modelA,modelB,modelCC --output vis_ensemble.mp4
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from model_manager import MultiModelSegmentor, ModelRegistry


def parse_args():
    parser = argparse.ArgumentParser(description="Video Visualization")
    parser.add_argument("--video", required=True, help="输入视频路径")
    parser.add_argument("--model", default="modelA", help="单模型名称")
    parser.add_argument("--ensemble", default=None, help="Ensemble 模型列表，逗号分隔")
    parser.add_argument("--device", default=None, help="mps / cpu")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--frames", type=int, default=-1, help="处理前 N 帧，-1=全部")
    parser.add_argument("--skip", type=int, default=0, help="跳帧（0=不跳）")
    parser.add_argument("--peak-only", action="store_true", help="只处理峰值帧（每8帧）")
    parser.add_argument("--output", required=True, help="输出视频路径")
    parser.add_argument("--fps", type=float, default=None, help="输出帧率，默认=原视频")
    parser.add_argument("--show-mask", action="store_true", default=True, help="显示 mask 轮廓")
    parser.add_argument("--show-label", action="store_true", default=True, help="显示标签文字")
    return parser.parse_args()


def draw_detection(vis, obj, color, show_mask=True, show_label=True):
    """在图像上绘制单个检测结果"""
    x1, y1, x2, y2 = obj.bbox

    # 画 bbox
    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

    # 画 mask 轮廓
    if show_mask and obj.mask is not None and np.count_nonzero(obj.mask) > 0:
        contours, _ = cv2.findContours(obj.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, color, 2)

    # 画标签
    if show_label:
        label = f"{obj.confidence:.2f} mi:{obj.mask_iou:.2f}"
        if obj.model_source:
            label += f" [{obj.model_source}]"
        # 文字背景
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
        cv2.putText(vis, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return vis


def draw_panel(vis, text_lines, x, y, bg_color=(0, 0, 0), alpha=0.6):
    """绘制信息面板（半透明背景）"""
    h_lines = len(text_lines) * 22 + 10
    w_lines = max([cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for t in text_lines]) + 20

    overlay = vis.copy()
    cv2.rectangle(overlay, (x, y), (x + w_lines, y + h_lines), bg_color, -1)
    vis = cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0)

    for i, line in enumerate(text_lines):
        cv2.putText(vis, line, (x + 10, y + 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return vis


def main():
    args = parse_args()

    # 初始化推理器
    segmentor = MultiModelSegmentor(device=args.device, conf_threshold=args.conf)

    if args.ensemble:
        model_names = [m.strip() for m in args.ensemble.split(",")]
        mode = "ensemble"
        for m in model_names:
            segmentor.load(m)
    else:
        model_names = [args.model]
        mode = "single"
        segmentor.load(args.model)

    # 打开输入视频
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {args.video}")

    in_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_fps = args.fps if args.fps else in_fps
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 视频写入器
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (in_w, in_h))

    max_frames = args.frames if args.frames > 0 else total_frames

    print(f"[Vis] Input: {args.video} ({in_w}x{in_h} @ {in_fps:.1f}fps)")
    print(f"[Vis] Mode: {mode}, Models: {model_names}")
    print(f"[Vis] Output: {out_path} ({out_fps:.1f}fps)")
    print(f"[Vis] Processing {max_frames} frames...")

    colors = {
        "modelA": (0, 255, 0),
        "modelB": (255, 0, 0),
        "modelCC": (0, 0, 255),
        "modelDD": (0, 255, 255),
        "modelEE": (255, 0, 255),
        "modelFF": (128, 128, 128),
    }

    frame_idx = 0
    written = 0

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # 跳帧
        if args.skip > 0 and frame_idx % (args.skip + 1) != 0:
            frame_idx += 1
            continue

        # 峰值帧判断（简化：每8帧）
        is_peak = True
        if args.peak_only:
            is_peak = (frame_idx % 8 == 0)

        vis = frame.copy()

        if is_peak:
            # 推理
            if mode == "ensemble":
                objs = segmentor.infer_ensemble(frame, models=model_names, nms_iou=0.5)
            else:
                objs = segmentor.infer(frame, model=model_names[0])

            # 绘制每个检测
            for obj in objs:
                src = obj.model_source.split("(")[0] if "(" in obj.model_source else obj.model_source
                color = colors.get(src, (0, 255, 0))
                vis = draw_detection(vis, obj, color, args.show_mask, args.show_label)

            # 信息面板
            panel_lines = [
                f"Mode: {mode}",
                f"Models: {','.join(model_names)}",
                f"Frame: {frame_idx}",
                f"Detections: {len(objs)}",
            ]
            if objs:
                avg_conf = np.mean([o.confidence for o in objs])
                panel_lines.append(f"AvgConf: {avg_conf:.3f}")
            vis = draw_panel(vis, panel_lines, 10, 10)
        else:
            # 非峰值帧只显示状态
            vis = draw_panel(vis, [
                f"Mode: {mode}",
                f"Frame: {frame_idx}",
                "No inference (non-peak)",
            ], 10, 10)

        writer.write(vis)
        written += 1

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  ... {frame_idx}/{max_frames} frames processed")

    cap.release()
    writer.release()

    print(f"[Vis] Done. Wrote {written} frames to {out_path}")


if __name__ == "__main__":
    main()
